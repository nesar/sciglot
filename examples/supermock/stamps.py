"""Render LSST-like g/r/i cutouts of SuperMock galaxies (catalogue-to-image, as in survey image simulations).

The mock has no simulated morphology (the viewer's atlas `tile` is independent of sSFR, mass and centrality), so
morphology is *assigned* from scaling relations, tied to each galaxy's physics; colours and fluxes are its own photometry:

* bulge + disk, Sérsic n = 4 and n = 1;
* bulge-to-total B/T rises with quenching (log sSFR) and stellar mass, with scatter;
* half-light radii from the van der Wel+14 size–mass relations at z_obs (late type for the disk, early type for the
  bulge), 0.15 dex scatter, using log M*(z_obs);
* disk axis ratio from a random inclination of an oblate disk (intrinsic thickness 0.2); bulge b/a ~ U(0.6, 1);
* per-band B/T: bulges are redder (B/T_g < B/T_r < B/T_i), so cores look red and disks blue;
* total flux per band = the galaxy's LSST g, r, i magnitudes; LSST 0.2"/px, per-band PSF; 64 x 64 px (12.8");
* noiseless by default (survey-depth noise is a planned option).
Everything is deterministic given the galaxy's row index.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PIX = 0.2                       # arcsec / pixel (LSST)
NPIX = 64                       # stamp size
SUPER = 4                       # supersampling
PSF_FWHM = {"g": 0.80, "r": 0.73, "i": 0.71}    # arcsec, typical LSST
BAND_BT = {"g": 0.70, "r": 0.88, "i": 1.00}     # bulge colour: relative B/T per band
H0, OM = 67.77, 0.307115


def _comoving_mpc(z: np.ndarray) -> np.ndarray:
    zz = np.linspace(0, 6, 6001)
    ez = np.sqrt(OM * (1 + zz) ** 3 + 1 - OM)
    chi = np.concatenate([[0], np.cumsum(0.5 * (1 / ez[1:] + 1 / ez[:-1]) * np.diff(zz))]) * 299792.458 / H0
    return np.interp(z, zz, chi)


def arcsec_per_kpc(z) -> np.ndarray:
    da_kpc = _comoving_mpc(np.asarray(z, float)) / (1 + np.asarray(z, float)) * 1000.0
    return 206264.806 / np.maximum(da_kpc, 1e-3)


def morphology(row: int, z: float, logm: float, log_ssfr: float) -> dict:
    """Bulge/disk parameters for one galaxy (deterministic in `row`)."""
    rng = np.random.default_rng(1_000_003 * row + 17)
    p_q = 1.0 / (1.0 + math.exp((log_ssfr + 10.6) / 0.25))            # 0 star-forming ... 1 quenched
    bt = float(np.clip(0.08 + 0.72 * p_q + 0.12 * (logm - 10.5) + rng.normal(0, 0.08), 0.0, 0.95))
    m = 10 ** logm / 5e10
    re_disk = 7.24 * m ** 0.25 * ((1 + z) / 1.25) ** -0.75 * 10 ** rng.normal(0, 0.15)     # kpc
    re_bulge = 3.98 * m ** 0.75 * ((1 + z) / 1.25) ** -1.48 * 10 ** rng.normal(0, 0.15)
    re_bulge = min(re_bulge, 0.8 * re_disk)
    cosi = rng.uniform(0, 1)
    q_disk = math.sqrt(cosi ** 2 * (1 - 0.2 ** 2) + 0.2 ** 2)
    q_bulge = rng.uniform(0.6, 1.0)
    pa = rng.uniform(0, 180)
    scale = float(arcsec_per_kpc(z))
    re_tot_kpc = (1 - bt) * re_disk + bt * re_bulge                       # flux-weighted, for captions
    return {"bt": bt, "re_disk_kpc": re_disk, "re_bulge_kpc": re_bulge, "re_kpc": re_tot_kpc,
            "re_arcsec": re_tot_kpc * scale, "arcsec_per_kpc": scale, "q_disk": q_disk, "q_bulge": q_bulge,
            "pa_deg": pa, "q": (1 - bt) * q_disk + bt * q_bulge}


def _sersic(re_px: float, n: float, q: float, pa_deg: float, size: int) -> np.ndarray:
    bn = 1.9992 * n - 0.3271
    c = (np.arange(size) - size / 2 + 0.5)
    x, y = np.meshgrid(c, c)
    t = math.radians(pa_deg)
    u = x * math.cos(t) + y * math.sin(t)
    v = (-x * math.sin(t) + y * math.cos(t)) / max(q, 0.05)
    r = np.hypot(u, v) / max(re_px, 0.3)
    img = np.exp(-bn * ((r + 1e-4) ** (1.0 / n) - 1.0))
    return img / img.sum()


def _gauss_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    rad = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2); k /= k.sum()
    pad = np.pad(img, rad, mode="constant")
    tmp = np.apply_along_axis(lambda a: np.convolve(a, k, mode="valid"), 1, pad)
    return np.apply_along_axis(lambda a: np.convolve(a, k, mode="valid"), 0, tmp)


def render(row: int, z: float, logm: float, log_ssfr: float, mags: dict[str, float]) -> tuple[np.ndarray, dict]:
    """Returns (3, NPIX, NPIX) float32 images in nJy/pixel for bands (g, r, i), and the morphology dict."""
    mp = morphology(row, z, logm, log_ssfr)
    hr = NPIX * SUPER
    px = PIX / SUPER
    disk = _sersic(mp["re_disk_kpc"] * mp["arcsec_per_kpc"] / px, 1.0, mp["q_disk"], mp["pa_deg"], hr)
    bulge = _sersic(mp["re_bulge_kpc"] * mp["arcsec_per_kpc"] / px, 4.0, mp["q_bulge"], mp["pa_deg"], hr)
    out = np.zeros((3, NPIX, NPIX), np.float32)
    for j, b in enumerate("gri"):
        m = mags.get(b, np.nan)
        flux = 10 ** (-0.4 * (m - 31.4)) if np.isfinite(m) else 0.0                 # nJy
        bt = min(0.98, mp["bt"] * BAND_BT[b])
        hi = flux * ((1 - bt) * disk + bt * bulge)
        hi = _gauss_blur(hi, PSF_FWHM[b] / 2.3548 / px)
        out[j] = hi.reshape(NPIX, SUPER, NPIX, SUPER).sum((1, 3))
    return out, mp


# channel weights making g-r = 0.6, r-i = 0.3 neutral: star-forming galaxies look blue, quenched ones red
RGB_WEIGHTS = (2.29, 1.32, 1.0)   # (g, r, i)


def to_rgb(img: np.ndarray, alpha: float = 0.003, Q: float = 8.0) -> np.ndarray:
    """Lupton+04 asinh colour composite: R = i, G = r, B = g, with a FIXED stretch for every galaxy
    (so apparent brightness and size stay physical). Returns uint8 (NPIX, NPIX, 3)."""
    g, r, i = (img[k] * RGB_WEIGHTS[k] for k in range(3))
    I = (g + r + i) / 3.0 + 1e-12
    f = np.arcsinh(alpha * Q * I) / Q
    rgb = np.stack([i, r, g], -1) * (f / I)[..., None]
    mx = np.maximum(rgb.max(-1, keepdims=True), 1.0)
    rgb = np.where(mx > 1, rgb / mx, rgb)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- driver
_G: dict = {}


def _init(src: str):
    from supermock_plugin import SCALARS, decode
    arr, meta = decode(Path(src))
    names = meta["phot_names"]
    _G["z"], _G["m"] = arr["scalars"][:, SCALARS.index("redshift")], arr["scalars"][:, SCALARS.index("log_mstar_zobs")]
    _G["ssfr"] = arr["scalars"][:, -1]                                          # derived log_ssfr (last column)
    _G["mags"] = {b: arr["phot"][:, names.index("LSST_" + b)] for b in "gri"}


def _work(rows):
    imgs, morphs = [], []
    for r in rows:
        img, mp = render(int(r), float(_G["z"][r]), float(_G["m"][r]), float(_G["ssfr"][r]),
                         {b: float(_G["mags"][b][r]) for b in "gri"})
        imgs.append(img); morphs.append([mp[k] for k in ("bt", "re_kpc", "re_arcsec", "q", "pa_deg", "arcsec_per_kpc")])
    return rows, np.stack(imgs), np.asarray(morphs, np.float32)


def main():
    """python stamps.py --source $SUPERMOCK_DATA --out ${SCIGLOT_WORK:-runs}/supermock/stamps [--workers 64]
    -> stamps_f16.npy (N, 3, 64, 64) nJy/pixel (float16, clipped to its range) and morph.npy (N, 6)."""
    import argparse
    import os
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.environ.get("SUPERMOCK_DATA"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("SCIGLOT_WORK", "runs"), "supermock", "stamps"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()
    if not a.source:
        ap.error("--source (or $SUPERMOCK_DATA) is required")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    _init(a.source)
    N = len(_G["z"])
    stamps = np.lib.format.open_memmap(out / "stamps_f16.npy", mode="w+", dtype=np.float16, shape=(N, 3, NPIX, NPIX))
    morph = np.zeros((N, 6), np.float32)
    lim = float(np.finfo(np.float16).max)
    jobs = [np.arange(s, min(N, s + a.chunk)) for s in range(0, N, a.chunk)]
    with Pool(a.workers, initializer=_init, initargs=(a.source,)) as pool:
        for k, (rows, imgs, mph) in enumerate(pool.imap_unordered(_work, jobs)):
            stamps[rows] = np.clip(imgs, -lim, lim); morph[rows] = mph
            if k % 50 == 0:
                print(f"{k + 1}/{len(jobs)} chunks", flush=True)
    stamps.flush(); np.save(out / "morph.npy", morph)
    print(f"wrote {N} cutouts to {out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
