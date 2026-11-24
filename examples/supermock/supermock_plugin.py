"""SuperMock v3 plugin for sciglot: adapter, derived facts, and the cutout image transform.

    sciglot ingest --adapter supermock --config ingest.yaml --plugins examples/supermock/supermock_plugin.py

Reads the viewer's detail shards (github.com/nesar/supermock3d data/details/*.bin), decodes the uint16 blocks,
and writes an ArrayStore with modalities
    sed, phot (wavelength-sorted), sfh, mah, mah_host      sequences (histories truncated at z_obs)
    scalars                                                physical scalars (+ age_obs, log_sfr, log_ssfr)
    stamp                                                  LSST-like g/r/i cutout (64x64), optional
    morph, sky                                             aux: assigned cutout morphology; ra/dec
Split: RA wedges of 36 deg (wedge 0 -> test, 1 -> val), so evaluation is on unseen sky.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from sciglot.data.store import StoreWriter
from sciglot.registry import ADAPTERS, FACT_HOOKS, IMAGE_TRANSFORMS
from sciglot.schema import Schema

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SCALARS = ["redshift", "log_mstar_zobs", "log_mpeak", "log_mhalo_now", "central", "merged", "age_t50", "age_t25",
           "age_infall", "log_lbol", "log_l8_33", "Mabs_u", "Mabs_g", "Mabs_r", "Mabs_i", "Mabs_z", "Mabs_W1",
           "Mabs_W2", "Mabs_W3", "Mabs_W4"]
DERIVED = ["age_obs", "log_sfr", "log_ssfr"]
MORPH = ["bt", "re_kpc", "re_arcsec", "q", "pa_deg"]


def _dequant(v, lo, hi):
    out = lo + (v.astype(np.float32) - 1.0) / 65534.0 * (hi - lo)
    out[v == 0] = np.nan
    return out


def decode(src: Path):
    d = json.loads((src / "details.json").read_text())
    widths = [(b["name"], b["dtype"], b["width"]) for b in d["layout"]]
    blocks = {n: [] for n, _, _ in widths}
    for sh in d["shards"]:
        raw = (src / "details" / sh["file"]).read_bytes()
        n, off = sh["n"], 0
        for name, dt, w in widths:
            dtype = np.dtype(dt).newbyteorder("<")
            blocks[name].append(np.frombuffer(raw, dtype=dtype, count=n * w, offset=off).reshape(n, w))
            off += n * w * dtype.itemsize
    a = {k: np.concatenate(v) for k, v in blocks.items()}
    q = d["quant"]
    out = {k: _dequant(a[k], q[k]["lo"], q[k]["hi"]) for k in ("sed", "phot", "sfh", "mah", "mah_host")}
    col = {n: a["scalars"][:, i].astype(np.float32) for i, n in enumerate(d["scalars"])}
    wl = np.asarray(d["phot_wl_um"]); order = np.argsort(wl, kind="stable")
    out["phot"] = out["phot"][:, order]; out["phot"][out["phot"] > 35] = np.nan
    sfh_age, sfh_z, mah_age = np.asarray(d["sfh_age_gyr"]), np.asarray(d["sfh_redshift"]), np.asarray(d["mah_age_gyr"])
    age_obs = np.interp(col["redshift"], sfh_z[::-1], sfh_age[::-1]).astype(np.float32)
    out["sfh"][sfh_age[None] > age_obs[:, None] + 1e-3] = np.nan
    for k in ("mah", "mah_host"):
        out[k][mah_age[None] > age_obs[:, None] + 1e-3] = np.nan
    fin = np.isfinite(out["sfh"])
    N = len(age_obs)
    last = np.where(fin.any(1), out["sfh"].shape[1] - 1 - np.argmax(fin[:, ::-1], 1), -1)
    log_sfr = np.where(last >= 0, out["sfh"][np.arange(N), np.clip(last, 0, None)], np.nan).astype(np.float32)
    out["scalars"] = np.stack([col[n] for n in SCALARS] + [age_obs, log_sfr, log_sfr - col["log_mstar_zobs"]], 1)
    out["sky"] = np.stack([col["ra"], col["dec"]], 1)
    meta = {"phot_names": [d["phot_names"][i] for i in order], "phot_wl_um": wl[order].tolist(),
            "sfh_age_gyr": sfh_age.tolist(), "mah_age_gyr": mah_age.tolist(), "index": a["index"][:, 0].tolist()}
    return out, meta


def schema_dict(with_stamp: bool, meta: dict) -> dict:
    mods = {
        "sed": {"type": "sequence", "length": 500, "patch": 25, "grid": {"name": "wavelength_um", "lo": 0.09, "hi": 35.0, "log": True}},
        "phot": {"type": "sequence", "length": 118, "patch": 6},
        "sfh": {"type": "sequence", "length": 117, "patch": 8},
        "mah": {"type": "sequence", "length": 101, "patch": 8},
        "mah_host": {"type": "sequence", "length": 101, "patch": 8},
        "scalars": {"type": "scalars", "names": SCALARS + DERIVED},
        "sky": {"type": "scalars", "names": ["ra", "dec"], "role": "aux"},
    }
    presets = {"observation": {"sed": "all", "phot": "all"},
               "observation_spec_z": {"sed": "all", "phot": "all", "scalars": ["redshift"]}}
    if with_stamp:
        mods["stamp"] = {"type": "image", "shape": [3, 64, 64], "patch": 8, "norm": "asinh", "dtype": "float16", "role": "input"}
        mods["morph"] = {"type": "scalars", "names": MORPH, "role": "aux"}
        presets["image_only"] = {"stamp": "all"}
        presets["observation_image"] = {"sed": "all", "phot": "all", "stamp": "all"}
    return {"name": "supermock_v3", "object": "galaxy", "facts_hook": "supermock",
            "plugins": [str(HERE / "supermock_plugin.py")], "modalities": mods, "presets": presets,
            "meta": {k: meta[k] for k in ("phot_names", "phot_wl_um", "sfh_age_gyr", "mah_age_gyr")}}


@ADAPTERS.register("supermock")
def supermock_adapter(cfg: dict):
    src = Path(cfg["source"])
    arr, meta = decode(src)
    N = len(arr["scalars"])
    stamps = None
    if cfg.get("stamps"):                         # pre-rendered (N, 3, 64, 64) float16 + morph (N, 6)
        stamps = np.load(cfg["stamps"], mmap_mode="r")
        morph = np.load(cfg["morph"])[:, :5]
        assert len(stamps) == N, (len(stamps), N)
    schema = Schema.from_dict(schema_dict(stamps is not None, meta))
    wedge = (np.mod(arr["sky"][:, 0], 360.0) // 36.0).astype(int)
    split = np.zeros(N, np.int8); split[wedge == 1] = 1; split[wedge == 0] = 2
    w = StoreWriter(cfg["out"], schema, source=str(src))
    step = int(cfg.get("chunk_rows", 50_000))
    for a in range(0, N, step):
        b = min(N, a + step)
        chunk = {k: arr[k][a:b] for k in ("sed", "phot", "sfh", "mah", "mah_host", "scalars", "sky")}
        if stamps is not None:
            chunk["stamp"] = np.asarray(stamps[a:b]); chunk["morph"] = morph[a:b]
        w.append(chunk, split[a:b], np.asarray(meta["index"][a:b]))
    return w.close()


@FACT_HOOKS.register("supermock")
def supermock_facts(raw: dict, schema) -> dict:
    """Formation history from the truncated SFH, host-halo mass, infall time, LSST colours, cutout morphology words."""
    meta = schema.meta
    ages = np.asarray(meta["sfh_age_gyr"])
    names = schema.modalities["scalars"].names
    s = dict(zip(names, map(float, raw["scalars"])))
    f = {}
    sfh = np.asarray(raw["sfh"], np.float64); ok = np.isfinite(sfh)
    if ok.sum() >= 3:
        edges = np.concatenate([[0.0], 0.5 * (ages[1:] + ages[:-1]), [ages[-1]]])
        mass = np.where(ok, 10.0 ** sfh, 0.0) * np.diff(edges) * 1e9
        cum = np.cumsum(mass)
        f["lookback_t50"] = max(0.0, s["age_obs"] - float(np.interp(0.5 * cum[-1], cum, ages)))
        f["lookback_peak"] = max(0.0, s["age_obs"] - float(ages[np.nanargmax(np.where(ok, sfh, -np.inf))]))
        f["sfr_change_dex"] = float(s["log_sfr"] - np.nanmax(sfh[ok]))
    mh = np.asarray(raw["mah_host"], np.float64)
    f["log_mhost"] = float(mh[np.isfinite(mh)][-1]) if np.isfinite(mh).any() else None
    f["infall_lookback"] = max(0.0, s["age_obs"] - s["age_infall"]) if math.isfinite(s["age_infall"]) else None
    pn = meta["phot_names"]; ph = np.asarray(raw["phot"], np.float64)
    g, r, i = (ph[pn.index(f"LSST_{b}")] for b in "gri")
    f.update({"mag_i": float(i), "g_r": float(g - r), "r_i": float(r - i)})
    if "morph" in raw:
        f.update(dict(zip(MORPH, map(float, raw["morph"]))))
    return f


@IMAGE_TRANSFORMS.register("supermock_lupton")
def supermock_lupton(img, spec=None):
    """Raw g/r/i nJy cutouts -> the same fixed-stretch Lupton RGB the cutouts were designed with (stamps.to_rgb)."""
    import torch
    from stamps import RGB_WEIGHTS
    x = torch.nan_to_num(img.float(), nan=0.0)
    w = torch.tensor(RGB_WEIGHTS, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    g, r, i = (x * w).unbind(1)
    alpha, Q = 0.003, 8.0
    I = (g + r + i) / 3.0 + 1e-12
    f = torch.asinh(alpha * Q * I) / Q
    rgb = torch.stack([i, r, g], 1) * (f / I)[:, None]
    mx = rgb.amax(1, keepdim=True).clamp_min(1.0)
    return (rgb / mx).clamp(0, 1)
