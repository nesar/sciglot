"""Seeded synthetic two-band light curves on a fixed 200-sample grid (100 days, dt = 0.5 d).

Classes (var_class)
    0 constant            flat, noise only
    1 pulsator            non-sinusoidal (fundamental + 2 harmonics, sawtooth-like) periodic brightening
    2 eclipsing binary    periodic primary + secondary eclipses (Gaussian dips), flat out of eclipse
    3 transient / flare   single fast-rise exponential-decay brightening at a random epoch, non-periodic

Stored per source
    dmag   (200,)  r-band magnitude relative to the source's mean magnitude (brighter = negative), NaN = no data
    color  (200,)  g - r colour on the same grid: pulsators are bluer when brighter, eclipses redden or blue the
                   colour depending on the companion's temperature, flares turn strongly blue; NaN = no data
    scalars        period [d] (NaN when not periodic), amplitude [peak-to-peak mag, intrinsic], mean_mag,
                   log_snr = log10(1 + amplitude / noise)  (snr itself spans 0..1000: logged so z-scoring is sane)
    aux            snr, noise (per-sample sigma in mag): stored for text facts only, never shown to the model
    var_class      0..3
Observing gaps: one seasonal gap (0-50 samples) + 5 % random dropouts; colour has 10 % extra dropouts.
Noise: sigma(mag) = 0.004 + 0.002 * 10 ** (0.3 (mean_mag - 14)) per sample (faint sources are noisy).

Writes <out>/dmag.npy, <out>/color.npy (N, 200) float32 and <out>/catalog.parquet.

    python make_lightcurves.py --n 20000 --out data
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

L, DT = 200, 0.5
T = np.arange(L) * DT
CLASSES = ["constant", "pulsator", "eclipsing binary", "flare"]


def generate(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    cls = rng.choice(4, n, p=[0.2, 0.3, 0.3, 0.2])
    mean_mag = rng.uniform(14.0, 19.5, n)
    sigma = 0.004 + 0.002 * 10 ** (0.3 * (mean_mag - 14))
    c0 = rng.uniform(0.2, 1.2, n)                               # quiescent g - r colour
    period = np.full(n, np.nan)
    amp = np.zeros(n)
    sig = np.zeros((n, L))                                      # intrinsic dmag (r band)
    col = np.zeros((n, L))                                      # intrinsic colour change
    t = T[None]
    # pulsators: brightening = negative dmag; skewed waveform via harmonics
    i = np.nonzero(cls == 1)[0]
    if len(i):
        P = np.exp(rng.uniform(np.log(1.5), np.log(30), len(i)))
        A = np.exp(rng.uniform(np.log(0.03), np.log(1.2), len(i)))
        ph = rng.uniform(0, 1, len(i))[:, None]
        x = 2 * np.pi * (t / P[:, None] + ph)
        w = np.sin(x) + 0.35 * np.sin(2 * x + 0.6) + 0.15 * np.sin(3 * x + 1.1)
        w = (w - w.min(1, keepdims=True)) / np.ptp(w, 1, keepdims=True)    # 0..1
        sig[i] = -A[:, None] * (w - 0.5)
        col[i] = 0.25 * sig[i] * rng.uniform(0.6, 1.4, len(i))[:, None]    # bluer when brighter
        period[i], amp[i] = P, A
    # eclipsing binaries: primary dip depth D1, secondary D2 < D1 at phase 0.5
    i = np.nonzero(cls == 2)[0]
    if len(i):
        P = np.exp(rng.uniform(np.log(2.0), np.log(40), len(i)))
        D1 = np.exp(rng.uniform(np.log(0.05), np.log(1.5), len(i)))
        D2 = D1 * rng.uniform(0.05, 0.8, len(i))
        wid = rng.uniform(0.02, 0.07, len(i))[:, None]                    # eclipse width in phase
        ph = (t / P[:, None] + rng.uniform(0, 1, len(i))[:, None]) % 1.0
        d1 = np.minimum(ph, 1 - ph)
        d2 = np.abs(ph - 0.5)
        sig[i] = D1[:, None] * np.exp(-0.5 * (d1 / wid) ** 2) + D2[:, None] * np.exp(-0.5 * (d2 / wid) ** 2)
        hot = rng.uniform(-0.3, 0.3, len(i))[:, None]                     # companion temperature contrast
        col[i] = hot * sig[i]
        period[i], amp[i] = P, D1
    # flares: fast rise, exponential decay
    i = np.nonzero(cls == 3)[0]
    if len(i):
        t0 = rng.uniform(5, 85, len(i))[:, None]
        A = np.exp(rng.uniform(np.log(0.2), np.log(3.0), len(i)))
        rise, tau = rng.uniform(0.3, 2, len(i))[:, None], rng.uniform(2, 15, len(i))[:, None]
        dt = t - t0
        prof = np.where(dt < 0, np.exp(dt / rise), np.exp(-dt / tau))
        sig[i] = -A[:, None] * prof
        col[i] = 0.4 * sig[i]                                           # strongly blue during the flare
        amp[i] = A
    noise = rng.normal(0, 1, (n, L)) * sigma[:, None]
    dmag = sig + noise
    color = c0[:, None] + col + rng.normal(0, 1, (n, L)) * (1.4 * sigma[:, None])
    # gaps: one seasonal gap + random dropouts (colour drops a few more points)
    gl = rng.integers(0, 51, n)
    gs = rng.integers(0, L, n)
    idx = np.arange(L)[None]
    gap = (idx >= gs[:, None]) & (idx < (gs + gl)[:, None])
    drop = rng.random((n, L)) < 0.05
    dmag[gap | drop] = np.nan
    color[gap | drop | (rng.random((n, L)) < 0.10)] = np.nan
    snr = amp / sigma
    cat = pd.DataFrame({"source_id": np.arange(n), "var_class": cls.astype(np.int32),
                        "period": period.astype(np.float32), "amplitude": amp.astype(np.float32),
                        "mean_mag": mean_mag.astype(np.float32), "log_snr": np.log10(1 + snr).astype(np.float32),
                        "snr": snr.astype(np.float32),
                        "noise": sigma.astype(np.float32)})
    return dmag.astype(np.float32), color.astype(np.float32), cat


def write(out, n: int, seed: int = 0) -> pd.DataFrame:
    dmag, color, cat = generate(n, seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dmag.npy", dmag)
    np.save(out / "color.npy", color)
    cat.to_parquet(out / "catalog.parquet", index=False)
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    t0 = time.time()
    cat = write(a.out, a.n, a.seed)
    print(f"wrote {a.n:,} light curves to {a.out}/ in {time.time() - t0:.1f}s")
    print(cat.groupby("var_class")[["period", "amplitude", "snr", "log_snr"]].median()
          .rename(index=dict(enumerate(CLASSES))).round(3).to_string())


if __name__ == "__main__":
    main()
