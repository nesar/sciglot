"""Classical baselines on the same store + test split as the FM evaluation (light curve only, no colour).

  var_class: majority class; HistGradientBoosting on 12 summary statistics of the light curve + periodogram peak
  period:    Lomb-Scargle-style least-squares periodogram peak (1.2 - 50 d) on the light curve;
             the same with the EB "2x" alias resolved by the GBDT classifier (EB periodograms peak at P/2)

    python baseline.py runs/store [--out runs/baseline.json]
"""

import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from sciglot import ArrayStore

FREQ = 1 / np.exp(np.linspace(np.log(1.2), np.log(50), 600))


def periodogram(y, t):
    """Least-squares sinusoid power on a fixed frequency grid, NaNs ignored. y: (N, L)."""
    ok = np.isfinite(y)
    yc = np.where(ok, y - np.nanmean(y, 1, keepdims=True), 0.0)
    w = ok.astype(float)
    pw = np.zeros((len(y), len(FREQ)))
    for j, f in enumerate(FREQ):
        c, s = np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)
        cc, ss, cs = (w * c * c).sum(1), (w * s * s).sum(1), (w * c * s).sum(1)
        yc_c, yc_s = (yc * c).sum(1), (yc * s).sum(1)
        det = cc * ss - cs ** 2 + 1e-9
        a, b = (ss * yc_c - cs * yc_s) / det, (cc * yc_s - cs * yc_c) / det
        pw[:, j] = a * yc_c + b * yc_s
    return pw / ((yc ** 2).sum(1, keepdims=True) + 1e-12)


def features(y, t):
    pw = periodogram(y, t)
    k = pw.argmax(1)
    d = np.diff(y, axis=1)
    q = np.nanpercentile(y, [2, 25, 50, 75, 98], axis=1).T
    f = np.column_stack([np.nanstd(y, 1), q, q[:, 4] - q[:, 0], np.nanmean(((y - q[:, 2:3]) / (np.nanstd(y, 1, keepdims=True) + 1e-9)) ** 3, 1),
                         np.nanstd(d, 1) / (np.nanstd(y, 1) + 1e-9), pw.max(1), np.log(1 / FREQ[k]),
                         np.isfinite(y).mean(1)])
    return f, 1 / FREQ[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    st = ArrayStore(a.store)
    g = st.schema.modalities["lc"].grid or {}
    t = g.get("start", 0.0) + g.get("step", 1.0) * np.arange(st.schema.modalities["lc"].length)
    tr, te = st.ids_of("train"), st.ids_of("test")
    pn = st.schema.modalities["props"].names.index("period")
    ytr, yte = st.take("cls", tr)[:, 0], st.take("cls", te)[:, 0]
    Ftr, _ = features(st.take("lc", tr).astype(float), t)
    Fte, Pte = features(st.take("lc", te).astype(float), t)
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Ftr, ytr)
    pc = clf.predict(Fte)
    res = {"var_class/acc/majority": float(np.mean(yte == np.bincount(ytr).argmax())),
           "var_class/acc/gbdt_lc_features": float(np.mean(pc == yte))}
    ptrue = st.take("props", te)[:, pn]
    ok = np.isfinite(ptrue)
    for tag, p in (("periodogram_peak", Pte), ("periodogram_eb2x", np.where(pc == 2, 2 * Pte, Pte))):
        res[f"period/mae/{tag}"] = float(np.mean(np.abs(p[ok] - ptrue[ok])))
        res[f"period/rel/{tag}"] = float(np.median(np.abs(p[ok] - ptrue[ok]) / ptrue[ok]))
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
