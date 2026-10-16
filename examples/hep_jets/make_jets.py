"""Seeded synthetic boosted-jet generator: QCD (1-prong), W -> qq (2-prong), top -> bW -> bqq (3-prong).

Toy physics, but internally consistent (every jet-level number is computed from the stored constituents):
  * events contain two jets of the same process (QCD dijet, WW, ttbar) and share one pileup level, so jets of the
    same event are correlated -> the ingest uses a `group` split on event_id;
  * a parent of transverse momentum P and mass m splits (small-angle, 2-D in eta-phi) into daughters with momentum
    fractions z, 1-z separated by dR from m^2 ~ m2^2 / (1 - z) + z (1-z) P^2 dR^2 (m2: mass of daughter 2), the pT-weighted
    centroid preserved; top -> b + W(80.4) -> b + q + q; W -> q q; QCD = one hard parton plus a soft, collinear,
    falling-spectrum emission (and sometimes a second one);
  * each prong hadronises into a Poisson number of massless particles, Dirichlet pT sharing, Gaussian spread;
  * soft pileup particles (count ~ Poisson(mu / 3)) are sprinkled uniformly over the R = 0.8 disc;
  * constituents are pT-ordered, truncated / NaN-padded to 64, with features
        [log_pt, d_eta, d_phi, log_e]   (log10 GeV, relative to the pT-weighted jet axis);
  * jet-level: pt, eta, mass (from the constituent four-vectors), n_constituents, tau21, tau32
    (N-subjettiness with pT-weighted k-means axes, R0 = 0.8).

Writes  <out>/constituents.npy  (N, 64, 4) float32  and  <out>/jets.parquet  (one row per jet).

    python make_jets.py --n 30000 --out data
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

MAX_ITEMS = 64
R0 = 0.8
CLASSES = ["QCD", "W", "top"]
PU_MU = [20, 40, 60, 80]            # pileup bins 0..3
M_W, M_T = 80.4, 172.8


def _split(rng, p_center, P, m, zlo, zhi, m2=0.0):
    """Two-body splitting in the (eta, phi) plane -> [(center, pT z), (center, pT (1-z))].
    Daughter 1 is massless, daughter 2 has mass m2:  m^2 ~ m2^2 / (1 - z) + z (1 - z) P^2 dR^2."""
    z = rng.uniform(zlo, zhi)
    dr = min(np.sqrt(max(m ** 2 - m2 ** 2 / (1 - z), 1.0)) / (P * np.sqrt(z * (1 - z))), 0.75)
    th = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(th), np.sin(th)])
    return [(p_center + (1 - z) * dr * u, z * P), (p_center - z * dr * u, (1 - z) * P)]


def _prongs(rng, cls, P):
    c = np.zeros(2)
    if cls == 1:                                            # W -> q q
        return _split(rng, c, P, rng.normal(M_W, 2.1), 0.15, 0.85)
    if cls == 2:                                            # t -> b W, W -> q q
        mw = rng.normal(M_W, 2.1)
        (cb, pb), (cw, pw) = _split(rng, c, P, rng.normal(M_T, 1.5), 0.2, 0.7, m2=mw)
        return [(cb, pb)] + _split(rng, cw, pw, mw, 0.15, 0.85)
    # QCD: hard core + soft collinear emission(s) with a falling mass spectrum
    m = 5 + rng.exponential(25)
    out = _split(rng, c, P, m, 0.02, 0.15)
    if rng.random() < 0.35:                                 # occasional second emission off the hard core
        (c0, p0), soft = out[1], out[0]
        out = [soft] + _split(rng, c0, p0, 5 + rng.exponential(20), 0.02, 0.12)
    return out


def _hadronise(rng, center, pt):
    n = max(1, rng.poisson(3 + pt / 35))
    frac = rng.dirichlet(np.full(n, 0.6))
    sig = 0.005 + 0.3 / max(pt, 20)
    pos = center + rng.normal(0, sig, (n, 2)) * np.sqrt(1 - frac)[:, None]   # harder particles closer to the axis
    return pt * frac, pos


def _tau(pt, pos, N, iters=6):
    """N-subjettiness with pT-weighted k-means axes (init: hardest particle, then farthest-point)."""
    if len(pt) <= N:
        return 0.0
    ax = [pos[0]]
    for _ in range(1, N):
        d = np.min([np.sum((pos - a) ** 2, 1) for a in ax], 0) * pt
        ax.append(pos[int(np.argmax(d))])
    ax = np.array(ax)
    for _ in range(iters):
        d = np.sqrt(((pos[:, None] - ax[None]) ** 2).sum(-1))
        k = d.argmin(1)
        for j in range(N):
            s = k == j
            if s.any():
                ax[j] = (pt[s, None] * pos[s]).sum(0) / pt[s].sum()
    d = np.sqrt(((pos[:, None] - ax[None]) ** 2).sum(-1)).min(1)
    return float((pt * d).sum() / (pt.sum() * R0))


def make_jet(rng, cls, P, eta0, mu):
    pts, poss = [], []
    for center, ppt in _prongs(rng, cls, P):
        a, b = _hadronise(rng, center, ppt)
        pts.append(a); poss.append(b)
    npu = rng.poisson(mu / 3)                               # soft pileup over the jet area
    r, th = R0 * np.sqrt(rng.random(npu)), rng.uniform(0, 2 * np.pi, npu)
    pts.append(rng.exponential(0.5, npu) + 0.1); poss.append(np.stack([r * np.cos(th), r * np.sin(th)], 1))
    pt, pos = np.concatenate(pts), np.concatenate(poss)
    keep = np.hypot(pos[:, 0], pos[:, 1]) < R0               # jet clustering radius
    pt, pos = pt[keep], pos[keep]
    o = np.argsort(-pt)[:MAX_ITEMS]
    pt, pos = pt[o], pos[o]
    eta, phi = eta0 + pos[:, 0], pos[:, 1]
    # four-vectors (massless constituents)
    px, py, pz, e = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), pt * np.cosh(eta)
    jpx, jpy, jpz, je = px.sum(), py.sum(), pz.sum(), e.sum()
    jpt = np.hypot(jpx, jpy)
    jmass = np.sqrt(max(je ** 2 - jpx ** 2 - jpy ** 2 - jpz ** 2, 0.0))
    jeta = np.arcsinh(jpz / jpt)
    jphi = np.arctan2(jpy, jpx)
    deta, dphi = eta - jeta, (phi - jphi + np.pi) % (2 * np.pi) - np.pi
    rel = np.stack([deta, dphi], 1)
    tau1, tau2, tau3 = (_tau(pt, rel, k) for k in (1, 2, 3))
    feats = np.full((MAX_ITEMS, 4), np.nan, np.float32)
    feats[: len(pt)] = np.stack([np.log10(pt), deta, dphi, np.log10(e)], 1)
    jet = dict(pt=jpt, eta=jeta, mass=jmass, n_constituents=float(len(pt)),
               tau21=tau2 / tau1 if tau1 > 0 else np.nan, tau32=tau3 / tau2 if tau2 > 0 else np.nan)
    return feats, jet


def generate(n: int, seed: int = 0, n_runs: int = 20):
    rng = np.random.default_rng(seed)
    n_ev = (n + 1) // 2
    ev_cls = rng.choice(3, n_ev, p=[0.4, 0.3, 0.3])
    ev_pu = rng.integers(0, 4, n_ev)
    ev_run = rng.integers(0, n_runs, n_ev)
    cons = np.full((n, MAX_ITEMS, 4), np.nan, np.float32)
    rows = []
    for i in range(n):
        ev = i // 2
        P = 400 + rng.pareto(3.0) * 250                     # falling pT spectrum above 400 GeV
        P = min(P, 1500.0)
        eta0 = rng.uniform(-2.0, 2.0)
        cons[i], jet = make_jet(rng, int(ev_cls[ev]), P, eta0, PU_MU[ev_pu[ev]])
        rows.append({"jet_id": i, "event_id": ev, "run_id": int(ev_run[ev]), "pileup_bin": int(ev_pu[ev]),
                     "jet_class": int(ev_cls[ev]), **jet})
    df = pd.DataFrame(rows)
    df[["pt", "eta", "mass", "n_constituents", "tau21", "tau32"]] = \
        df[["pt", "eta", "mass", "n_constituents", "tau21", "tau32"]].astype(np.float32)
    return cons, df


def write(out, n: int, seed: int = 0) -> pd.DataFrame:
    cons, df = generate(n, seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "constituents.npy", cons)
    df.to_parquet(out / "jets.parquet", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    t0 = time.time()
    df = write(a.out, a.n, a.seed)
    print(f"wrote {len(df):,} jets to {a.out}/ in {time.time() - t0:.1f}s")
    print(df.groupby("jet_class")[["pt", "mass", "n_constituents", "tau21", "tau32"]].median().rename(
        index=dict(enumerate(CLASSES))).round(3).to_string())


if __name__ == "__main__":
    main()
