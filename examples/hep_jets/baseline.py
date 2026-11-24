"""Trivial / classical baselines on the same store + test split as the FM evaluation.

  jet_class: majority class; sklearn HistGradientBoosting on the six jet scalars (pt, eta, mass, n_constituents,
             tau21, tau32) -- a strong, physics-engineered baseline the FM does NOT get under `constituents_only`
  mass:      train-mean predictor; gradient boosting on (pt, eta, n_constituents, tau21, tau32)

    python baseline.py runs/store [--out runs/baseline.json]
"""

import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from sciglot import ArrayStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    st = ArrayStore(a.store)
    tr, te = st.ids_of("train"), st.ids_of("test")
    names = st.schema.modalities["jet"].names
    Xtr, Xte = st.take("jet", tr), st.take("jet", te)
    ytr, yte = st.take("label", tr)[:, 0], st.take("label", te)[:, 0]
    mi = names.index("mass")
    res = {"jet_class/acc/majority": float(np.mean(yte == np.bincount(ytr).argmax()))}
    clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr, ytr)
    res["jet_class/acc/gbdt_jet_scalars"] = float(clf.score(Xte, yte))
    m_tr, m_te = Xtr[:, mi], Xte[:, mi]
    res["mass/mae/train_mean"] = float(np.mean(np.abs(m_te - m_tr.mean())))
    others = [j for j in range(len(names)) if j != mi]
    reg = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(Xtr[:, others], m_tr)
    p = reg.predict(Xte[:, others])
    res["mass/mae/gbdt_other_scalars"] = float(np.mean(np.abs(p - m_te)))
    res["mass/rel/gbdt_other_scalars"] = float(np.median(np.abs(p - m_te) / m_te))
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
