"""Evaluate a FoundationModel under a preset: reconstruct what was not shown, score in raw (physical) units.

Targets come from config, e.g.
    eval:
      presets: [observation]
      targets:
        - {modality: scalars, feature: redshift, metric: [nmad_1pz, outlier_1pz]}
        - {modality: scalars, feature: log_mstar, metric: mae}
        - {modality: label,   feature: jet_class, metric: acc}
        - {modality: sfh, metric: rmse}                      # whole modality, valid entries only
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.dataset import apply_preset, batch_from_store
from ..data.normalize import Normalizer
from ..registry import METRICS
from .dist import autocast


@torch.no_grad()
def predict_rows(model, store, rows, preset=None, bs: int = 2048, device=None) -> dict[str, np.ndarray]:
    """Raw-unit predictions for every visible modality of `rows`, given only what `preset` shows."""
    device = device or next(model.parameters()).device
    model.eval()
    norm = Normalizer(store.schema, store.stats)
    out: dict[str, list] = {}
    for s in range(0, len(rows), bs):
        b = batch_from_store(store, rows[s:s + bs], model.mods, norm, device)
        b = apply_preset(b, store.schema, preset)
        with autocast(device):
            pred = model.predict(b, preset)
        for k, v in pred.items():
            if store.schema.modalities[k].type != "categorical":
                v = norm.decode(k, v.float())
            out.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def score_targets(pred: dict, store, rows, targets: list[dict]) -> dict[str, float]:
    res = {}
    for t in targets:
        k = t["modality"]
        m = store.schema.modalities[k]
        p, y = pred[k], store.take(k, rows)
        tag = k
        if t.get("feature") is not None:
            names = m.names or m.features
            j = names.index(t["feature"])
            p, y = p[..., j], y[..., j]
            tag = t["feature"]
        metrics = t.get("metric", "mae")
        for mname in ([metrics] if isinstance(metrics, str) else metrics):
            fn = METRICS.get(mname)
            pv, yv = p.reshape(-1), y.reshape(-1)
            if m.type != "categorical":
                ok = np.isfinite(yv.astype(float))
                pv, yv = pv[ok], yv[ok]
            res[f"{tag}/{mname}"] = fn(pv, yv)
    return res


def evaluate(model, store, split="val", presets=("all",), targets=(), limit: int | None = None, seed: int = 0) -> dict:
    rows = store.ids_of(split)
    if limit and len(rows) > limit:
        rows = np.sort(np.random.default_rng(seed).choice(rows, limit, replace=False))
    out = {}
    for p in presets:
        pred = predict_rows(model, store, rows, None if p == "all" else p)
        for k, v in score_targets(pred, store, rows, list(targets)).items():
            out[f"{p}/{k}"] = v
    return out
