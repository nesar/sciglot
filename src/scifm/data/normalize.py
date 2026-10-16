"""Per-feature normalisation, fit on the train split and stored in <store>/stats.json.

    zscore      (x - mean) / std
    log_zscore  (log10(x) - mean) / std          (positive quantities spanning decades)
    robust      (x - median) / (1.4826 * MAD)
    asinh       asinh(x / s) / k  with s = robust scale (images / fluxes with heavy tails)
    none        unchanged
Categorical modalities are never normalised. NaN is preserved everywhere (it means "missing").
"""

from __future__ import annotations

import json

import numpy as np
import torch

MAX_FIT_ROWS = 200_000


def _sample_train(store, name):
    ids = store.ids_of("train")
    if len(ids) > MAX_FIT_ROWS:
        ids = np.sort(np.random.default_rng(0).choice(ids, MAX_FIT_ROWS, replace=False))
    return store.take(name, ids).astype(np.float64)


def fit_stats(store) -> dict:
    stats = {}
    for name, m in store.schema.modalities.items():
        if m.type == "categorical" or m.norm == "none":
            stats[name] = {"norm": "none"}
            continue
        x = _sample_train(store, name)
        if m.type == "set":                    # per-feature over all items: (N, items, F) -> (N*items, F)
            x = x.reshape(-1, x.shape[-1])
            axis = 0
        elif m.type == "image":                # per-channel: (N, C, H, W) -> (N*H*W, C)
            x = np.moveaxis(x, 1, -1).reshape(-1, x.shape[1])
            axis = 0
        else:
            axis = 0
        if m.norm == "log_zscore":
            x = np.log10(np.where(x > 0, x, np.nan))
        if m.norm in ("zscore", "log_zscore"):
            loc, scale = np.nanmean(x, axis), np.nanstd(x, axis)
        elif m.norm in ("robust", "asinh"):
            loc = np.nanmedian(x, axis)
            scale = 1.4826 * np.nanmedian(np.abs(x - loc), axis)
            if m.norm == "asinh":
                loc = np.zeros_like(loc)
        else:
            raise ValueError(f"{name}: unknown norm {m.norm}")
        scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
        loc = np.nan_to_num(loc)
        stats[name] = {"norm": m.norm, "loc": loc.tolist(), "scale": scale.tolist(),
                       "nan_frac": float(np.isnan(x).mean())}
    (store.root / "stats.json").write_text(json.dumps(stats))
    store.stats = stats
    return stats


class Normalizer:
    """Maps raw <-> model units for every modality of a store (numpy or torch)."""

    def __init__(self, schema, stats: dict):
        self.schema, self.stats = schema, stats
        self._t: dict = {}

    def _params(self, name, like):
        s = self.stats[name]
        m = self.schema.modalities[name]
        loc, scale = np.asarray(s["loc"], np.float32), np.asarray(s["scale"], np.float32)
        if m.type == "image":                       # per channel
            loc, scale = loc[:, None, None], scale[:, None, None]
        if isinstance(like, torch.Tensor):
            key = (name, like.device, like.dtype)
            if key not in self._t:
                self._t[key] = (torch.as_tensor(loc, device=like.device, dtype=like.dtype),
                                torch.as_tensor(scale, device=like.device, dtype=like.dtype))
            return self._t[key]
        return loc, scale

    def encode(self, name: str, x):
        s = self.stats.get(name, {"norm": "none"})
        if s["norm"] == "none":
            return x
        lib = torch if isinstance(x, torch.Tensor) else np
        loc, scale = self._params(name, x)
        if s["norm"] == "log_zscore":
            x = lib.log10(lib.where(x > 0, x, lib.full_like(x, float("nan"))))
        if s["norm"] == "asinh":
            return lib.arcsinh(x / scale) if lib is np else torch.asinh(x / scale)
        return (x - loc) / scale

    def decode(self, name: str, z):
        s = self.stats.get(name, {"norm": "none"})
        if s["norm"] == "none":
            return z
        lib = torch if isinstance(z, torch.Tensor) else np
        loc, scale = self._params(name, z)
        if s["norm"] == "asinh":
            return (np.sinh(z) if lib is np else torch.sinh(z)) * scale
        x = z * scale + loc
        if s["norm"] == "log_zscore":
            x = 10 ** x
        return x
