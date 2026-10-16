"""Batches of normalised modality tensors from an ArrayStore.

Two access paths:
* ``InMemory`` — load visible modalities of a split into (device) memory once; fastest for up to ~1e7 rows.
* ``batch_from_store`` — gather arbitrary rows from the memory-mapped store (any size).
Batches are dicts ``{modality: tensor}``; missing values are NaN (float) / -1 (categorical).
"""

from __future__ import annotations

import numpy as np
import torch

from .normalize import Normalizer


def batch_from_store(store, rows, modalities=None, norm: Normalizer | None = None, device="cpu") -> dict:
    norm = norm or Normalizer(store.schema, store.stats)
    mods = modalities or store.schema.visible()
    out = {}
    for k in mods:
        m = store.schema.modalities[k]
        a = store.take(k, rows)
        if m.type == "categorical":
            out[k] = torch.as_tensor(a.astype(np.int64), device=device)
        else:
            out[k] = norm.encode(k, torch.as_tensor(a.astype(np.float32), device=device))
    return out


class InMemory:
    """All rows of the chosen splits, normalised, resident on `device`."""

    def __init__(self, store, splits=("train",), modalities=None, device="cpu", max_rows: int | None = None,
                 chunk: int = 50_000):
        self.store = store
        self.norm = Normalizer(store.schema, store.stats)
        rows = np.concatenate([store.ids_of(s) for s in splits])
        if max_rows and len(rows) > max_rows:
            rows = np.sort(np.random.default_rng(0).choice(rows, max_rows, replace=False))
        self.rows = rows
        self.device = torch.device(device)
        self.data = {}
        for k in modalities or store.schema.visible():
            # normalise in chunks; keep float16 modalities (e.g. large images) in float16 on the device
            dt = torch.float16 if store.schema.modalities[k].dtype == "float16" else None
            parts = []
            for s in range(0, len(rows), chunk):
                t = batch_from_store(store, rows[s:s + chunk], [k], self.norm, "cpu")[k]
                parts.append((t.to(dt) if dt is not None else t).to(self.device))
            self.data[k] = torch.cat(parts)

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, idx: torch.Tensor, modalities=None) -> dict:
        idx = idx.to(self.device)
        return {k: (v[idx].float() if v.dtype == torch.float16 else v[idx])
                for k, v in self.data.items() if modalities is None or k in modalities}


def apply_preset(batch: dict, schema, preset) -> dict:
    """Keep only what a preset shows: whole modalities, or a subset of named features (others -> missing)."""
    p = schema.preset(preset)
    out = {}
    for k, v in batch.items():
        if k not in p:
            continue
        if p[k] == "all":
            out[k] = v
            continue
        m = schema.modalities[k]
        names = m.names or m.features
        keep = torch.zeros(len(names), dtype=torch.bool, device=v.device)
        for n in p[k]:
            keep[names.index(n)] = True
        if m.type == "categorical":
            out[k] = torch.where(keep, v, torch.full_like(v, -1))
        elif m.type == "set":
            out[k] = torch.where(keep, v, torch.full_like(v, float("nan")))
        else:
            out[k] = torch.where(keep, v, torch.full_like(v, float("nan")))
    return out
