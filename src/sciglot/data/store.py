"""ArrayStore: a dataset-agnostic, chunked, memory-mappable on-disk format.

    <root>/
      schema.yaml            the dataset schema (sciglot.schema)
      store.json             {n, chunks: [rows per chunk], created, source, ...}
      split.npy              (N,) int8   0 train, 1 val, 2 test (any integer scheme works; names in store.json)
      ids.npy                (N,) int64  original record ids
      <modality>/part-00000.npy ...      (rows, *feature_shape) per chunk (float32/float16/int32)
      stats.json             normalisation statistics (fit on the train split; sciglot.data.normalize)

Writers append records in chunks of any size, so very large datasets (hundreds of millions of rows) are written
and read without ever being fully in memory. Readers memory-map every chunk and gather rows with ``take``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from ..schema import Schema

SPLITS = {"train": 0, "val": 1, "test": 2}


class StoreWriter:
    def __init__(self, root: str | Path, schema: Schema, source: str = "", split_names: dict | None = None):
        self.root = Path(root)
        self.schema = schema
        self.root.mkdir(parents=True, exist_ok=True)
        for m in schema.modalities:
            (self.root / m).mkdir(exist_ok=True)
        schema.dump(self.root / "schema.yaml")
        self.chunks: list[int] = []
        self.splits: list[np.ndarray] = []
        self.ids: list[np.ndarray] = []
        self.meta = {"source": source, "splits": split_names or SPLITS}

    def append(self, arrays: dict[str, np.ndarray], split: np.ndarray, ids: np.ndarray | None = None) -> None:
        n = len(split)
        k = len(self.chunks)
        for name, spec in self.schema.modalities.items():
            if name not in arrays:
                raise KeyError(f"chunk {k}: missing modality '{name}'")
            a = np.asarray(arrays[name])
            if a.shape != (n, *spec.feature_shape()):
                raise ValueError(f"{name}: expected {(n, *spec.feature_shape())}, got {a.shape}")
            dt = np.int32 if spec.type == "categorical" else np.dtype(spec.dtype)
            if np.issubdtype(dt, np.floating) and np.finfo(dt).max < np.finfo(np.float32).max:
                lim = float(np.finfo(dt).max)            # e.g. float16: values beyond 65504 would become inf
                over = np.abs(np.nan_to_num(a.astype(np.float64, copy=False))) > lim
                if over.any():
                    self.meta.setdefault("clipped", {}).setdefault(name, 0)
                    self.meta["clipped"][name] += int(over.sum())
                    print(f"[sciglot] {name}: {int(over.sum())} values exceed {dt} range in chunk {k}; clipped to +-{lim:g}")
                    a = np.clip(a, -lim, lim)
            np.save(self.root / name / f"part-{k:05d}.npy", a.astype(dt, copy=False))
        self.chunks.append(n)
        self.splits.append(np.asarray(split, np.int8))
        self.ids.append(np.arange(sum(self.chunks) - n, sum(self.chunks)) if ids is None else np.asarray(ids, np.int64))

    def close(self) -> "ArrayStore":
        np.save(self.root / "split.npy", np.concatenate(self.splits))
        np.save(self.root / "ids.npy", np.concatenate(self.ids))
        info = {**self.meta, "n": int(sum(self.chunks)), "chunks": self.chunks, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (self.root / "store.json").write_text(json.dumps(info, indent=1))
        store = ArrayStore(self.root)
        from .normalize import fit_stats
        fit_stats(store)
        return ArrayStore(self.root)


class ArrayStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.schema = Schema.load(self.root / "schema.yaml")
        self.info = json.loads((self.root / "store.json").read_text())
        self.split = np.load(self.root / "split.npy")
        self.ids = np.load(self.root / "ids.npy")
        self.offsets = np.concatenate([[0], np.cumsum(self.info["chunks"])])
        self._parts: dict[str, list[np.ndarray]] = {}
        sp = self.root / "stats.json"
        self.stats = json.loads(sp.read_text()) if sp.exists() else {}

    def __len__(self) -> int:
        return int(self.info["n"])

    def parts(self, name: str) -> list[np.ndarray]:
        if name not in self._parts:
            self._parts[name] = [np.load(self.root / name / f"part-{k:05d}.npy", mmap_mode="r")
                                 for k in range(len(self.info["chunks"]))]
        return self._parts[name]

    def preload(self, max_bytes: float = 4e9, names=None) -> list[str]:
        """Load modalities whose total size fits in `max_bytes` fully into RAM (fast random access); returns them."""
        self._ram = getattr(self, "_ram", {})
        loaded = []
        cand = sorted((names or self.schema.modalities), key=lambda k: sum(p.nbytes for p in self.parts(k)))
        used = sum(a.nbytes for a in self._ram.values())
        for k in cand:
            nb = sum(p.nbytes for p in self.parts(k))
            if k in self._ram or used + nb > max_bytes:
                continue
            self._ram[k] = np.concatenate([np.asarray(p) for p in self.parts(k)]); used += nb; loaded.append(k)
        return loaded

    def take(self, name: str, rows) -> np.ndarray:
        """Gather rows (any order) of one modality as a new array."""
        rows = np.asarray(rows, np.int64)
        ram = getattr(self, "_ram", {})
        if name in ram:
            return ram[name][rows]
        parts = self.parts(name)
        if len(parts) == 1:
            order = np.argsort(rows, kind="stable")
            out = np.asarray(parts[0][rows[order]])
            res = np.empty_like(out); res[order] = out
            return res
        k = np.searchsorted(self.offsets, rows, side="right") - 1
        shape = parts[0].shape[1:]
        out = np.empty((len(rows), *shape), parts[0].dtype)
        for c in np.unique(k):
            sel = np.nonzero(k == c)[0]
            out[sel] = parts[c][rows[sel] - self.offsets[c]]
        return out

    def ids_of(self, split: str | int) -> np.ndarray:
        code = self.info.get("splits", SPLITS).get(split, split) if isinstance(split, str) else split
        return np.nonzero(self.split == code)[0]

    def iter_chunks(self, name: str) -> Iterable[tuple[int, np.ndarray]]:
        for k, part in enumerate(self.parts(name)):
            yield int(self.offsets[k]), part

    def describe(self) -> str:
        lines = [f"ArrayStore {self.root}  n={len(self):,}  chunks={len(self.info['chunks'])}"]
        for code_name, code in self.info.get("splits", SPLITS).items():
            lines.append(f"  split {code_name:5s}: {(self.split == code).sum():,}")
        for k, m in self.schema.modalities.items():
            lines.append(f"  {k:12s} {m.type:11s} role={m.role:6s} shape={m.feature_shape()}")
        return "\n".join(lines)
