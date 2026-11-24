"""Adapters: raw data -> ArrayStore.

Generic ``files`` adapter (covers most datasets without code):

    adapter: files
    schema: schema.yaml                    # or an inline schema dict
    out: /path/to/store
    n: 305330                              # optional; inferred from the first source
    chunk_rows: 100000
    sources:                               # one entry per modality in the schema
      sed:     {path: sed.npy}                                   # .npy (memory-mapped)
      phot:    {path: data.h5, key: photometry/mags}             # HDF5 dataset
      scalars: {path: catalog.parquet, columns: [z, logm, ...]}  # Parquet / CSV columns, in schema order
      parts:   {path: jets.npz, key: constituents}               # .npz array
      label:   {path: catalog.parquet, columns: [jet_class], dtype: int}
    split:
      kind: random | column | group | file
      fractions: [0.8, 0.1, 0.1]           # train / val / test
      column: {path: catalog.parquet, name: patch_id}            # group / column kinds
      seed: 0

Custom adapters: subclass nothing — just register a function ``fn(cfg) -> ArrayStore`` (or an object with ``run``)
under ``ADAPTERS`` and call ``sciglot ingest --adapter <name> --config <yaml> --plugins my_module``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ...registry import ADAPTERS
from ...schema import Schema
from ..store import StoreWriter


class _Source:
    """Lazy row-range reader over one file."""

    def __init__(self, spec: dict):
        if "name" in spec and "columns" not in spec:          # {path, name} == one column
            spec = {**spec, "columns": [spec["name"]]}
        self.spec = spec
        p = Path(spec["path"])
        self.kind = p.suffix.lower().lstrip(".")
        if self.kind == "npy":
            self.arr = np.load(p, mmap_mode="r")
        elif self.kind == "npz":
            self.arr = np.load(p)[spec["key"]]
        elif self.kind in ("h5", "hdf5"):
            import h5py
            self.arr = h5py.File(p, "r")[spec["key"]]
        elif self.kind in ("parquet", "csv"):
            import pandas as pd
            df = pd.read_parquet(p, columns=spec.get("columns")) if self.kind == "parquet" else \
                pd.read_csv(p, usecols=spec.get("columns"))
            self.arr = df[spec["columns"]].to_numpy() if spec.get("columns") else df.to_numpy()
        else:
            raise ValueError(f"unsupported source {p}")

    def __len__(self):
        return len(self.arr)

    def read(self, a: int, b: int) -> np.ndarray:
        x = np.asarray(self.arr[a:b])
        if "dtype" in self.spec:
            x = x.astype(self.spec["dtype"])
        return x


def make_split(cfg: dict, n: int) -> np.ndarray:
    kind = cfg.get("kind", "random")
    fr = np.asarray(cfg.get("fractions", [0.8, 0.1, 0.1]), float)
    edges = np.cumsum(fr / fr.sum())[:-1]
    if kind == "random":
        # salted stream: never identical to a generator the user seeded with the same integer for their own data
        u = np.random.default_rng([int(cfg.get("seed", 0)), 0x5C1F]).random(n)
    elif kind == "group":
        col = _Source(cfg["column"]).read(0, n).reshape(n)
        salt = str(cfg.get("seed", 0))
        uniq, inv = np.unique(col, return_inverse=True)
        h = np.array([int(hashlib.md5((salt + str(v)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for v in uniq])
        u = h[inv]
    elif kind == "column":
        return _Source(cfg["column"]).read(0, n).reshape(n).astype(np.int8)
    elif kind == "file":
        return np.load(cfg["path"]).astype(np.int8)
    else:
        raise ValueError(f"unknown split kind {kind}")
    return np.searchsorted(edges, u, side="right").astype(np.int8)


@ADAPTERS.register("files")
def files_adapter(cfg: dict):
    schema = Schema.from_dict(cfg["schema"]) if isinstance(cfg["schema"], dict) else Schema.load(cfg["schema"])
    srcs = {k: _Source(v) for k, v in cfg["sources"].items()}
    missing = [k for k in schema.modalities if k not in srcs]
    if missing:
        raise KeyError(f"no source for modalities {missing}")
    n = int(cfg.get("n") or len(next(iter(srcs.values()))))
    split = make_split(cfg.get("split") or {}, n)
    ids = _Source(cfg["ids"]).read(0, n).reshape(n) if cfg.get("ids") else np.arange(n)
    w = StoreWriter(cfg["out"], schema, source=str(cfg.get("source", "files adapter")))
    step = int(cfg.get("chunk_rows", 100_000))
    for a in range(0, n, step):
        b = min(n, a + step)
        arrays = {}
        for k, m in schema.modalities.items():
            x = srcs[k].read(a, b)
            arrays[k] = x.reshape((b - a, *m.feature_shape()))
        w.append(arrays, split[a:b], ids[a:b])
    return w.close()


def run_adapter(name: str, cfg: dict):
    fn = ADAPTERS.get(name)
    store = fn(cfg) if callable(fn) else fn.run(cfg)
    print(store.describe())
    return store
