"""Facts: the ground truth a text task talks about, per record.

Base facts are every named feature of the store's scalars / categorical modalities (raw units). A dataset may add
derived facts with a Python hook registered in ``FACT_HOOKS`` (named by the schema's ``facts_hook``; it receives the
record's raw arrays for *all* modalities, including ``aux`` ones), and with YAML ``derive:`` rules in the task file.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..registry import FACT_HOOKS


class FactsProvider:
    def __init__(self, store, taskset, cache_size: int = 200_000):
        self.store, self.taskset = store, taskset
        self.schema = store.schema
        self.hook = FACT_HOOKS.get(self.schema.facts_hook) if self.schema.facts_hook else None
        self._get = lru_cache(maxsize=cache_size)(self._compute)

    def raw(self, row: int) -> dict[str, np.ndarray]:
        return {k: self.store.take(k, [row])[0] for k in self.schema.modalities}

    def _compute(self, row: int) -> dict:
        raw = self.raw(row)
        f: dict = {}
        for k, m in self.schema.modalities.items():
            if m.type in ("scalars", "categorical") and m.names:
                for j, n in enumerate(m.names):
                    v = raw[k][j]
                    if m.type == "categorical":
                        f[n] = int(v) if v >= 0 else None
                    else:
                        v = float(v); f[n] = v if math.isfinite(v) else None
        if self.hook:
            f.update(self.hook(raw, self.schema) or {})
        return self.taskset.complete(f)

    def __call__(self, row: int) -> dict:
        return self._get(int(row))
