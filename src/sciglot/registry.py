"""Tiny plugin registries.

Extension points (all keyed by a short string used in YAML configs):

    MODALITY_TYPES   name -> Tokenizer class          (sciglot.model.tokenizers)
    ADAPTERS         name -> Adapter class            (sciglot.data.adapters)  raw data -> ArrayStore
    FACT_HOOKS       name -> fn(raw_row, meta) -> dict  derived facts for text tasks
    REWARDS          name -> fn(parsed, facts, task) -> float in [0, 1]   (GRPO)
    METRICS          name -> fn(pred, true) -> float
    IMAGE_TRANSFORMS name -> fn(images (B,C,H,W) raw, spec) -> (B,3,H,W) RGB in [0,1]   (VLM vision lanes)

Register with a decorator, e.g.

    from sciglot.registry import FACT_HOOKS
    @FACT_HOOKS.register("my_dataset")
    def derive(row, meta): return {"colour": row["g"] - row["r"]}

External packages can also expose plugins through the ``sciglot.plugins`` entry-point group
(each entry point is a module that registers things on import); ``load_plugins()`` imports them,
and any config can list extra modules to import under ``plugins:``.
"""

from __future__ import annotations

import importlib
from typing import Any


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str, obj: Any = None):
        if obj is not None:
            self._items[name] = obj
            return obj

        def deco(o):
            self._items[name] = o
            return o
        return deco

    def get(self, name: str):
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; registered: {sorted(self._items)}")
        return self._items[name]

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def names(self) -> list[str]:
        return sorted(self._items)


MODALITY_TYPES = Registry("modality type")
ADAPTERS = Registry("adapter")
FACT_HOOKS = Registry("fact hook")
REWARDS = Registry("reward")
METRICS = Registry("metric")
IMAGE_TRANSFORMS = Registry("image transform")   # raw image modality -> RGB in [0, 1] for pretrained vision towers


def import_modules(modules: list[str] | None) -> None:
    """Import plugin modules (dotted names or paths to .py files) so their registrations run."""
    import importlib.util
    import sys
    from pathlib import Path

    for m in modules or []:
        if m.endswith(".py") or "/" in m:
            p = Path(m).resolve()
            if not p.exists():
                # stores record plugin paths at ingest time; after the code moves, look for the same file name in
                # the current directory, its examples/*/ folders and sys.path
                cwd = Path.cwd()
                cands = [cwd / p.name, *sorted(cwd.glob(f"examples/*/{p.name}")), *(Path(s) / p.name for s in sys.path if s)]
                hit = next((c for c in cands if c.is_file()), None)
                if hit is None:
                    raise FileNotFoundError(f"plugin {m} not found; fix 'plugins' in the store's schema.yaml")
                print(f"[sciglot] plugin {m} not found; using {hit}")
                p = hit.resolve()
            spec = importlib.util.spec_from_file_location(p.stem, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[p.stem] = mod
            spec.loader.exec_module(mod)
        else:
            importlib.import_module(m)


def load_plugins() -> None:
    try:
        from importlib.metadata import entry_points
        for ep in entry_points(group="sciglot.plugins"):
            importlib.import_module(ep.value)
    except Exception:  # pragma: no cover - entry points are optional
        pass

