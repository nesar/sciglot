"""Dataset schema: what modalities a dataset has and how each is tokenised.

A schema is plain YAML, e.g.

    name: supermock
    object: galaxy                     # noun used in questions ("this galaxy", "this jet", ...)
    modalities:
      sed:     {type: sequence, length: 500, patch: 25, norm: zscore, grid: {name: wavelength_um, log: true}}
      phot:    {type: sequence, length: 118, patch: 6}
      scalars: {type: scalars, names: [redshift, log_mstar, central]}
      stamp:   {type: image, shape: [3, 64, 64], patch: 8, norm: asinh, role: input}
      parts:   {type: set, max_items: 64, features: [pt, eta, phi, e]}          # e.g. particles in a jet
      meta:    {type: categorical, names: [detector], classes: [4]}
    presets:                           # named "what the model is shown" conditions
      observation: {sed: all, phot: all}
      observation_spec_z: {sed: all, phot: all, scalars: [redshift]}

Modality fields
    type      sequence | scalars | categorical | set | image   (see sciglot.model.tokenizers; extensible)
              | embedding: precomputed tokens [n_tokens, dim] of an external encoder (shape), read by a VLM
                embedding lane only (sciglot.vlm.model.EmbeddingLane); use norm: none
    role      both (default: model input and reconstruction target) | input | target | aux
              aux modalities are stored for facts/text only and never shown to the model
    norm      zscore (default) | log_zscore | robust | none | asinh
    missing values are NaN (float) or -1 (categorical), everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROLES = ("both", "input", "target", "aux")


@dataclass
class ModalitySpec:
    name: str
    type: str
    role: str = "both"
    norm: str = "zscore"
    length: int | None = None            # sequence
    patch: int | None = None             # sequence / image patch size
    names: list[str] | None = None       # scalars / categorical feature names
    classes: list[int] | None = None     # categorical: number of classes per feature
    max_items: int | None = None         # set
    features: list[str] | None = None    # set: per-item feature names
    shape: list[int] | None = None       # image: [C, H, W]
    grid: dict | None = None             # optional axis description (for plots / docs)
    dtype: str = "float32"
    extra: dict = field(default_factory=dict)

    @property
    def model_visible(self) -> bool:
        return self.role != "aux"

    def feature_shape(self) -> tuple[int, ...]:
        """Per-record array shape as stored."""
        t = self.type
        if t == "sequence":
            return (int(self.length),)
        if t in ("scalars", "categorical"):
            return (len(self.names),)
        if t == "set":
            return (int(self.max_items), len(self.features))
        if t == "image" or self.shape:           # image, and any other type with an explicit shape (e.g. embedding)
            return tuple(int(s) for s in self.shape)
        if "shape" in self.extra:
            return tuple(self.extra["shape"])
        raise ValueError(f"{self.name}: unknown feature shape for type {t}")

    def validate(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"{self.name}: role must be one of {ROLES}")
        need = {"sequence": ["length"], "scalars": ["names"], "categorical": ["names", "classes"],
                "set": ["max_items", "features"], "image": ["shape", "patch"]}.get(self.type, [])
        for k in need:
            if getattr(self, k) in (None, []):
                raise ValueError(f"{self.name} ({self.type}) needs '{k}'")
        if self.type == "categorical" and len(self.classes) != len(self.names):
            raise ValueError(f"{self.name}: classes must match names")
        if self.type == "sequence" and self.patch is None:
            self.patch = max(1, min(int(self.length), 16))


@dataclass
class Schema:
    name: str
    modalities: dict[str, ModalitySpec]
    object: str = "object"
    presets: dict[str, dict] = field(default_factory=dict)
    facts_hook: str | None = None        # registered FACT_HOOKS name for derived facts
    plugins: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        mods = {}
        for name, m in (d.get("modalities") or {}).items():
            m = dict(m)
            known = {k: m.pop(k) for k in list(m) if k in ModalitySpec.__dataclass_fields__}
            spec = ModalitySpec(name=name, **known, extra=m)
            spec.validate()
            mods[name] = spec
        return cls(name=d.get("name", "dataset"), modalities=mods, object=d.get("object", "object"),
                   presets=d.get("presets") or {}, facts_hook=d.get("facts_hook"),
                   plugins=list(d.get("plugins") or []), meta=d.get("meta") or {})

    @classmethod
    def load(cls, path: str | Path) -> "Schema":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def to_dict(self) -> dict:
        def m2d(m: ModalitySpec):
            out = {k: getattr(m, k) for k in ModalitySpec.__dataclass_fields__ if k not in ("name", "extra")}
            out = {k: v for k, v in out.items() if v is not None}
            out.update(m.extra)
            return out
        return {"name": self.name, "object": self.object, "facts_hook": self.facts_hook, "plugins": self.plugins,
                "modalities": {k: m2d(m) for k, m in self.modalities.items()}, "presets": self.presets, "meta": self.meta}

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ------------------------------------------------------------------ helpers
    def visible(self) -> list[str]:
        """Modalities the foundation model sees (in a fixed order)."""
        return [k for k, m in self.modalities.items() if m.model_visible]

    def preset(self, name_or_spec: str | dict | list | None) -> dict[str, Any]:
        """Normalise a preset to {modality: 'all' | [feature names]}; None -> every visible modality."""
        if name_or_spec is None:
            return {k: "all" for k in self.visible()}
        if isinstance(name_or_spec, str):
            if name_or_spec == "all":
                return {k: "all" for k in self.visible()}
            if name_or_spec not in self.presets:
                raise KeyError(f"unknown preset '{name_or_spec}'; known: {list(self.presets)}")
            name_or_spec = self.presets[name_or_spec]
        if isinstance(name_or_spec, list):
            return {k: "all" for k in name_or_spec}
        return {k: ("all" if v in (True, "all", None) else list(v)) for k, v in name_or_spec.items()}
