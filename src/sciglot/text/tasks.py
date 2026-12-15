"""Question/answer tasks defined in YAML; each template yields the answer, a parser, metrics and rewards.

    object: galaxy
    derive:                                   # extra facts computed from existing ones
      state:   {from: log_ssfr, bins: [-11, -10], labels: [quenched, transitioning, star-forming]}
      lookback_infall: {expr: "age_obs - age_infall"}
    tasks:
      - name: redshift
        questions: ["What is the redshift of this {object}?", "Estimate the redshift of this {object}."]
        answer: "The redshift is z = {redshift:.3f}."
        metrics: {redshift: [nmad_1pz, outlier_1pz]}
        rewards: {redshift: {kind: rel_1pz, scale: 0.02}}
      - name: role
        answer:
          - {when: "central == 1", text: "It is a central {object}."}
          - {text: "It is a satellite {object} that fell in {lookback_infall:.1f} Gyr before observation."}
      - name: sfr
        answer: "It is {state}: log10(SFR) = {log_sfr:.2f}, log10(sSFR) = {log_ssfr:.2f}."
    caption: [redshift, mstar, sfr, role]     # tasks whose answers make the 'describe' caption

Field types: a field with a `:fmt` spec is numeric (parsed as a number); a field without one is categorical
(parsed as one of its known labels: bins labels, `labels:` maps, or values seen in facts).

A variant may give its own `regex:` (searched in the generated text; named groups are fields) to accept looser answers
than its template, e.g. for held-out questions the model was never trained on:
          - {when: "mass > 80.4", text: "Yes.", regex: "(?i)^\\W*yes\\b"}
          - {text: "No.", regex: "(?i)^\\W*no\\b"}
"""

from __future__ import annotations

import math
import random
import re
import string
from dataclasses import dataclass, field

import numpy as np

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_FMT = string.Formatter()


def _fields(template: str) -> list[tuple[str, str]]:
    return [(f, spec or "") for _, f, spec, _ in _FMT.parse(template) if f]


@dataclass
class Variant:
    text: str
    when: str | None = None
    regex: re.Pattern | None = None


@dataclass
class Task:
    name: str
    questions: list[str]
    variants: list[Variant]
    metrics: dict = field(default_factory=dict)       # field -> metric name(s)
    rewards: dict = field(default_factory=dict)       # field -> {kind: abs|rel_1pz|exact, scale}
    labels: dict = field(default_factory=dict)        # field -> {value: label} for categorical facts

    def precision(self, fld: str) -> float:
        """Half a unit of the last printed digit of a numeric field (rounding tolerance), e.g. '.2f' -> 0.005."""
        for v in self.variants:
            for f, spec in _fields(v.text):
                m = re.search(r"\.(\d+)[fge%]", spec) if f == fld else None
                if m:
                    return 0.5 * 10 ** -int(m.group(1))
        return 0.0

    def fields(self) -> dict[str, str]:
        out = {}
        for v in self.variants:
            for f, spec in _fields(v.text):
                if f != "object":
                    out[f] = "num" if spec else "cat"
        return out


class TaskSet:
    def __init__(self, cfg: dict, object_name: str = "object"):
        self.object = cfg.get("object", object_name)
        self.derive = cfg.get("derive") or {}
        self.caption_tasks = cfg.get("caption") or []
        self.tasks: dict[str, Task] = {}
        for t in cfg.get("tasks") or []:
            ans = t["answer"]
            variants = ([Variant(a["text"], a.get("when"), re.compile(a["regex"]) if a.get("regex") else None) for a in ans]
                        if isinstance(ans, list) else [Variant(ans)])
            self.tasks[t["name"]] = Task(t["name"], t.get("questions") or [f"What is the {t['name']} of this {{object}}?"],
                                         variants, t.get("metrics") or {}, t.get("rewards") or {}, t.get("labels") or {})
        self._label_sets: dict[str, set] = {}
        for k, d in self.derive.items():
            if "labels" in d:
                self._label_sets[k] = set(d["labels"])
        for t in self.tasks.values():
            for f, mp in t.labels.items():
                self._label_sets.setdefault(f, set()).update(str(v) for v in mp.values())

    # ---------------------------------------------------------------- facts
    def complete(self, facts: dict) -> dict:
        """Add derived facts (bins / expressions) in declaration order."""
        f = dict(facts)
        for k, d in self.derive.items():
            try:
                if "bins" in d:
                    x = float(f[d["from"]])
                    f[k] = d["labels"][int(np.searchsorted(d["bins"], x))] if math.isfinite(x) else None
                elif "expr" in d:
                    f[k] = float(eval(d["expr"], {"__builtins__": {}, "np": np, "math": math}, dict(f)))
            except (KeyError, TypeError, ValueError):
                f[k] = None
        return f

    # ---------------------------------------------------------------- text
    def _variant(self, task: Task, f: dict) -> Variant | None:
        env = {"__builtins__": {}, "np": np, "math": math}
        for v in task.variants:
            if v.when is None:
                return v
            try:
                if eval(v.when, env, dict(f)):
                    return v
            except Exception:
                continue
        return None

    def answer(self, name: str, facts: dict) -> str | None:
        task = self.tasks[name]
        f = {**facts, "object": self.object}
        v = self._variant(task, f)
        if v is None:
            return None
        vals = {}
        for fld, kind in task.fields().items():
            x = f.get(fld)
            if fld in task.labels and x is not None:
                x = task.labels[fld].get(x, task.labels[fld].get(str(x), x))
            if x is None or (isinstance(x, float) and not math.isfinite(x)):
                if fld in dict(_fields(v.text)):
                    return None
            vals[fld] = x
        try:
            return v.text.format(object=self.object, **{k: x for k, x in vals.items() if x is not None})
        except (KeyError, ValueError):
            return None

    def question(self, name: str, rng: random.Random | None = None) -> str:
        qs = self.tasks[name].questions
        return (rng.choice(qs) if rng else qs[0]).format(object=self.object)

    def caption(self, facts: dict) -> str:
        parts = [self.answer(t, facts) for t in self.caption_tasks]
        return " ".join(p for p in parts if p)

    # ---------------------------------------------------------------- parsing
    def _regex(self, task: Task, v: Variant) -> re.Pattern:
        if v.regex is None:
            out, used = "", set()
            for lit, fld, spec, _ in _FMT.parse(v.text.replace("{object}", self.object)):
                out += re.escape(lit).replace(r"\ ", r"\s*")
                if not fld:
                    continue
                grp = fld if fld not in used else None
                used.add(fld)
                if spec:
                    pat = NUM
                else:
                    labels = sorted(self._label_sets.get(fld, []), key=len, reverse=True)
                    pat = "|".join(re.escape(l) for l in labels) if labels else r"[^.,;:]+?"
                out += f"(?P<{grp}>{pat})" if grp else f"(?:{pat})"
            if out.endswith(r"\."):
                out = out[:-2] + r"\.?"              # generations may be cut before the final full stop
            v.regex = re.compile(out)
        return v.regex

    def parse(self, name: str, text: str) -> dict | None:
        """Parse a generated answer into field values (numbers as float, labels as str); None if unparseable."""
        task = self.tasks[name]
        for v in task.variants:
            m = self._regex(task, v).search(text)
            if m:
                out = {}
                for k, x in m.groupdict().items():
                    kind = task.fields().get(k)
                    if kind == "num":
                        try:
                            out[k] = float(x)
                        except ValueError:
                            return None
                    else:
                        out[k] = x
                inv = {f: {str(lab): val for val, lab in mp.items()} for f, mp in task.labels.items()}
                for k in list(out):
                    if k in inv and out[k] in inv[k]:
                        out[k] = inv[k][out[k]]
                out["_variant"] = task.variants.index(v)
                return out
        return None

    def truth_variant(self, name: str, facts: dict) -> int | None:
        task = self.tasks[name]
        v = self._variant(task, {**facts, "object": self.object})
        return None if v is None else task.variants.index(v)

    def truth_fields(self, name: str, facts: dict) -> dict:
        task = self.tasks[name]
        return {k: facts.get(k) for k in task.fields()}
