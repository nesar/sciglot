"""Score generated answers against facts: evaluation metrics and GRPO rewards share one code path.

Per field:
  numeric      reward exp(-err/scale) with err = |p - t| (kind abs, default) or |p - t| / (1 + t) (kind rel_1pz);
               metrics from the task's `metrics:` (default mae)
  categorical  reward 1 if equal else 0; metric acc
  variants     tasks with several answer variants (e.g. central vs satellite) also score the chosen variant
Rewards are registered in REWARDS so GRPO configs can add their own (format, consistency, interval, ...).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..registry import METRICS, REWARDS


def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


@REWARDS.register("format")
def format_reward(parsed, facts, task, taskset, **_):
    return 1.0 if parsed is not None else 0.0


@REWARDS.register("accuracy")
def accuracy_reward(parsed, facts, task, taskset, **_):
    if parsed is None:
        return 0.0
    scores = []
    tv = taskset.truth_variant(task.name, facts)
    if len(task.variants) > 1 and tv is not None:
        scores.append(1.0 if parsed.get("_variant") == tv else 0.0)
    for fld, kind in task.fields().items():
        t = facts.get(fld)
        if fld not in parsed or t is None:
            continue
        if kind == "num":
            p, t = _num(parsed[fld]), _num(t)
            if p is None or t is None:
                continue
            r = task.rewards.get(fld, {})
            err = max(0.0, abs(p - t) - task.precision(fld))          # no penalty for the template's own rounding
            err = err / (1 + abs(t)) if r.get("kind") == "rel_1pz" else err
            scores.append(math.exp(-err / float(r.get("scale", 0.1))))
        else:
            scores.append(1.0 if str(parsed[fld]) == str(task.labels.get(fld, {}).get(t, t)) or parsed[fld] == t else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def reward(parsed, facts, task, taskset, weights: dict | None = None) -> tuple[float, dict]:
    weights = weights or {"format": 0.2, "accuracy": 0.8}
    parts = {k: REWARDS.get(k)(parsed, facts, task, taskset) for k in weights}
    return sum(weights[k] * v for k, v in parts.items()) / sum(weights.values()), parts


def score_records(records: list[dict], taskset) -> dict[str, float]:
    """records: [{'task', 'facts', 'answer'}] -> {'<task>/<field>/<metric>': value, '<task>/parse_rate': ...}."""
    by = defaultdict(list)
    for r in records:
        by[r["task"]].append(r)
    out = {}
    for name, rs in by.items():
        task = taskset.tasks.get(name)
        if task is None:
            continue
        parsed = [taskset.parse(name, r["answer"]) for r in rs]
        out[f"{name}/parse_rate"] = float(np.mean([p is not None for p in parsed]))
        if len(task.variants) > 1:
            ok = [(p or {}).get("_variant") == taskset.truth_variant(name, r["facts"]) for p, r in zip(parsed, rs)]
            out[f"{name}/variant_acc"] = float(np.mean(ok))
        for fld, kind in task.fields().items():
            pairs = [(p.get(fld), r["facts"].get(fld)) for p, r in zip(parsed, rs) if p and fld in p and r["facts"].get(fld) is not None]
            if not pairs:
                continue
            if kind == "num":
                a = np.array([(_num(x), _num(y)) for x, y in pairs if _num(x) is not None and _num(y) is not None], float)
                ms = task.metrics.get(fld, "mae")
                for mname in [ms] if isinstance(ms, str) else ms:
                    out[f"{name}/{fld}/{mname}"] = METRICS.get(mname)(a[:, 0], a[:, 1]) if len(a) else float("nan")
            else:
                lab = task.labels.get(fld, {})
                out[f"{name}/{fld}/acc"] = float(np.mean([str(x) == str(lab.get(y, y)) or x == y for x, y in pairs]))
    return out
