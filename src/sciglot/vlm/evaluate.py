"""Generation-based evaluation: ask fixed questions about held-out records, parse answers, score against facts."""

from __future__ import annotations

import json
import random

import numpy as np
import torch

from ..text.scoring import score_records


def eval_items(data, n_rows: int, regime: str | int, tasks=None, seed: int = 0) -> list:
    """Deterministic (row, regime, task) items: n_rows records x every task of the regime."""
    rng = random.Random(seed)
    ri = regime if isinstance(regime, int) else [r["name"] for r in data.regimes].index(regime)
    reg = data.regimes[ri]
    rows = list(data.rows)
    rng.shuffle(rows)
    items = []
    for row in rows:
        if len({it[0] for it in items}) >= n_rows:
            break
        f = data.facts(int(row))
        for t in (tasks or reg["tasks"]):
            if t == "describe" or data.ts.answer(t, f) is not None:
                items.append((int(row), ri, t))
    return items


@torch.no_grad()
def generate_answers(model, data, items, bs: int = 32, max_new_tokens: int = 64, fixed_question: bool = True) -> list[dict]:
    model.eval()
    out = []
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        qs = [data.ts.question(t) if (fixed_question and t != "describe") else data.text(r, t)[0] for r, _, t in chunk]
        b = data.build(chunk, model.encode_text, model.device, with_answer=False, questions=qs)
        ans = model.generate(b, max_new_tokens=max_new_tokens, do_sample=False)
        for (row, ri, t), q, a, ref in zip(chunk, qs, ans, b["answers"]):
            out.append({"row": row, "regime": data.regimes[ri]["name"], "task": t, "question": q, "answer": a,
                        "reference": ref, "facts": data.facts(row)})
    return out


def evaluate_vlm(model, data, regime, n_rows: int = 300, tasks=None, max_new_tokens: int = 64, seed: int = 0,
                 save: str | None = None) -> dict:
    items = eval_items(data, n_rows, regime, tasks, seed)
    recs = generate_answers(model, data, items, max_new_tokens=max_new_tokens)
    scores = score_records(recs, data.ts)
    if save:
        with open(save, "w") as f:
            for r in recs:
                f.write(json.dumps({k: v for k, v in r.items() if k != "facts"} | {"facts": {k: v for k, v in r["facts"].items()
                                    if isinstance(v, (int, float, str, type(None))) and not (isinstance(v, float) and np.isnan(v))}}) + "\n")
    return scores
