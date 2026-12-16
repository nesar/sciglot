"""On-the-fly question/answer batches for the VLM (no text shards on disk).

    regimes:                         # what the model is shown, and which tasks are asked
      - {name: obs,   show: observation,        tasks: all,        weight: 0.55}
      - {name: obs_z, show: observation_spec_z, tasks: all,        exclude: [redshift], weight: 0.25}
      - {name: img,   show: [stamp],            tasks: [redshift, morphology], weight: 0.1}
      - {name: full,  show: all,                tasks: [describe], weight: 0.1}

`show` is a schema preset (name / modality list / {modality: features}). A lane is "shown" for a sample when
any of its modalities is in the regime's show set; non-shown modalities are passed as missing.

Fixed question/answer records (e.g. answers written by a teacher LM) join as extra task names that regimes can list:

    qa_files:
      reason: {path: rationales.jsonl}        # one JSON object per line: {"row": <store row>, "question": ..., "answer": ...}
    regimes:
      - {name: reason, show: constituents_only, tasks: [reason], weight: 0.3}

Only records whose row is in the split are used; a regime left with no tasks in a split is dropped there. `tasks: all`
means the task file's tasks only.
"""

from __future__ import annotations

import json
import random

import numpy as np
import torch

from ..data.dataset import apply_preset, batch_from_store
from ..data.normalize import Normalizer
from ..text.facts import FactsProvider


class QAData:
    def __init__(self, store, taskset, regimes: list[dict], lanes_cfg: list[dict], fm_modalities: dict,
                 split: str = "train", describe_questions=None, seed: int = 0, qa_files: dict | None = None):
        self.store, self.ts = store, taskset
        self.schema = store.schema
        store.preload()                                   # small modalities in RAM; large ones stay memory-mapped
        self.norm = Normalizer(self.schema, store.stats)
        self.facts = FactsProvider(store, taskset)
        self.rows = store.ids_of(split)
        self.rng = random.Random(seed)
        self.lanes = lanes_cfg
        self.fm_mods = fm_modalities                     # lane name -> list of modalities its FM consumes
        self.describe_q = describe_questions or ["Describe this {object}.", "What can you tell me about this {object}?"]
        self.qa: dict[str, dict[int, list[tuple[str, str]]]] = {}      # task -> row -> [(question, answer)]
        in_split = {int(r) for r in self.rows}
        for name, spec in (qa_files or {}).items():
            recs: dict[int, list] = {}
            with open(spec["path"] if isinstance(spec, dict) else spec) as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        if int(r["row"]) in in_split:
                            recs.setdefault(int(r["row"]), []).append((r["question"], r["answer"]))
            self.qa[name] = recs
        self._qa_rows = {k: sorted(v) for k, v in self.qa.items()}
        self.regimes = []
        for r in regimes:
            tasks = list(taskset.tasks) if r.get("tasks", "all") == "all" else list(r["tasks"])
            tasks = [t for t in tasks if t not in (r.get("exclude") or []) and not (t in self.qa and not self.qa[t])]
            if tasks:
                self.regimes.append({**r, "tasks": tasks, "show_spec": self.schema.preset(r.get("show", "all"))})
        w = np.array([float(r.get("weight", 1.0)) for r in self.regimes])
        self.weights = (w / w.sum()).tolist()

    # ------------------------------------------------------------------ sampling
    def sample_items(self, n: int) -> list[tuple[int, int, str]]:
        items = []
        while len(items) < n:
            ri = self.rng.choices(range(len(self.regimes)), self.weights)[0]
            row = int(self.rows[self.rng.randrange(len(self.rows))])
            task = self.rng.choice(self.regimes[ri]["tasks"])
            if task in self.qa:                            # fixed records exist for some rows only
                row = self._qa_rows[task][self.rng.randrange(len(self._qa_rows[task]))]
            elif task != "describe" and self.ts.answer(task, self.facts(row)) is None:
                continue                                   # fact missing for this record
            items.append((row, ri, task))
        return items

    def text(self, row: int, task: str, rng=None) -> tuple[str, str]:
        if task in self.qa:
            return (rng or self.rng).choice(self.qa[task][row])
        f = self.facts(row)
        if task == "describe":
            q = (rng or self.rng).choice(self.describe_q).format(object=self.ts.object)
            return q, self.ts.caption(f)
        return self.ts.question(task, rng or self.rng), self.ts.answer(task, f)

    # ------------------------------------------------------------------ batches
    def build(self, items, encode, device, with_answer: bool = True, questions: list[str] | None = None) -> dict:
        rows = np.array([i[0] for i in items])
        regs = [self.regimes[i[1]] if isinstance(i[1], int) else i[1] for i in items]
        batch = {"lanes": {}, "shown": {}, "items": items}
        for lane in self.lanes:
            name = lane["name"]
            if lane["kind"] == "fm":
                mods = self.fm_mods[name]
                data = batch_from_store(self.store, rows, mods, self.norm, device)
                parts = {k: [] for k in mods}
                shown = []
                for i, r in enumerate(regs):
                    sub = apply_preset({k: v[i:i + 1] for k, v in data.items()}, self.schema, r["show_spec"])
                    for k in mods:
                        if k in sub:
                            parts[k].append(sub[k])
                        else:
                            v = data[k][i:i + 1]
                            parts[k].append(torch.full_like(v, -1) if not v.is_floating_point() else torch.full_like(v, float("nan")))
                    shown.append(any(k in r["show_spec"] for k in mods))
                batch["lanes"][name] = {k: torch.cat(v) for k, v in parts.items()}
                batch["shown"][name] = shown
            else:                                          # vision / embedding lane on one modality (raw values)
                m = lane["modality"]
                batch["lanes"][name] = torch.as_tensor(self.store.take(m, rows).astype(np.float32), device=device)
                batch["shown"][name] = [m in r["show_spec"] for r in regs]
        qa = [self.text(int(row), it[2]) for row, it in zip(rows, items)]
        qs = questions or [q for q, _ in qa]
        ans = [a for _, a in qa]
        batch["questions"], batch["answers"] = qs, ans
        batch["prompt_ids"], batch["answer_ids"] = encode(qs, ans if with_answer else None)
        return batch

    def facts_of(self, row: int) -> dict:
        return self.facts(row)
