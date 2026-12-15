"""On-the-fly question/answer batches for the VLM (no text shards on disk).

    regimes:                         # what the model is shown, and which tasks are asked
      - {name: obs,   show: observation,        tasks: all,        weight: 0.55}
      - {name: obs_z, show: observation_spec_z, tasks: all,        exclude: [redshift], weight: 0.25}
      - {name: img,   show: [stamp],            tasks: [redshift, morphology], weight: 0.1}
      - {name: full,  show: all,                tasks: [describe], weight: 0.1}

`show` is a schema preset (name / modality list / {modality: features}). A lane is "shown" for a sample when
any of its modalities is in the regime's show set; non-shown modalities are passed as missing.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from ..data.dataset import apply_preset, batch_from_store
from ..data.normalize import Normalizer
from ..text.facts import FactsProvider


class QAData:
    def __init__(self, store, taskset, regimes: list[dict], lanes_cfg: list[dict], fm_modalities: dict,
                 split: str = "train", describe_questions=None, seed: int = 0):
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
        self.regimes = []
        for r in regimes:
            tasks = list(taskset.tasks) if r.get("tasks", "all") == "all" else list(r["tasks"])
            tasks = [t for t in tasks if t not in (r.get("exclude") or [])]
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
            if task != "describe" and self.ts.answer(task, self.facts(row)) is None:
                continue                                   # fact missing for this record
            items.append((row, ri, task))
        return items

    def text(self, row: int, task: str, rng=None) -> tuple[str, str]:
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
