"""Teacher answers for reasoning SFT: an instruction-tuned LM gets a jet's TRUE facts in words and answers the
questions of tasks_transfer_reason.yaml step by step; the correct answers become `qa_files` records for the bridged
model, which then sees the jet tokens instead of the facts (one GPU tile per shard; run from examples/hep_jets):

    python make_rationales.py <teacher id> --split train --n-rows 1600 --shard 0/12 --out runs/rationales
    python make_rationales.py --merge runs/rationales            # -> runs/rationales/train.jsonl (correct answers only)
    python make_rationales.py <teacher id> --split test --n-rows 60 --families all --out runs/rationales/ceiling

--split test --families all scores the teacher itself on the jets eval_transfer.py uses (same rows for the same
n_rows): the ceiling for a bridged model on each question. Every answer is kept in <out>/<split>_<shard>.jsonl with
`correct`; --merge keeps the correct train answers that state the measured value the question needs and do not
refer to the prompt ("as provided"), since the bridged model is never given the facts."""
import argparse
import glob
import json
import math
import random
import re
from pathlib import Path

TRAIN_FAMILIES = ["heavier_than_w", "near_z", "pt_above_half_tev", "mass_tev", "multi_prong"]
FACTS = ("Measured properties of a boosted jet: invariant mass {mass:.1f} GeV, transverse momentum {pt:.0f} GeV, "
         "{prongs} hard {prong_word}.")
STYLE = ("Answer the question below about this jet. Write as if you had measured these properties yourself from the "
         "jet's particles: first state the measured value or values the question needs, then reason in two to four "
         "short sentences of plain text (no markdown, no lists), and end with the final line the question asks for.")
META = re.compile(r"(?i)\b(provided|stated|directly given|in the (question|prompt))\b")   # refers to the prompt
NEEDS = {"heavier_than_w": "{mass:.1f}", "near_z": "{mass:.1f}", "mass_tev": "{mass:.1f}", "pt_above_half_tev": "{pt:.0f}"}

ap = argparse.ArgumentParser()
ap.add_argument("teacher", nargs="?"); ap.add_argument("--split", default="train"); ap.add_argument("--n-rows", type=int, default=1600)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--families", default="train", help="train | all | comma list")
ap.add_argument("--out", default="runs/rationales"); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--max-new-tokens", type=int, default=256); ap.add_argument("--merge", metavar="DIR")
a = ap.parse_args()

if a.merge:
    n_in, kept, per = 0, [], {}
    for p in sorted(glob.glob(f"{a.merge}/train_*.jsonl")):
        for line in open(p):
            r = json.loads(line); n_in += 1
            need = NEEDS.get(r["task"])
            if (r["correct"] and (need is None or need.format(**r["facts"]) in r["answer"])
                    and not META.search(r["answer"])):
                kept.append({"row": r["row"], "task": r["task"], "question": r["question"], "answer": r["answer"]})
                per[r["task"]] = per.get(r["task"], 0) + 1
    with open(f"{a.merge}/train.jsonl", "w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    print(f"kept {len(kept)} of {n_in} teacher answers: {per}")
    raise SystemExit

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from sciglot.config import load_yaml  # noqa: E402
from sciglot.data.store import ArrayStore  # noqa: E402
from sciglot.registry import import_modules  # noqa: E402
from sciglot.text.facts import FactsProvider  # noqa: E402
from sciglot.text.tasks import TaskSet  # noqa: E402
from sciglot.train.dist import pick_device  # noqa: E402

store = ArrayStore("runs/store")
import_modules(store.schema.plugins)
ts = TaskSet(load_yaml("tasks_transfer_reason.yaml"), store.schema.object)
facts = FactsProvider(store, ts)
fams = TRAIN_FAMILIES if a.families == "train" else list(ts.tasks) if a.families == "all" else a.families.split(",")
rows = [int(r) for r in store.ids_of(a.split)]
random.Random(0).shuffle(rows)                       # same order as sciglot.vlm.evaluate.eval_items (seed 0)
rows = rows[:a.n_rows]
k, n = map(int, a.shard.split("/"))
rows = rows[k::n]

dev = pick_device()
tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
lm = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16).to(dev).eval()
gen_eos = lm.generation_config.eos_token_id
stop = [i for i in dict.fromkeys([tok.eos_token_id, *(gen_eos if isinstance(gen_eos, list) else [gen_eos])]) if i is not None]

jobs = []
for row in rows:
    f = facts(row)
    if f.get("mass") is None or f.get("pt") is None or f.get("jet_class") is None:
        continue
    given = FACTS.format(mass=f["mass"], pt=f["pt"], prongs=["one", "two", "three"][f["jet_class"]],
                         prong_word="prong" if f["jet_class"] == 0 else "prongs")
    for t in fams:
        if ts.answer(t, f) is not None:
            q = ts.question(t)
            jobs.append((row, t, q, f, f"{given}\n\n{STYLE}\n\nQuestion: {q}"))

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
path = out / f"{a.split}_{k}.jsonl"
with open(path, "w") as fh:
    for s in range(0, len(jobs), a.bs):
        chunk = jobs[s:s + a.bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": j[4]}], tokenize=False, add_generation_prompt=True)
                   for j in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            gen = lm.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=stop,
                              pad_token_id=tok.pad_token_id)
        for (row, t, q, f, _), o in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(o, skip_special_tokens=True).strip()
            p = ts.parse(t, text)
            if p is None:
                ok = False
            elif len(ts.tasks[t].variants) > 1:
                ok = p["_variant"] == ts.truth_variant(t, f)
            else:                                      # numeric: within 1% of the truth
                fld = next(iter(ts.tasks[t].fields()))
                ok = abs(p[fld] - f[fld]) <= 0.01 * abs(f[fld])
            keep = {kk: v for kk, v in f.items() if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))}
            fh.write(json.dumps({"row": row, "task": t, "question": q, "answer": text, "correct": bool(ok),
                                 "parsed": p is not None, "facts": keep}) + "\n")
        fh.flush()
recs = [json.loads(line) for line in open(path)]
acc = {t: sum(r["correct"] for r in recs if r["task"] == t) / max(1, sum(r["task"] == t for r in recs)) for t in fams}
print(f"{a.teacher} {a.split} shard {a.shard}: {len(recs)} answers; accuracy {json.dumps({t: round(v, 3) for t, v in acc.items()})}")
