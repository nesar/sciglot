"""Text-only ceiling for the held-out questions: give a language model the TRUE jet facts in words and ask the questions of
tasks_transfer.yaml. A science-language model built on that LM can hardly beat this (its jet facts come from the FM), so
it tells whether a bigger LM is worth bridging before training one. Same parser and truth as eval_transfer.py.

    python probe_lm_text.py <model_id> [--n 300] [--out runs/probe_text] [--reason]   (from examples/hep_jets; one GPU tile)

--reason lets the model think step by step before a final "Answer: yes/no" (or "Answer: <number>"), which is scored;
without it the model must answer at once.

Instruction-tuned models (id ending in -it / -Instruct, or --chat) get their chat template; base models get
"Question: ...\\nAnswer:". Writes <out>/<model>.json (scores) and .jsonl (answers)."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sciglot.config import load_yaml
from sciglot.text.scoring import score_records
from sciglot.text.tasks import TaskSet
from sciglot.train.dist import pick_device

ONLY = " Answer with only yes or no."
QUESTIONS = {   # facts in words + the held-out question (prongs follow from the truth class: QCD 1, W 2, top 3)
    "heavier_than_w": "A jet has an invariant mass of {mass:.1f} GeV. Is it heavier than a W boson?" + ONLY,
    "near_z": "A jet has an invariant mass of {mass:.1f} GeV. Is its mass within 10 GeV of the Z boson mass?" + ONLY,
    "top_yesno": "A boosted jet has {prongs} hard prongs and an invariant mass of {mass:.1f} GeV. "
                 "Could it come from a top quark decay?" + ONLY,
    "pt_above_half_tev": "A jet has a transverse momentum of {pt:.0f} GeV. Is its transverse momentum above 0.5 TeV?" + ONLY,
    "mass_tev": "A jet has an invariant mass of {mass:.1f} GeV. What is its mass in TeV? Answer with only the number.",
}

ap = argparse.ArgumentParser()
ap.add_argument("model_id"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--out", default="runs/probe_text")
ap.add_argument("--chat", action="store_true"); ap.add_argument("--max-new-tokens", type=int, default=None)
ap.add_argument("--reason", action="store_true"); ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()
max_new = a.max_new_tokens or (384 if a.reason else 12)
if a.reason:   # same questions, but think first and end with a parseable final line
    QUESTIONS = {t: q.replace(ONLY, " Think step by step, then end with 'Answer: yes' or 'Answer: no'.")
                 .replace("Answer with only the number.", "Think step by step, then end with 'Answer: <number>'.")
                 for t, q in QUESTIONS.items()}
FINAL = re.compile(r"(?i)answer\W*\s*(yes|no|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def final_answer(text: str) -> str:
    """--reason: the last 'Answer: ...' of the reasoning (empty if none), else the raw text."""
    if not a.reason:
        return text
    m = FINAL.findall(text)
    return m[-1] if m else ""

chat = a.chat or a.model_id.lower().endswith(("-it", "-instruct"))

ts = TaskSet(load_yaml("tasks_transfer.yaml"), "jet")
jets = pd.read_parquet("data/jets.parquet").sample(a.n, random_state=0)
dev = pick_device()
tok = AutoTokenizer.from_pretrained(a.model_id, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=torch.bfloat16).to(dev).eval()
gen_eos = lm.generation_config.eos_token_id                 # instruction-tuned models also stop on their end-of-turn token
gen_eos = gen_eos if isinstance(gen_eos, list) else [gen_eos]
stop = [i for i in dict.fromkeys([tok.eos_token_id, *gen_eos]) if i is not None]


def prompt(q: str) -> str:
    if chat:
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    return f"Question: {q}\nAnswer:"


recs = []
for task, tpl in QUESTIONS.items():
    rows = [r for _, r in jets.iterrows()]
    facts = [ts.complete({"mass": float(r.mass), "pt": float(r.pt), "jet_class": int(r.jet_class)}) for r in rows]
    qs = [tpl.format(mass=f["mass"], pt=f["pt"], prongs=["one", "two", "three"][f["jet_class"]]) for f in facts]
    for s in range(0, len(qs), a.bs):
        enc = tok([prompt(q) for q in qs[s:s + a.bs]], return_tensors="pt", padding=True,
                  add_special_tokens=not chat).to(dev)
        with torch.no_grad():
            out = lm.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stop,
                              pad_token_id=tok.pad_token_id)
        for q, f, o in zip(qs[s:s + a.bs], facts[s:s + a.bs], out[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(o, skip_special_tokens=True).strip()
            recs.append({"task": task, "question": q, "answer": final_answer(text), "text": text,
                         "reference": ts.answer(task, f), "facts": {k: v for k, v in f.items() if isinstance(v, (int, float))
                                                                     and not (isinstance(v, float) and math.isnan(v))}})
scores = score_records(recs, ts)
majority = {t: max(np.mean([ts.truth_variant(t, r["facts"]) == 0 for r in recs if r["task"] == t]), 0) for t in QUESTIONS
            if len(ts.tasks[t].variants) > 1}
majority = {t: max(v, 1 - v) for t, v in majority.items()}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
name = a.model_id.replace("/", "__") + ("__reason" if a.reason else "")
(out / f"{name}.json").write_text(json.dumps({"model": a.model_id, "chat": chat, "reason": a.reason, "n": a.n, "scores": scores,
                                              "majority_acc": majority}, indent=1))
with open(out / f"{name}.jsonl", "w") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")
print(a.model_id, json.dumps(scores))
