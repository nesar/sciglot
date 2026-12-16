"""Score checkpoints on held-out questions, one process per checkpoint (run from examples/hep_jets):
    python eval_transfer.py <run_dir> <llm_model_id> [n_rows] [--tasks tasks_transfer.yaml] [--max-new-tokens 24] [--tag ""]
Writes <run_dir>/eval_transfer[_<tag>].json (scores) and .jsonl (every question, answer and reference)."""
import argparse
import json
from pathlib import Path

import yaml

from sciglot.train.dist import pick_device
from sciglot.vlm.evaluate import evaluate_vlm
from sciglot.vlm.train import build

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("model_id"); ap.add_argument("n_rows", nargs="?", type=int, default=200)
ap.add_argument("--tasks", default="tasks_transfer.yaml"); ap.add_argument("--max-new-tokens", type=int, default=24)
ap.add_argument("--tag", default="")
a = ap.parse_args()
run = Path(a.run)
cfg = yaml.safe_load(open("vlm.yaml"))
cfg["tasks"] = a.tasks
cfg["llm"] = {"model_id": a.model_id, "dtype": "bfloat16"}
cfg["train"] = {"init_from": str(run / "final")}
model, data, _, _ = build(cfg, "test", need_lora='"lora"' in (run / "final" / "vlm_config.json").read_text())
model.to(pick_device())
stem = "eval_transfer" + (f"_{a.tag}" if a.tag else "")
scores = evaluate_vlm(model, data, "constituents", a.n_rows, max_new_tokens=a.max_new_tokens, save=str(run / f"{stem}.jsonl"))
(run / f"{stem}.json").write_text(json.dumps(scores, indent=1))
print(run.name, json.dumps(scores))
