"""Score checkpoints on held-out questions (tasks_transfer.yaml), one process per checkpoint (run from examples/hep_jets):
    python eval_transfer.py <run_dir> <llm_model_id> [n_rows]
Writes <run_dir>/eval_transfer.json (scores) and <run_dir>/eval_transfer.jsonl (every question, answer and reference)."""
import json
import sys
from pathlib import Path

import yaml

from sciglot.train.dist import pick_device
from sciglot.vlm.evaluate import evaluate_vlm
from sciglot.vlm.train import build

run, model_id = Path(sys.argv[1]), sys.argv[2]
n_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 200
cfg = yaml.safe_load(open("vlm.yaml"))
cfg["tasks"] = "tasks_transfer.yaml"
cfg["llm"] = {"model_id": model_id, "dtype": "bfloat16"}
cfg["train"] = {"init_from": str(run / "final")}
model, data, _, _ = build(cfg, "test", need_lora=(run / "final" / "vlm_config.json").read_text().find('"lora"') >= 0)
model.to(pick_device())
scores = evaluate_vlm(model, data, "constituents", n_rows, max_new_tokens=24, save=str(run / "eval_transfer.jsonl"))
(run / "eval_transfer.json").write_text(json.dumps(scores, indent=1))
print(run.name, json.dumps(scores))
