"""Supervised VLM training: stage `align` (projectors + lane markers) or `sft` (+ LoRA), data-parallel.

    sciglot train-vlm --config vlm.yaml [train.stage=sft train.init_from=<align run>/final ...]

Config:
    store: <ArrayStore>          tasks: <tasks.yaml>          out: <run dir>
    llm:   {model_id: ..., dtype: bfloat16}
    lanes: [...]                 (sciglot.vlm.model)
    lora:  {r: 16, alpha: 32}    (sft / grpo only)
    regimes: [...]               qa_files: {name: {path: ...}}   (sciglot.vlm.data)
    train: {stage: align, steps: 3000, batch: 16, lr: 1.0e-3, warmup: 100, init_from: null, save_every: 1000, seed: 0,
            grad_ckpt: false, proj_lr: null}
           (grad_ckpt: recompute LM activations in backward, for large LMs / long answers; proj_lr: own learning rate
            for projectors + markers, default lr; stage sft without init_from trains a fresh projector and LoRA together)
    eval:  {regime: obs, n_rows: 300, max_new_tokens: 64}
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import yaml

from ..config import load_yaml
from ..data.store import ArrayStore
from ..registry import import_modules
from ..text.tasks import TaskSet
from ..train import dist as D
from .data import QAData
from .evaluate import evaluate_vlm
from .model import VLM


def build(cfg: dict, split: str = "train", seed: int = 0, need_lora: bool = False):
    store = ArrayStore(cfg["store"])
    import_modules(store.schema.plugins + list(cfg.get("plugins") or []))
    ts = TaskSet(load_yaml(cfg["tasks"]), store.schema.object)
    mcfg = {k: cfg[k] for k in ("llm", "lanes", "prompt") if k in cfg}
    if need_lora and cfg.get("lora"):
        mcfg["lora"] = cfg["lora"]
    init = (cfg.get("train") or {}).get("init_from")
    if init:
        model = VLM.load(init, overrides=mcfg)
    else:
        model = VLM(mcfg)
    fm_mods = {n: l.modalities for n, l in model.lanes.items() if hasattr(l, "modalities")}
    data = QAData(store, ts, cfg["regimes"], cfg["lanes"], fm_mods, split, cfg.get("describe_questions"), seed,
                  cfg.get("qa_files"))
    return model, data, store, ts


def run(cfg: dict) -> dict:
    info = D.setup()
    tc = {"stage": "align", "steps": 3000, "batch": 16, "lr": 1e-3, "warmup": 100, "save_every": 1000, "seed": 0,
          "log_every": 50, "weight_decay": 0.0, **(cfg.get("train") or {})}
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    model, data, store, ts = build(cfg, "train", tc["seed"] + 7919 * info.rank, need_lora=tc["stage"] != "align")
    model.to(info.device)
    model.set_trainable(projectors=True, lora=tc["stage"] != "align")
    if tc.get("grad_ckpt"):
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    # optional separate learning rate for projectors + markers (proj_lr), e.g. a fresh projector trained jointly with LoRA
    is_proj = lambda n: n.startswith(("proj.", "markers."))
    groups = [{"params": [p for n, p in model.named_parameters() if p.requires_grad and not is_proj(n)]},
              {"params": [p for n, p in model.named_parameters() if p.requires_grad and is_proj(n)],
               "lr": tc.get("proj_lr", tc["lr"])}]
    groups = [g for g in groups if g["params"]]
    if info.main:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"[sciglot] VLM stage={tc['stage']} llm={cfg['llm']['model_id']} lanes={list(model.lanes)} "
              f"trainable={sum(p.numel() for p in params)/1e6:.2f}M lora_layers={model.n_lora} world={info.world}", flush=True)
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if info.world > 1 else model
    opt = torch.optim.AdamW(groups, lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tc["warmup"])
                                              * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tc["steps"])))))
    log = open(out / "metrics.jsonl", "a") if info.main else None
    t0, skipped = time.time(), 0
    for step in range(1, tc["steps"] + 1):
        model.train()
        batch = data.build(data.sample_items(tc["batch"]), model.encode_text, info.device)
        if os.environ.get("SCIGLOT_DEBUG_BATCHES") and info.main:
            lens = [len(p) + len(a) for p, a in zip(batch["prompt_ids"], batch["answer_ids"])]
            print(f"[debug] step {step} text_lens={lens} items={batch['items']} shown={ {k: sum(v) for k, v in batch['shown'].items()} }", flush=True)
        with D.autocast(info.device):
            loss = net(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn):                           # gn is computed from all-reduced grads: same on every rank
            opt.step()
        else:
            skipped += 1
            if info.main:
                print(f"[sciglot] step {step}: non-finite gradients, update skipped (total {skipped})", flush=True)
        sched.step()
        if info.main and (step % tc["log_every"] == 0 or step == 1):
            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if info.main and (step % tc["save_every"] == 0 or step == tc["steps"]):
            model.save(out / ("final" if step == tc["steps"] else f"step_{step}"), {"stage": tc["stage"], "step": step})
    res = {}
    if info.main and cfg.get("eval"):
        ev = cfg["eval"]
        vdata = QAData(store, ts, cfg["regimes"], cfg["lanes"], data.fm_mods, "val", cfg.get("describe_questions"),
                       qa_files=cfg.get("qa_files"))
        for reg in (ev["regime"] if isinstance(ev["regime"], list) else [ev["regime"]]):
            res[reg] = evaluate_vlm(model, vdata, reg, ev.get("n_rows", 300), ev.get("tasks"), ev.get("max_new_tokens", 64),
                                    save=str(out / f"eval_{reg}.jsonl"))
            print(f"eval[{reg}]", json.dumps(res[reg]), flush=True)
        (out / "eval.json").write_text(json.dumps(res, indent=1))
    D.cleanup()
    return res
