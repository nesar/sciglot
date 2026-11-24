"""GRPO (group-relative policy optimisation) with verifiable, task-defined rewards.

    sciglot grpo --config vlm.yaml train.init_from=<sft run>/final

For each prompt, sample G completions; reward each with sciglot.text.scoring.reward (format + accuracy by default,
any REWARDS-registered function can be weighted in); advantage = (r - mean_group) / (std_group + eps);
loss = - mean_tokens(A * log pi(token)) + beta * KL(pi || pi_ref)   (k3 estimator, per token).
The reference policy is the starting checkpoint's trainable weights (LoRA + projectors), swapped in for the
reference forward pass, so no second copy of the language model is needed. One on-policy update per batch.

Config (in addition to sciglot.vlm.train):
    grpo: {group: 8, prompts: 8, temperature: 0.8, top_p: 0.95, max_new_tokens: 64, beta: 0.04,
           rewards: {format: 0.2, accuracy: 0.8}, steps: 1000, lr: 5.0e-6, save_every: 200}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..model.lora import swapped_state
from ..text.scoring import reward
from ..train import dist as D
from .evaluate import evaluate_vlm
from .train import build


def run(cfg: dict) -> dict:
    info = D.setup()
    g = {"group": 8, "prompts": 8, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 64, "beta": 0.04,
         "rewards": {"format": 0.2, "accuracy": 0.8}, "steps": 1000, "lr": 5e-6, "save_every": 200, "log_every": 10,
         "seed": 0, **(cfg.get("grpo") or {})}
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    model, data, store, ts = build(cfg, "train", g["seed"] + 7919 * info.rank, need_lora=True)
    model.to(info.device)
    model.set_trainable(projectors=bool(g.get("train_projectors", False)), lora=True)
    params = [p for p in model.parameters() if p.requires_grad]
    ref = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    if info.main:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"[sciglot] GRPO group={g['group']} prompts/rank={g['prompts']} trainable={sum(p.numel() for p in params)/1e6:.2f}M "
              f"world={info.world}", flush=True)
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if info.world > 1 else model
    opt = torch.optim.AdamW(params, lr=g["lr"], weight_decay=0.0)
    log = open(out / "metrics.jsonl", "a") if info.main else None
    t0 = time.time()
    for step in range(1, g["steps"] + 1):
        items = data.sample_items(g["prompts"])
        rep = [it for it in items for _ in range(g["group"])]
        # ---- rollouts
        model.eval()
        prompts = data.build(rep, model.encode_text, info.device, with_answer=False)
        with D.autocast(info.device):
            comps = model.generate(prompts, max_new_tokens=g["max_new_tokens"], do_sample=True,
                                   temperature=g["temperature"], top_p=g["top_p"])
        rewards, parts = [], []
        for (row, _, task), c in zip(rep, comps):
            f = data.facts(row)
            if task == "describe":
                r, p = (1.0 if c else 0.0), {"format": 1.0}
            else:
                r, p = reward(ts.parse(task, c), f, ts.tasks[task], ts, g["rewards"])
            rewards.append(r); parts.append(p)
        R = torch.tensor(rewards, device=info.device).view(len(items), g["group"])
        A = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)).view(-1)
        # ---- policy update on the sampled completions (eval mode: no dropout, so pi == pi_ref at the start)
        tb = dict(prompts)      # same inputs; completions become the scored answers (EOS appended, as in SFT)
        tb["prompt_ids"], tb["answer_ids"] = model.encode_text(prompts["questions"], comps)
        with torch.no_grad(), swapped_state(model, ref), D.autocast(info.device):
            ref_lp, _ = model(tb, mode="logprobs")
        with D.autocast(info.device):
            lp, mask = net(tb, mode="logprobs")
        n = mask.sum(1).clamp_min(1)
        pg = -(A * (lp.sum(1) / n)).mean()
        d = (ref_lp - lp) * mask
        kl = ((torch.exp(d) - d - 1) * mask).sum(1) / n
        loss = pg + g["beta"] * kl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if info.main and (step % g["log_every"] == 0 or step == 1):
            rec = {"step": step, "reward": float(np.mean(rewards)), "reward_std_group": float(R.std(1).mean()),
                   "format": float(np.mean([p.get("format", 0) for p in parts])),
                   "accuracy": float(np.mean([p.get("accuracy", 0) for p in parts])),
                   "kl": float(kl.mean()), "loss": loss.item(), "elapsed_s": round(time.time() - t0, 1),
                   "example": comps[0][:120]}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if info.main and (step % g["save_every"] == 0 or step == g["steps"]):
            model.save(out / ("final" if step == g["steps"] else f"step_{step}"), {"stage": "grpo", "step": step})
    res = {}
    if info.main and cfg.get("eval"):
        from .data import QAData
        ev = cfg["eval"]
        vdata = QAData(store, ts, cfg["regimes"], cfg["lanes"], data.fm_mods, "val", cfg.get("describe_questions"))
        for reg in (ev["regime"] if isinstance(ev["regime"], list) else [ev["regime"]]):
            res[reg] = evaluate_vlm(model, vdata, reg, ev.get("n_rows", 300), ev.get("tasks"), ev.get("max_new_tokens", 64),
                                    save=str(out / f"eval_{reg}.jsonl"))
            print(f"eval[{reg}]", json.dumps(res[reg]), flush=True)
        (out / "eval.json").write_text(json.dumps(res, indent=1))
    D.cleanup()
    return res
