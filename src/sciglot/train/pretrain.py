"""Pre-train a FoundationModel on an ArrayStore (masked multimodal modelling).

    sciglot pretrain --config pretrain.yaml [key=value overrides ...]
    mpiexec -n 12 -ppn 12 sciglot pretrain --config ...         # data-parallel; see jobs/

Config (YAML):
    store: /path/to/store
    out:   /path/to/run
    model:   {d_model: 384, n_layers: 8, n_heads: 6}
    masking: {presets: {observation: 1.0}, preset_prob: 0.35, modality_dropout: 0.3, token_mask: [0.15, 0.6]}
    train:   {steps: 8000, batch: 128, lr: 3.0e-4, weight_decay: 0.05, warmup: 500, eval_every: 1000, seed: 0,
              data: memory | mmap, max_rows: null}
    eval:    {presets: [observation], targets: [...], limit: 8192}      (see sciglot.train.evaluate)
Writes <out>/{ckpt_best.pt, ckpt_last.pt, metrics.jsonl, eval_<split>.json, config.yaml}.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import yaml

from ..data.dataset import InMemory, batch_from_store
from ..data.normalize import Normalizer
from ..data.store import ArrayStore
from ..model.fm import FMConfig, FoundationModel, MaskingConfig
from ..registry import import_modules
from . import dist as D
from .evaluate import evaluate


def run(cfg: dict) -> dict:
    info = D.setup()
    dev = info.device
    tc = {"steps": 8000, "batch": 128, "lr": 3e-4, "weight_decay": 0.05, "warmup": 500, "eval_every": 1000,
          "seed": 0, "data": "memory", "max_rows": None, "log_every": 100, **(cfg.get("train") or {})}
    store = ArrayStore(cfg["store"])
    import_modules(store.schema.plugins + list(cfg.get("plugins") or []))
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    if info.main:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(tc["seed"] + info.rank)

    model = FoundationModel(store.schema, FMConfig(**(cfg.get("model") or {}))).to(dev)
    mcfg = MaskingConfig(**{k: (tuple(v) if k == "token_mask" else v) for k, v in (cfg.get("masking") or {}).items()})
    if tc["data"] == "memory":
        data = InMemory(store, ("train",), model.mods, device=dev, max_rows=tc["max_rows"])
        n_train = len(data)
        get = lambda idx: data.batch(idx)
    else:
        rows = store.ids_of("train"); n_train = len(rows)
        norm = Normalizer(store.schema, store.stats)
        get = lambda idx: batch_from_store(store, rows[idx.cpu().numpy()], model.mods, norm, dev)
    if info.main:
        print(f"[sciglot] FM {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {model.n_tokens} tokens, "
              f"modalities={model.mods}, world={info.world}, device={dev}, train rows={n_train:,}", flush=True)
    # find_unused_parameters: masking can leave e.g. a modality's mask vector or an input-only modality's
    # parameters out of a given step's graph
    net = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if info.world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tc["warmup"])
                                              * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tc["steps"]))))
    gen = torch.Generator(device=dev); gen.manual_seed(tc["seed"] + 1000 * info.rank)
    ev = cfg.get("eval") or {}
    best, t0 = float("inf"), time.time()
    log = open(out / "metrics.jsonl", "a") if info.main else None

    def val_loss():
        rows = store.ids_of("val")[: ev.get("limit", 8192)]
        b = batch_from_store(store, rows, model.mods, Normalizer(store.schema, store.stats), dev)
        g = torch.Generator(device=dev); g.manual_seed(123)
        with torch.no_grad(), D.autocast(dev):
            hide = model.sample_hide(len(rows), dev, mcfg, g)
            b = model.blank_features(b, hide)
            _, preds, patches, masks = model(b, hide)
            return float(model.loss(preds, patches, masks)[0])

    for step in range(1, tc["steps"] + 1):
        model.train()
        idx = torch.randint(0, n_train, (tc["batch"],), device=dev, generator=gen)
        batch = get(idx)
        hide = model.sample_hide(tc["batch"], dev, mcfg, gen)
        batch = model.blank_features(batch, hide)
        with D.autocast(dev):
            _, preds, patches, masks = net(batch, hide)
        loss, parts = model.loss(preds, patches, masks)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if info.main and (step % tc["log_every"] == 0 or step == 1):
            rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1),
                   **{f"l_{k}": float(v) for k, v in parts.items()}}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if info.main and (step % tc["eval_every"] == 0 or step == tc["steps"]):
            vl = val_loss()
            m = evaluate(model, store, "val", ev.get("presets", ["all"]), ev.get("targets", []), limit=ev.get("limit", 8192))
            rec = {"step": step, "val_loss": vl, **{f"val/{k}": v for k, v in m.items()}}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            model.save(out / "ckpt_last.pt", {"step": step})
            if vl < best:
                best = vl; model.save(out / "ckpt_best.pt", {"step": step, "val_loss": vl})
    results = {}
    if info.main:
        bm, _ = FoundationModel.load(out / "ckpt_best.pt", map_location=dev); bm.to(dev)
        for split in ("val", "test"):
            if len(store.ids_of(split)):
                results[split] = evaluate(bm, store, split, ev.get("presets", ["all"]), ev.get("targets", []),
                                          limit=ev.get("final_limit"))
                (out / f"eval_{split}.json").write_text(json.dumps(results[split], indent=1))
                print(split, json.dumps(results[split]), flush=True)
    D.cleanup()
    return results

