"""`sciglot` command line.

    sciglot inspect   <store>                                  describe an ArrayStore
    sciglot ingest    --adapter NAME --config adapter.yaml     raw data -> ArrayStore (sciglot.data.adapters)
    sciglot pretrain  --config pretrain.yaml [k=v ...]          foundation-model pre-training
    sciglot eval-fm   --ckpt ckpt.pt --store S --preset P --targets targets.yaml
    sciglot train-vlm --config vlm.yaml [train.stage=sft ...]   VLM alignment / SFT
    sciglot grpo      --config vlm.yaml [train.init_from=...]   VLM reinforcement learning with verifiable rewards
    sciglot eval-vlm  --config vlm.yaml --ckpt run/final [--regime obs --n-rows 300]
    sciglot ask       --config vlm.yaml --ckpt run/final --row 123 --question "..." [--regime obs]
Overrides use dotted keys: train.steps=100 lanes.0.projector=resampler
"""

from __future__ import annotations

import argparse
import json
import sys

import yaml

from .config import expand, load_yaml


def _set(d, dotted: str, value):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur[int(k)] if isinstance(cur, list) else cur.setdefault(k, {})
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = load_yaml(path, expand_vars=False) if path else {}
    for o in overrides:
        k, v = o.split("=", 1)
        _set(cfg, k, yaml.safe_load(v))
    return expand(cfg, path or "overrides")


def main(argv=None):
    from .registry import load_plugins
    load_plugins()
    ap = argparse.ArgumentParser(prog="sciglot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect"); s.add_argument("store")
    s = sub.add_parser("ingest"); s.add_argument("--adapter", required=True); s.add_argument("--config", required=True)
    s.add_argument("--plugins", nargs="*", default=[])
    for name in ("pretrain", "train-vlm", "grpo"):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.add_argument("overrides", nargs="*")
    s = sub.add_parser("eval-fm"); s.add_argument("--ckpt", required=True); s.add_argument("--store", required=True)
    s.add_argument("--preset", default="all"); s.add_argument("--targets", required=True); s.add_argument("--split", default="test")
    s.add_argument("--limit", type=int, default=None)
    for name in ("eval-vlm", "ask"):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.add_argument("--ckpt", required=True)
        s.add_argument("--regime", default=None); s.add_argument("overrides", nargs="*")
        if name == "eval-vlm":
            s.add_argument("--n-rows", type=int, default=300); s.add_argument("--split", default="test")
        else:
            s.add_argument("--row", type=int, required=True); s.add_argument("--question", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "inspect":
        from .data.store import ArrayStore
        print(ArrayStore(a.store).describe())
    elif a.cmd == "ingest":
        from .data.adapters import run_adapter
        from .registry import import_modules
        import_modules(a.plugins)
        run_adapter(a.adapter, load_yaml(a.config))
    elif a.cmd == "pretrain":
        from .train.pretrain import run
        run(load_config(a.config, a.overrides))
    elif a.cmd == "train-vlm":
        from .vlm.train import run
        run(load_config(a.config, a.overrides))
    elif a.cmd == "grpo":
        from .vlm.grpo import run
        run(load_config(a.config, a.overrides))
    elif a.cmd == "eval-fm":
        from .data.store import ArrayStore
        from .model.fm import FoundationModel
        from .train.dist import pick_device
        from .train.evaluate import evaluate
        dev = pick_device()
        store = ArrayStore(a.store)
        m, _ = FoundationModel.load(a.ckpt, map_location=dev); m.to(dev)
        tg = load_yaml(a.targets)
        targets = tg if isinstance(tg, list) else (tg.get("targets") or (tg.get("eval") or {}).get("targets") or [])
        print(json.dumps(evaluate(m, store, a.split, [a.preset], targets, limit=a.limit), indent=1))
    elif a.cmd in ("eval-vlm", "ask"):
        from .train.dist import pick_device
        from .vlm.data import QAData
        from .vlm.evaluate import evaluate_vlm
        from .vlm.train import build
        cfg = load_config(a.config, a.overrides)
        cfg.setdefault("train", {})["init_from"] = a.ckpt
        model, _, store, ts = build(cfg, "train", need_lora=True)
        model.to(pick_device())
        split = getattr(a, "split", "test")
        data = QAData(store, ts, cfg["regimes"], cfg["lanes"],
                      {n: l.modalities for n, l in model.lanes.items() if hasattr(l, "modalities")}, split)
        reg = a.regime or cfg["regimes"][0]["name"]
        if a.cmd == "eval-vlm":
            print(json.dumps(evaluate_vlm(model, data, reg, a.n_rows), indent=1))
        else:
            ri = [r["name"] for r in data.regimes].index(reg)
            b = data.build([(a.row, ri, data.regimes[ri]["tasks"][0])], model.encode_text, model.device,
                           with_answer=False, questions=[a.question])
            print(model.generate(b)[0])
            print("facts:", json.dumps({k: v for k, v in data.facts(a.row).items() if isinstance(v, (int, float, str))}))


if __name__ == "__main__":
    sys.exit(main())
