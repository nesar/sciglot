"""Build the sciglot store of this example: ColliderML events -> pretrained ssl_hep_np backbone -> tokens + facts.

    # one rank per GPU tile (Aurora: 12 per node); each writes shards/<split>-<rank>.npz
    mpiexec -n 12 -ppn 12 python embed.py encode --ckpt <ssl_henp run>/last.ckpt --n-train 20000 --n-val 2000 --n-test 4000
    python embed.py build                                  # shards -> ArrayStore (runs/store)

Events and splits come from ssl_hep_np itself (data.dataset.load_splits with the datasets of the checkpoint's run):
the store's train / val / test are the first n events of the backbone run's train / val / test reserves, so test
events were never seen by the backbone. Needs the ssl_hep_np package (ssl_henp_aurora on Aurora) and the data that
its scripts/download.py wrote.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent


def rank_world():
    """(rank, number of processes, rank on its node). mpiexec on Aurora sets PALS_RANKID, PALS_LOCAL_RANKID and
    PALS_LOCAL_SIZE but not the number of processes, which is then PALS_LOCAL_SIZE times the nodes of the job."""
    env = os.environ.get
    r = int(env("PALS_RANKID") or env("PMI_RANK") or env("RANK") or 0)
    lr = int(env("PALS_LOCAL_RANKID") or env("LOCAL_RANK") or 0)
    w = env("WORLD_SIZE") or env("PMI_SIZE")
    if not w and env("PALS_LOCAL_SIZE"):
        nodes = len(set(Path(env("PBS_NODEFILE")).read_text().split())) if env("PBS_NODEFILE") else 1
        w = int(env("PALS_LOCAL_SIZE")) * nodes
    w = int(w or 1)
    if r >= w:
        raise RuntimeError(f"rank {r} but {w} processes: export WORLD_SIZE before mpiexec")
    return r, w, lr


def device(local_rank):
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu", local_rank % torch.xpu.device_count())
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank % torch.cuda.device_count())
    return torch.device("cpu")


def encode_cmd(a):
    from ssl_hep_np.data.dataset import label_classes, load_splits
    from calo_tokens import encode, event_facts, load_backbone

    rank, world, local = rank_world()
    dev = device(local)
    method, cfg = load_backbone(a.ckpt, dev)
    ds_cfgs = [OmegaConf.merge(d, {"n_train": "all", "n_val": "all", "n_test": "all", "n_tune": "all"})
               for d in cfg.datasets.values()]
    splits = load_splits(ds_cfgs, normalize=False)      # raw GeV / mm; calo_tokens normalises like the run
    channels, class_of_label = label_classes(list(cfg.datasets), "channel")   # e.g. ["ggf", "ttbar"]
    out = Path(a.shards)
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", a.n_train), ("val", a.n_val), ("test", a.n_test)):
        hf = splits[split].hf
        # the reserves list each dataset's events one after another: draw a fixed random subset so all channels mix
        rows = np.random.default_rng(0).permutation(len(hf))[: min(n, len(hf))]
        mine = np.sort(rows[rank::world])
        toks, facts, labels, ids = [], [], [], []
        for b0 in range(0, len(mine), a.batch):
            evs = [hf[int(i)] for i in mine[b0:b0 + a.batch]]
            hits = [np.stack([e["total_energy"], e["x"], e["y"], e["z"]], 1).astype(np.float32) for e in evs]
            toks.append(encode(method, hits, str(evs[0]["source"])).astype(np.float16))
            facts += [[event_facts(np.asarray(e["total_energy"]), np.asarray(e["detector"]), str(e["source"]))[k]
                       for k in ("n_hits", "e_total", "ecal_frac", "barrel_frac")] for e in evs]
            labels += [int(class_of_label[int(e["label"])]) for e in evs]
            ids += [int(e["event_id"]) * 100 + int(e["label"]) for e in evs]      # unique across datasets
            if rank == 0 and (b0 // a.batch) % 20 == 0:
                print(f"[embed] {split} {b0 + len(evs)}/{len(mine)} on rank 0", flush=True)
        np.savez(out / f"{split}-{rank:03d}.npz", tokens=np.concatenate(toks) if toks else np.zeros((0, 1, 1), np.float16),
                 facts=np.asarray(facts, np.float32), label=np.asarray(labels, np.int32), ids=np.asarray(ids, np.int64))
    if rank == 0:
        (out / "channels.txt").write_text("\n".join(channels))
        print(f"[embed] wrote {out}; channels {channels}")


def build_cmd(a):
    from sciglot.data.store import SPLITS, StoreWriter
    from sciglot.schema import Schema

    shards = Path(a.shards)
    schema = Schema.load(HERE / "schema.yaml")
    channels = (shards / "channels.txt").read_text().split()
    schema.meta["channels"] = channels
    w = StoreWriter(a.out, schema, source="ColliderML-Release-1 via ssl_hep_np backbone")
    for split in ("train", "val", "test"):
        for f in sorted(shards.glob(f"{split}-*.npz")):
            z = np.load(f)
            if len(z["ids"]) == 0:
                continue
            w.append({"tokens": z["tokens"], "calo": z["facts"], "process": z["label"][:, None]},
                     np.full(len(z["ids"]), SPLITS[split]), z["ids"])
    store = w.close()
    print(store.describe())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--shards", default=str(HERE / "runs" / "shards"))
    e.add_argument("--n-train", type=int, default=20000)
    e.add_argument("--n-val", type=int, default=2000)
    e.add_argument("--n-test", type=int, default=4000)
    e.add_argument("--batch", type=int, default=2)
    b = sub.add_parser("build")
    b.add_argument("--shards", default=str(HERE / "runs" / "shards"))
    b.add_argument("--out", default=str(HERE / "runs" / "store"))
    a = p.parse_args()
    {"encode": encode_cmd, "build": build_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
