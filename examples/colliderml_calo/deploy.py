"""Ask the calorimeter science-language model about any event: raw hits in, text out.

    from deploy import CaloAssistant
    bot = CaloAssistant(ssl_ckpt="<ssl_henp run>/last.ckpt", vlm_ckpt="runs/vlm_sft/final")
    bot.ask(hits, "Which physics process produced this collision event?")      # hits: (N, 4) [E GeV, x, y, z mm]

    python deploy.py --ssl-ckpt ... --vlm-ckpt runs/vlm_sft/final --event 0 "How many calorimeter hits does this collision event have?"

The event goes through the same path as training records: ssl_hep_np backbone -> calo_tokens.encode (64 tokens)
-> projector -> LM. Nothing is read from the store, so events that were never ingested (new simulation, new
detector conditions) work as long as the backbone accepts them.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from calo_tokens import encode, event_facts, load_backbone


def pick_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu", 0)
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


class CaloAssistant:
    def __init__(self, ssl_ckpt: str, vlm_ckpt: str, device=None):
        from sciglot.vlm.model import VLM
        self.device = device or pick_device()
        self.backbone, self.ssl_cfg = load_backbone(ssl_ckpt, self.device)
        self.vlm = VLM.load(vlm_ckpt, device=self.device).eval()
        self.lane = self.vlm.cfg["lanes"][0]["name"]

    def tokens(self, hits: np.ndarray, source: str = "colliderml") -> np.ndarray:
        return encode(self.backbone, [hits], source)[0]

    @torch.no_grad()
    def ask(self, hits, questions, max_new_tokens: int = 48, tokens: np.ndarray | None = None) -> list[str] | str:
        """hits: (N, 4) [E GeV, x, y, z mm] of one event; questions: one string or a list (all about this event)."""
        single = isinstance(questions, str)
        qs = [questions] if single else list(questions)
        tok = self.tokens(hits) if tokens is None else tokens
        t = torch.as_tensor(np.asarray(tok, np.float32), device=self.device)[None].expand(len(qs), -1, -1)
        prompt_ids, _ = self.vlm.encode_text(qs)
        batch = {"lanes": {self.lane: t}, "shown": {self.lane: [True] * len(qs)}, "prompt_ids": prompt_ids}
        out = self.vlm.generate(batch, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0] if single else out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ssl-ckpt", required=True)
    p.add_argument("--vlm-ckpt", required=True)
    p.add_argument("--event", type=int, default=0, help="row of the backbone run's test split")
    p.add_argument("question", nargs="+")
    a = p.parse_args()
    from ssl_hep_np.data.dataset import load_splits
    from omegaconf import OmegaConf
    bot = CaloAssistant(a.ssl_ckpt, a.vlm_ckpt)
    ds = [OmegaConf.merge(d, {"n_train": 1, "n_val": 1, "n_test": "all", "n_tune": 1}) for d in bot.ssl_cfg.datasets.values()]
    e = load_splits(ds, normalize=False)["test"].hf[a.event]
    hits = np.stack([e["total_energy"], e["x"], e["y"], e["z"]], 1).astype(np.float32)
    for q in a.question:
        print("Q:", q, "\nA:", bot.ask(hits, q))
    print("truth:", event_facts(np.asarray(e["total_energy"]), np.asarray(e["detector"]), str(e["source"])))


if __name__ == "__main__":
    main()
