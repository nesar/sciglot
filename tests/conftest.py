"""Synthetic multi-type dataset + a tiny offline language model for CPU tests."""

from __future__ import annotations

import numpy as np
import pytest

from sciglot.data.store import StoreWriter
from sciglot.schema import Schema

SCHEMA = {
    "name": "toy",
    "object": "source",
    "modalities": {
        "curve": {"type": "sequence", "length": 40, "patch": 8},
        "props": {"type": "scalars", "names": ["amp", "period", "mass"]},
        "kind": {"type": "categorical", "names": ["kind"], "classes": [3]},
        "hits": {"type": "set", "max_items": 10, "features": ["x", "y", "w"], "anchor_features": ["x", "y"]},
        "img": {"type": "image", "shape": [1, 16, 16], "patch": 4},
    },
    "presets": {"observation": {"curve": "all", "img": "all", "hits": "all"},
                "obs_mass": {"curve": "all", "props": ["mass"]}},
}

TASKS = {
    "object": "source",
    "derive": {"size": {"from": "amp", "bins": [0.8, 1.6], "labels": ["small", "medium", "large"]}},
    "tasks": [
        {"name": "amp", "questions": ["What is the amplitude of this {object}?"],
         "answer": "The amplitude is {amp:.2f}.", "metrics": {"amp": ["mae", "rmse"]}, "rewards": {"amp": {"scale": 0.2}}},
        {"name": "kind", "answer": "It is of kind {kind}.", "labels": {"kind": {0: "alpha", 1: "beta", 2: "gamma"}}},
        {"name": "size", "answer": "It is {size} with period {period:.1f}."},
        {"name": "heavy", "answer": [{"when": "mass > 1.0", "text": "It is a heavy {object}."},
                                     {"text": "It is a light {object} of mass {mass:.2f}."}]},
    ],
    "caption": ["amp", "kind", "size"],
}


def make_records(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    amp = rng.uniform(0.2, 2.4, n)
    period = rng.uniform(3, 12, n)
    mass = amp * 0.7 + rng.normal(0, 0.05, n)
    kind = np.digitize(period, [6, 9]).astype(np.int32)
    t = np.arange(40)
    curve = amp[:, None] * np.sin(2 * np.pi * t[None] / period[:, None]) + rng.normal(0, 0.05, (n, 40))
    curve[rng.random((n, 40)) < 0.05] = np.nan
    hits = np.full((n, 10, 3), np.nan, np.float32)
    nh = rng.integers(2, 11, n)
    for i in range(n):
        hits[i, : nh[i], :2] = rng.normal(0, 1, (nh[i], 2))
        hits[i, : nh[i], 2] = amp[i] * rng.uniform(0.5, 1.5, nh[i])
    yy, xx = np.mgrid[:16, :16] - 7.5
    img = np.exp(-(xx ** 2 + yy ** 2)[None, None] / (2 * (1 + amp[:, None, None, None]) ** 2)).astype(np.float32)
    return {"curve": curve.astype(np.float32), "props": np.stack([amp, period, mass], 1).astype(np.float32),
            "kind": kind[:, None], "hits": hits, "img": img}


@pytest.fixture(scope="session")
def toy_store(tmp_path_factory):
    root = tmp_path_factory.mktemp("store")
    schema = Schema.from_dict(SCHEMA)
    w = StoreWriter(root, schema)
    rng = np.random.default_rng(1)
    for c in range(3):                                  # 3 chunks to exercise chunked reads
        rec = make_records(600, seed=c)
        w.append(rec, split=rng.choice([0, 0, 0, 1, 2], 600))
    return w.close()


@pytest.fixture(scope="session")
def tiny_lm(tmp_path_factory):
    """A 2-layer GPT-2 with a word-level tokenizer, saved locally (no downloads)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("lm")
    corpus = ["Question: What is the amplitude of this source? Answer: The amplitude is 1.23.",
              "It is of kind alpha beta gamma. It is small medium large with period 4.5.",
              "It is a heavy source. It is a light source of mass 0.42. Describe this source."]
    corpus += [f"{x:.2f} {x:.1f} {x:.3f}" for x in np.linspace(-3, 13, 400)]
    tk = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Digits(individual_digits=True),
                                                pre_tokenizers.Punctuation()])
    tk.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "<eos>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", eos_token="<eos>")
    tok.save_pretrained(root)
    cfg = GPT2Config(vocab_size=len(tok), n_positions=512, n_embd=64, n_layer=2, n_head=4,
                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    GPT2LMHeadModel(cfg).save_pretrained(root)
    return str(root)
