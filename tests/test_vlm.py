import torch
import yaml

from sciglot.model.fm import FMConfig, FoundationModel
from sciglot.vlm import grpo as G
from sciglot.vlm import train as T
from sciglot.vlm.model import VLM

from conftest import TASKS


def _cfg(toy_store, tiny_lm, tmp_path, lora=False):
    fm = FoundationModel(toy_store.schema, FMConfig(d_model=32, n_layers=1, n_heads=4))
    fm.save(tmp_path / "fm.pt")
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(TASKS))
    cfg = {"store": str(toy_store.root), "tasks": str(tmp_path / "tasks.yaml"), "out": str(tmp_path / "run"),
           "llm": {"model_id": tiny_lm, "dtype": "float32"},
           "lanes": [{"name": "obs", "kind": "fm", "fm_ckpt": str(tmp_path / "fm.pt"), "projector": "mlp"},
                     {"name": "obs_r", "kind": "fm", "fm_ckpt": str(tmp_path / "fm.pt"), "projector": "resampler",
                      "n_queries": 4, "n_heads": 4}],
           "regimes": [{"name": "obs", "show": "observation", "tasks": "all", "weight": 0.7},
                       {"name": "full", "show": "all", "tasks": ["describe"], "weight": 0.3}],
           "train": {"stage": "align", "steps": 6, "batch": 4, "lr": 1e-3, "warmup": 1, "save_every": 6, "log_every": 3},
           "eval": {"regime": "obs", "n_rows": 3, "max_new_tokens": 8}}
    if lora:
        cfg["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0, "targets": r"(c_attn|c_proj|c_fc)$"}
    return cfg


def test_vlm_align_sft_grpo(toy_store, tiny_lm, tmp_path):
    cfg = _cfg(toy_store, tiny_lm, tmp_path, lora=True)
    res = T.run(cfg)                                            # stage 1: projectors only
    assert "obs" in res and any(k.endswith("parse_rate") for k in res["obs"])
    m = VLM.load(tmp_path / "run" / "final", overrides={"lora": cfg["lora"]})
    assert m.n_lora > 0
    sft = dict(cfg, out=str(tmp_path / "sft"), train={**cfg["train"], "stage": "sft", "init_from": str(tmp_path / "run" / "final")})
    T.run(sft)                                                  # stage 2: + LoRA
    g = dict(sft, out=str(tmp_path / "grpo"), train={"init_from": str(tmp_path / "sft" / "final")},
             grpo={"group": 2, "prompts": 2, "steps": 2, "max_new_tokens": 6, "save_every": 2, "log_every": 1})
    G.run(g)                                                    # stage 3: GRPO
    assert (tmp_path / "grpo" / "final" / "trainable.safetensors").exists()


def test_vlm_lane_hidden_per_sample(toy_store, tiny_lm, tmp_path):
    cfg = _cfg(toy_store, tiny_lm, tmp_path)
    model, data, _, _ = T.build(cfg)
    items = [(0, 0, "amp"), (1, 1, "describe")]
    b = data.build(items, model.encode_text, model.device)
    assert b["shown"]["obs"] == [True, True]
    loss = model(b)
    assert torch.isfinite(loss)


def test_embedding_lane(tiny_lm, tmp_path):
    """Precomputed tokens of an external encoder: a store modality [n_tokens, dim] -> embedding lane -> projector."""
    import numpy as np
    from sciglot.data.store import StoreWriter
    from sciglot.schema import Schema
    schema = Schema.from_dict({"name": "ext", "object": "event", "modalities": {
        "tokens": {"type": "embedding", "shape": [5, 7], "norm": "none", "role": "input", "dtype": "float16"},
        "props": {"type": "scalars", "names": ["amp"], "role": "aux"}}})
    rng = np.random.default_rng(0)
    tok = rng.normal(size=(40, 5, 7)).astype(np.float32)
    tok[0, 3:] = np.nan                                       # padded tokens of a small record
    w = StoreWriter(tmp_path / "store", schema)
    w.append({"tokens": tok, "props": tok[:, 0, :1].copy()}, split=np.zeros(40, np.int8))
    w.close()
    (tmp_path / "tasks.yaml").write_text(yaml.safe_dump(
        {"object": "event", "tasks": [{"name": "amp", "answer": "The amplitude is {amp:.2f}."}], "caption": ["amp"]}))
    cfg = {"store": str(tmp_path / "store"), "tasks": str(tmp_path / "tasks.yaml"), "out": str(tmp_path / "run"),
           "llm": {"model_id": tiny_lm, "dtype": "float32"},
           "lanes": [{"name": "ext", "kind": "embedding", "modality": "tokens", "dim": 7, "projector": "mlp"}],
           "regimes": [{"name": "ext", "show": ["tokens"], "tasks": "all"}]}
    model, data, _, _ = T.build(cfg)
    b = data.build([(0, 0, "amp"), (1, 0, "amp")], model.encode_text, model.device)
    assert b["lanes"]["ext"].shape == (2, 5, 7) and b["shown"]["ext"] == [True, True]
    assert model.lane_tokens(b)["ext"].shape[:2] == (2, 5)
    assert torch.isfinite(model(b))
    # deployment path: tokens of a record that is not in the store
    p, _ = model.encode_text(["What is the amplitude?"])
    out = model.generate({"lanes": {"ext": torch.as_tensor(tok[2:3])}, "shown": {"ext": [True]}, "prompt_ids": p},
                         max_new_tokens=4)
    assert isinstance(out[0], str)
