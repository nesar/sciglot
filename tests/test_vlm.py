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


def test_gemma4_backbone(toy_store, tiny_gemma4, tmp_path):
    """Gemma 4: BOS stays first, lane positions get the pad token's per-layer embedding, the projector starts at the
    scale of Gemma's (sqrt(d)-scaled) input embeddings, LoRA stays in the text decoder; train, reload and generate."""
    cfg = _cfg(toy_store, tiny_gemma4, tmp_path)
    cfg["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0}
    cfg["train"] = {**cfg["train"], "stage": "sft"}                    # LoRA is applied from the SFT stage on
    model, data, _, _ = T.build(cfg, need_lora=True)
    assert model.ple is not None and model.pad_id == model.tok.pad_token_id
    emb = model.llm.get_input_embeddings()
    tok_rms = float(emb(torch.arange(3, emb.num_embeddings)).float().pow(2).mean().sqrt())
    assert abs(float(model.proj["obs"].out_norm.gain) / tok_rms - 1) < 0.2
    assert model.n_lora > 0 and all("language_model" in n for n, _ in model.llm.named_modules() if n.endswith(".lora_a"))
    b = data.build([(0, 0, "amp"), (1, 1, "describe")], model.encode_text, model.device)
    x, att, lab, ids = model._assemble(b, with_answer=True)
    bos = model.tok.bos_token_id
    assert (ids[:, 0] == bos).all() and b["prompt_ids"][0][0] == bos
    n_obs = model.lane_tokens(b)["obs"].shape[1] + 2
    assert (ids[0, 1:1 + n_obs] == model.pad_id).all()                 # lane + markers right after BOS
    na = len(b["answer_ids"][0])
    n = int(att[0].sum())
    assert (lab[0, n - na:n] == ids[0, n - na:n]).all() and (lab[0, :n - na] == -100).all()
    assert torch.isfinite(model(b))
    T.run(cfg)
    m = VLM.load(tmp_path / "run" / "final")
    out = m.generate(b, max_new_tokens=4)
    assert len(out) == 2 and all(isinstance(o, str) for o in out)


def test_gemma4_unified_backbone(toy_store, tiny_gemma4_unified, tmp_path):
    """Gemma 4 12B/31B class: the text decoder is found, no per-layer inputs, BOS first; train, reload and generate."""
    cfg = _cfg(toy_store, tiny_gemma4_unified, tmp_path)
    cfg["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0}
    cfg["train"] = {**cfg["train"], "stage": "sft"}
    model, data, _, _ = T.build(cfg, need_lora=True)
    assert model.ple is None and type(model.decoder).__name__ == "Gemma4UnifiedTextModel"
    assert model.n_lora > 0 and all("language_model" in n for n, _ in model.llm.named_modules() if n.endswith(".lora_a"))
    b = data.build([(0, 0, "amp"), (1, 1, "describe")], model.encode_text, model.device)
    x, att, lab, ids = model._assemble(b, with_answer=True)
    assert (ids[:, 0] == model.tok.bos_token_id).all()
    assert torch.isfinite(model(b))
    T.run(cfg)
    m = VLM.load(tmp_path / "run" / "final")
    out = m.generate(b, max_new_tokens=4)
    assert len(out) == 2 and all(isinstance(o, str) for o in out)


def test_qa_files(toy_store, tiny_lm, tmp_path):
    """Fixed question/answer records join as a task that a regime lists; rows outside the split are ignored, and a
    regime left without tasks is dropped. Train with them (and gradient checkpointing)."""
    import json
    tr, va = [int(r) for r in toy_store.ids_of("train")[:3]], int(toy_store.ids_of("val")[0])
    path = tmp_path / "qa.jsonl"
    with open(path, "w") as fh:
        for r in tr + [va]:
            fh.write(json.dumps({"row": r, "question": f"Why {r}?", "answer": f"Because {r}. Answer: yes"}) + "\n")
    cfg = _cfg(toy_store, tiny_lm, tmp_path)
    cfg["qa_files"] = {"why": {"path": str(path)}}
    cfg["regimes"] = cfg["regimes"] + [{"name": "why", "show": "observation", "tasks": ["why"], "weight": 5.0}]
    cfg["train"] = {**cfg["train"], "grad_ckpt": True}
    model, data, store, ts = T.build(cfg)
    items = data.sample_items(40)
    qa_items = [it for it in items if it[2] == "why"]
    assert qa_items and {it[0] for it in qa_items} <= set(tr)
    row = qa_items[0][0]
    assert data.text(row, "why") == (f"Why {row}?", f"Because {row}. Answer: yes")
    b = data.build(qa_items[:2], model.encode_text, model.device)
    assert b["answers"][0].startswith("Because") and torch.isfinite(model(b))
    from sciglot.vlm.data import QAData
    val = QAData(store, ts, cfg["regimes"], cfg["lanes"], data.fm_mods, "test", qa_files=cfg["qa_files"])
    assert "why" not in [r["name"] for r in val.regimes]
    T.run(cfg)


def test_joint_sft_proj_lr(toy_store, tiny_lm, tmp_path):
    """stage sft without init_from: a fresh projector and LoRA train together, the projector on its own learning rate."""
    from pathlib import Path
    from safetensors.torch import load_file
    cfg = _cfg(toy_store, tiny_lm, tmp_path, lora=True)
    cfg["train"] = {**cfg["train"], "stage": "sft", "proj_lr": 1e-2}
    T.run(cfg)
    sd = load_file(str(Path(cfg["out"]) / "final" / "trainable.safetensors"))
    assert any(k.startswith("proj.") for k in sd)
    assert any(float(v.abs().max()) > 0 for k, v in sd.items() if ".lora_b." in k)   # LoRA B starts at zero


def test_prompt_lanes_placeholder(toy_store, tiny_lm, tmp_path):
    """`{lanes}` in the prompt: fixed text first, then the lanes, then the question (chat-format prompts)."""
    cfg = _cfg(toy_store, tiny_lm, tmp_path)
    cfg["prompt"] = "It is {lanes}Question: {question} Answer:"
    model, data, _, _ = T.build(cfg)
    head = model.tok("It is ").input_ids
    assert model.head_ids == head
    b = data.build([(0, 0, "amp"), (1, 1, "describe")], model.encode_text, model.device)
    x, att, lab, ids = model._assemble(b, with_answer=True)
    k = len(head)
    assert (ids[:, :k] == torch.tensor(head)).all()
    n_lane = sum(model.lane_tokens(b)[n].shape[1] + 2 for n in model.lanes)
    assert (ids[0, k:k + n_lane] == model.pad_id).all()
    assert ids[0, k + n_lane] == b["prompt_ids"][0][0]                 # the question follows the lanes
    assert torch.isfinite(model(b)) and len(model.generate(b, max_new_tokens=3)) == 2
