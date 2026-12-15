import numpy as np
import torch
import yaml

from sciglot.data.dataset import InMemory, apply_preset, batch_from_store
from sciglot.data.normalize import Normalizer
from sciglot.model.fm import FMConfig, FoundationModel, MaskingConfig
from sciglot.model.tokenizers import build_tokenizer
from sciglot.text.facts import FactsProvider
from sciglot.text.scoring import reward, score_records
from sciglot.text.tasks import TaskSet
from sciglot.train.evaluate import evaluate

from conftest import TASKS


def test_store_roundtrip(toy_store):
    s = toy_store
    assert len(s) == 1800 and len(s.info["chunks"]) == 3
    rows = np.array([1799, 5, 600, 1201, 5])
    a = s.take("props", rows)
    assert a.shape == (5, 3) and np.allclose(a[1], a[4])
    assert set(np.unique(s.split)) <= {0, 1, 2}
    norm = Normalizer(s.schema, s.stats)
    x = torch.as_tensor(s.take("curve", rows))
    assert torch.allclose(norm.decode("curve", norm.encode("curve", x)), x, equal_nan=True, atol=1e-5)


def test_tokenizers_roundtrip(toy_store):
    s = toy_store
    b = batch_from_store(s, np.arange(8))
    for k, m in s.schema.modalities.items():
        t = build_tokenizer(m, 32)
        if m.type == "categorical":
            continue
        vals, valid = t.patchify(b[k])
        back = t.unpatchify(torch.where(valid, vals, torch.full_like(vals, float("nan"))))
        assert torch.allclose(back, b[k], equal_nan=True), k


def test_fm_trains_and_evaluates(toy_store):
    torch.manual_seed(0)
    s = toy_store
    m = FoundationModel(s.schema, FMConfig(d_model=64, n_layers=2, n_heads=4))
    data = InMemory(s, ("train",), m.mods)
    mcfg = MaskingConfig(presets={"observation": 1.0})
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    losses = []
    for step in range(60):
        idx = torch.randint(0, len(data), (64,))
        b = data.batch(idx)
        hide = m.sample_hide(64, "cpu", mcfg)
        _, preds, patches, masks = m(b, hide)
        loss, parts = m.loss(preds, patches, masks)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
    res = evaluate(m, s, "val", ["observation"], [{"modality": "props", "feature": "amp", "metric": "mae"},
                                                  {"modality": "kind", "feature": "kind", "metric": "acc"}])
    assert set(res) == {"observation/amp/mae", "observation/kind/acc"}
    # preset with a feature subset: only 'mass' of props is shown
    b = apply_preset(batch_from_store(s, np.arange(4), m.mods), s.schema, "obs_mass")
    assert torch.isnan(b["props"][:, 0]).all() and torch.isfinite(b["props"][:, 2]).all()
    out = m.predict(b, "obs_mass")
    assert out["props"].shape == (4, 3) and out["kind"].shape == (4, 1) and out["hits"].shape == (4, 10, 3)


def test_tasks_answer_parse_score(toy_store):
    ts = TaskSet(TASKS)
    fp = FactsProvider(toy_store, ts)
    recs = []
    for row in range(40):
        f = fp(row)
        for t in ts.tasks:
            a = ts.answer(t, f)
            assert a is not None, (t, f)
            p = ts.parse(t, a)
            assert p is not None, (t, a)
            r, parts = reward(p, f, ts.tasks[t], ts)
            assert parts["format"] == 1.0 and parts["accuracy"] > 0.9, (t, a, p, parts)
            recs.append({"task": t, "facts": f, "answer": a})
    sc = score_records(recs, ts)
    assert sc["kind/kind/acc"] == 1.0 and sc["heavy/variant_acc"] == 1.0 and sc["amp/amp/mae"] < 0.006
    assert ts.parse("amp", "no number here") is None
    assert "amplitude" in ts.caption(fp(0))


def test_tasks_yaml_roundtrip(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(TASKS))
    ts = TaskSet(yaml.safe_load(p.read_text()))
    assert set(ts.tasks) == {"amp", "kind", "size", "heavy"}


def test_task_variant_regex():
    """A variant's own regex accepts looser answers than its template (held-out yes/no questions)."""
    ts = TaskSet({"object": "source", "tasks": [{"name": "big", "questions": ["Is it big? Answer yes or no."], "answer": [
        {"when": "math.fabs(amp - 1) > 0.5", "text": "Yes.", "regex": r"(?i)^\W*yes\b"},
        {"text": "No.", "regex": r"(?i)^\W*no\b"}]}]})
    assert ts.answer("big", {"amp": 2.0}) == "Yes." and ts.truth_variant("big", {"amp": 1.2}) == 1
    assert ts.parse("big", "yes, it is")["_variant"] == 0 and ts.parse("big", " No.")["_variant"] == 1
    assert ts.parse("big", "It is big") is None


def test_predict_passes_shown_features_through(toy_store):
    s = toy_store
    m = FoundationModel(s.schema, FMConfig(d_model=32, n_layers=1, n_heads=4))
    b = apply_preset(batch_from_store(s, np.arange(6), m.mods), s.schema, "obs_mass")
    out = m.predict(b, "obs_mass")
    assert torch.allclose(out["props"][:, 2], b["props"][:, 2])        # shown feature: returned as observed
    assert torch.isfinite(out["props"][:, 0]).all()                     # hidden feature: predicted
    cur = b["curve"]; ok = torch.isfinite(cur)
    assert torch.allclose(out["curve"][ok], cur[ok])


def test_writer_clips_dtype_overflow(tmp_path):
    from sciglot.data.store import StoreWriter
    from sciglot.schema import Schema
    schema = Schema.from_dict({"name": "clip", "modalities": {
        "img": {"type": "image", "shape": [1, 4, 4], "patch": 2, "dtype": "float16", "norm": "none"}}})
    w = StoreWriter(tmp_path / "s", schema)
    a = np.zeros((4, 1, 4, 4), np.float32)
    a[0, 0, 0, 0], a[1, 0, 1, 1], a[2, 0, 2, 2] = 1e6, -1e6, np.nan
    w.append({"img": a}, np.zeros(4, np.int8))
    s = w.close()
    out = s.take("img", np.arange(4)).astype(np.float32)
    assert not np.isinf(out).any() and np.isnan(out[2, 0, 2, 2])
    assert out[0, 0, 0, 0] == 65504 and out[1, 0, 1, 1] == -65504
    assert s.info["clipped"]["img"] == 2


def test_config_env_expansion(tmp_path, monkeypatch):
    import pytest
    from sciglot.cli import load_config
    p = tmp_path / "c.yaml"
    p.write_text("store: ${SCIGLOT_T_WORK:-runs}/store\nsrc: ${SCIGLOT_T_SRC}\nn: 3\nl: [\"${SCIGLOT_T_SRC}/a\"]\n")
    monkeypatch.delenv("SCIGLOT_T_WORK", raising=False)
    monkeypatch.setenv("SCIGLOT_T_SRC", "/data")
    c = load_config(str(p), ["out=${SCIGLOT_T_WORK:-w}/fm"])
    assert c == {"store": "runs/store", "src": "/data", "n": 3, "l": ["/data/a"], "out": "w/fm"}
    monkeypatch.delenv("SCIGLOT_T_SRC")
    with pytest.raises(KeyError, match="SCIGLOT_T_SRC"):
        load_config(str(p), [])


def test_predict_hide_override(toy_store):
    s = toy_store
    m = FoundationModel(s.schema, FMConfig(d_model=32, n_layers=1, n_heads=4)).eval()
    b = apply_preset(batch_from_store(s, np.arange(4), m.mods), s.schema, "observation")
    hide = m.preset_hide(4, "cpu", "observation")
    base = m.predict(b, hide=hide)
    seen = torch.isfinite(b["curve"])                                     # observed entries pass through, gaps are filled
    assert torch.equal(base["curve"][seen], b["curve"][seen]) and torch.isfinite(base["curve"]).all()
    hide["curve"] = hide["curve"].clone(); hide["curve"][:, 1] = True     # inpaint patch 1 (samples 8-15)
    out = m.predict(b, hide=hide)
    assert torch.isfinite(out["curve"][:, 8:16]).all()
    ok = torch.isfinite(b["curve"][:, 8:16])
    assert not torch.equal(out["curve"][:, 8:16][ok], b["curve"][:, 8:16][ok])
    assert torch.equal(out["curve"][:, 16:][seen[:, 16:]], b["curve"][:, 16:][seen[:, 16:]])


def test_plugin_path_fallback(tmp_path, monkeypatch):
    from sciglot.registry import import_modules
    (tmp_path / "examples" / "x").mkdir(parents=True)
    (tmp_path / "examples" / "x" / "moved_plugin_abc.py").write_text("LOADED = True\n")
    monkeypatch.chdir(tmp_path)
    import_modules(["/nonexistent/old/checkout/examples/x/moved_plugin_abc.py"])
    import sys
    assert sys.modules["moved_plugin_abc"].LOADED
