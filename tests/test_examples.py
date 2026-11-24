"""Smoke tests for examples/: tiny versions of each dataset through the *example's own* YAML configs
(ingest via the generic `files` adapter -> a few pretrain steps -> task answer/parse/reward round trip)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sciglot.data.adapters import run_adapter
from sciglot.data.dataset import batch_from_store
from sciglot.model.fm import FoundationModel
from sciglot.text.facts import FactsProvider
from sciglot.text.scoring import reward, score_records
from sciglot.text.tasks import TaskSet
from sciglot.train import pretrain

EX = Path(__file__).resolve().parents[1] / "examples"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rebase(cfg, ex: Path, data: Path, out: Path):
    """Point an example ingest config at a temporary data dir / store (configs use CWD-relative paths)."""
    def fix(d):
        if isinstance(d, dict):
            return {k: (str(data / Path(v).name) if k == "path" else fix(v)) for k, v in d.items()}
        return d
    cfg = fix(cfg)
    cfg["schema"] = str(ex / cfg["schema"])
    cfg["out"] = str(out)
    return cfg


def _ingest(name, gen_file, n, tmp_path):
    ex = EX / name
    _load(ex / gen_file).write(tmp_path / "data", n, seed=3)
    cfg = _rebase(yaml.safe_load((ex / "ingest.yaml").read_text()), ex, tmp_path / "data", tmp_path / "store")
    cfg["chunk_rows"] = n // 3 + 1                                   # several chunks
    return run_adapter("files", cfg), ex


def _pretrain(store, ex, tmp_path):
    cfg = yaml.safe_load((ex / "pretrain.yaml").read_text())
    cfg.update(store=str(store.root), out=str(tmp_path / "fm"))
    cfg["model"] = {"d_model": 32, "n_layers": 1, "n_heads": 4}
    cfg["train"].update(steps=4, batch=16, warmup=1, eval_every=4, log_every=2)
    cfg["eval"].update(limit=64, final_limit=64)
    res = pretrain.run(cfg)
    assert (tmp_path / "fm" / "ckpt_best.pt").exists()
    return res


def _roundtrip(store, ex, rows=60):
    ts = TaskSet(yaml.safe_load((ex / "tasks.yaml").read_text()), store.schema.object)
    fp = FactsProvider(store, ts)
    recs, answered = [], {t: 0 for t in ts.tasks}
    for row in range(rows):
        f = fp(row)
        for t in ts.tasks:
            a = ts.answer(t, f)
            if a is None:
                continue
            answered[t] += 1
            p = ts.parse(t, a)
            assert p is not None, (t, a)
            r, parts = reward(p, f, ts.tasks[t], ts)
            assert parts["format"] == 1.0 and parts["accuracy"] > 0.95, (t, a, p, parts)
            recs.append({"task": t, "facts": f, "answer": a})
    assert all(answered.values()), answered
    sc = score_records(recs, ts)
    assert all(v == 1.0 for k, v in sc.items() if k.endswith(("parse_rate", "variant_acc", "/acc"))), sc
    assert ts.caption(fp(0))
    return ts, sc


def test_hep_jets_example(tmp_path):
    store, ex = _ingest("hep_jets", "make_jets.py", 300, tmp_path)
    assert len(store) == 300 and store.schema.object == "jet"
    # group split: both jets of an event share a split
    ev = np.arange(300) // 2
    assert all(len(set(store.split[ev == e])) == 1 for e in range(150))
    res = _pretrain(store, ex, tmp_path)
    assert "constituents_only/jet_class/acc" in res["test"] and "constituents_only/mass/mae" in res["test"]
    # role: target -> the truth label never influences the model, whether or not it is passed in
    m, _ = FoundationModel.load(tmp_path / "fm" / "ckpt_best.pt")
    m.eval()
    b = batch_from_store(store, np.arange(8), m.mods)
    b2 = dict(b, label=torch.full_like(b["label"], -1))
    with torch.no_grad():
        assert torch.allclose(m(b)[0], m(b2)[0])
    ts, sc = _roundtrip(store, ex)
    assert ts.parse("jet_class", "This is a top quark jet.")["jet_class"] == 2
    assert "boost/variant_acc" in sc and "mass/mass/rel" in sc


def test_lightcurves_example(tmp_path):
    store, ex = _ingest("lightcurves", "make_lightcurves.py", 300, tmp_path)
    assert len(store) == 300 and "extra" not in store.schema.visible()          # aux: facts only
    assert np.isnan(store.take("lc", np.arange(300))).any()                    # gaps survive ingest
    res = _pretrain(store, ex, tmp_path)
    assert "lightcurve_only/var_class/acc" in res["test"]
    ts, sc = _roundtrip(store, ex)
    assert {"low", "moderate", "high"} >= {ts.parse("amp_level", ts.answer("amp_level", ts.complete({"amplitude": a})))["amp_level"]
                                           for a in (0.05, 0.3, 2.0)}
    assert "snr/snr/mae" in sc and "variability/variant_acc" in sc
