"""Build examples/quickstart/quickstart.ipynb (python build_notebook.py). Runs on a laptop CPU in a few minutes."""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# sciglot quickstart: a foundation model on toy signals, CPU only

This notebook builds a tiny dataset, describes it with a schema, pre-trains a masked multimodal foundation
model on it, and inspects what the model learned. It runs in about 2–3 minutes on a laptop CPU and needs
only `torch`, `numpy`, `pyyaml` and `matplotlib`.

The data: damped oscillators with three waveform shapes (sine, square, sawtooth). Each record has

| modality | type | content |
|---|---|---|
| `signal` | `sequence` (128 samples) | the noisy waveform, with random gaps (NaN) |
| `params` | `scalars` | frequency, damping, amplitude |
| `shape` | `categorical` | sine / square / sawtooth |

The questions we will ask the model: *given only the signal, what are the parameters and the shape?* And
*fill in a stretch of signal we hide.*"""),
code("""import json, os, tempfile
from pathlib import Path
import numpy as np, torch, matplotlib.pyplot as plt
os.environ.setdefault('SCIGLOT_DEVICE', 'cpu')     # remove to use a GPU (xpu / cuda / mps) if you have one
from sciglot import ArrayStore, FoundationModel, Schema, StoreWriter, TaskSet
from sciglot.data.dataset import apply_preset, batch_from_store
from sciglot.data.normalize import Normalizer
from sciglot.train.evaluate import predict_rows, score_targets
from sciglot.train.pretrain import run as pretrain
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
WORK = Path(os.environ.get('SCIGLOT_WORK', tempfile.mkdtemp())) / 'quickstart'; WORK.mkdir(parents=True, exist_ok=True)
SHAPES = ['sine', 'square', 'sawtooth']
T = np.linspace(0, 4, 128)

def make(n, seed=0):
    rng = np.random.default_rng(seed)
    f, g, a = rng.uniform(0.5, 3.0, n), rng.uniform(0.0, 0.8, n), rng.uniform(0.5, 2.0, n)
    k = rng.integers(0, 3, n)
    ph = 2 * np.pi * f[:, None] * T[None] + rng.uniform(0, 2 * np.pi, n)[:, None]
    wave = np.select([k[:, None] == 0, k[:, None] == 1], [np.sin(ph), np.sign(np.sin(ph))],
                     2 * ((ph / (2 * np.pi)) % 1) - 1)
    x = a[:, None] * np.exp(-g[:, None] * T[None]) * wave + rng.normal(0, 0.08, (n, 128))
    gaps = rng.random((n, 16)) < 0.1                         # drop 10% of the 8-sample stretches
    x[np.repeat(gaps, 8, 1)] = np.nan
    return {'signal': x.astype(np.float32), 'params': np.stack([f, g, a], 1).astype(np.float32), 'shape': k[:, None]}

rec = make(12000)
fig, ax = plt.subplots(3, 3, figsize=(13, 6), sharex=True)
for j, s in enumerate(SHAPES):
    for i, r in enumerate(np.where(rec['shape'][:, 0] == j)[0][:3]):
        f_, g_, a_ = rec['params'][r]
        ax[i, j].plot(T, rec['signal'][r], lw=1, color=f'C{j}')
        ax[i, j].set_title(f'{s}: f={f_:.2f}, damping={g_:.2f}, A={a_:.2f}', fontsize=9)
for a in ax[-1]: a.set_xlabel('time')
fig.suptitle('Toy records (gaps are NaN, drawn as breaks)'); plt.tight_layout(); plt.show()"""),
md("""## 1. Schema and ArrayStore

The schema says what each modality is. **Presets** name the conditions you will ask about at inference
(here: "signal only"). The model practises them during pre-training. The `StoreWriter` writes chunked,
memory-mapped arrays and computes normalisation statistics on the training split."""),
code("""schema = Schema.from_dict({
    'name': 'oscillators', 'object': 'signal',
    'modalities': {
        'signal': {'type': 'sequence', 'length': 128, 'patch': 8, 'grid': {'name': 'time', 'start': 0.0, 'step': 4 / 127}},
        'params': {'type': 'scalars', 'names': ['freq', 'damping', 'amplitude']},
        'shape':  {'type': 'categorical', 'names': ['waveform'], 'classes': [3]},
    },
    'presets': {'signal_only': {'signal': 'all'}, 'signal_and_freq': {'signal': 'all', 'params': ['freq']}},
})
split = np.random.default_rng(1).choice([0, 0, 0, 0, 0, 0, 0, 0, 1, 2], len(rec['shape']))   # 80 / 10 / 10
w = StoreWriter(WORK / 'store', schema, source='quickstart toy oscillators')
w.append(rec, split=split)
store = w.close()
print(store.describe())"""),
md("""## 2. Pre-train the foundation model

A masked multimodal transformer: every modality becomes tokens (16 signal patches + 3 scalars + 1 class).
Each step hides some tokens (a preset, whole modalities, or random tokens) and learns to reconstruct them.
This is the same `run` that `sciglot pretrain --config pretrain.yaml` calls."""),
code("""cfg = {
    'store': str(WORK / 'store'), 'out': str(WORK / 'fm'),
    'model': {'d_model': 128, 'n_layers': 4, 'n_heads': 4},
    'masking': {'presets': {'signal_only': 1.0, 'signal_and_freq': 0.3}, 'preset_prob': 0.5,
                'modality_dropout': 0.3, 'token_mask': [0.15, 0.6]},
    'train': {'steps': 3000, 'batch': 128, 'lr': 1e-3, 'warmup': 100, 'eval_every': 500, 'log_every': 500},
    'eval': {'presets': ['signal_only'], 'limit': 1200, 'targets': [
        {'modality': 'shape', 'feature': 'waveform', 'metric': 'acc'},
        {'modality': 'params', 'feature': 'freq', 'metric': ['mae', 'rel']},
        {'modality': 'params', 'feature': 'damping', 'metric': 'mae'},
        {'modality': 'params', 'feature': 'amplitude', 'metric': 'mae'}]},
}
(WORK / 'fm' / 'metrics.jsonl').unlink(missing_ok=True)
res = pretrain(cfg)
print(json.dumps(res['test'], indent=1))"""),
code("""log = [json.loads(l) for l in open(WORK / 'fm' / 'metrics.jsonl')]
tr = [(r['step'], r['loss']) for r in log if 'loss' in r]
parts = {k: [(r['step'], r[k]) for r in log if k in r] for k in ('l_signal', 'l_params', 'l_shape')}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(*zip(*tr), label='total'); ax[0].set_yscale('log'); ax[0].set_xlabel('step'); ax[0].set_title('training loss')
for k, v in parts.items(): ax[0].plot(*zip(*v), lw=.8, label=k[2:])
ax[0].legend()
va = [(r['step'], r['val/signal_only/waveform/acc']) for r in log if 'val_loss' in r]
ax[1].plot(*zip(*va), 'o-'); ax[1].set_ylim(0, 1.02); ax[1].set_xlabel('step'); ax[1].set_title('val accuracy (waveform from signal only)')
plt.tight_layout(); plt.show()"""),
md("""## 3. What the model infers from the signal alone

`predict_rows(model, store, rows, preset)` returns physical-unit predictions for everything the preset hides."""),
code("""fm, _ = FoundationModel.load(WORK / 'fm' / 'ckpt_best.pt'); fm.eval()
rows = store.ids_of('test')
P = predict_rows(fm, store, rows, 'signal_only')
truth = store.take('params', rows); cls = store.take('shape', rows)[:, 0]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for a, j, lab in zip(ax, range(3), ['frequency', 'damping', 'amplitude']):
    a.scatter(truth[:, j], P['params'][:, j], s=4, alpha=.4, c=cls, cmap='viridis')
    lo, hi = truth[:, j].min(), truth[:, j].max(); a.plot([lo, hi], [lo, hi], 'r--', lw=.8)
    a.set_xlabel(f'true {lab}'); a.set_ylabel(f'FM {lab}')
    a.set_title(f'{lab}: MAE {np.mean(np.abs(truth[:, j] - P["params"][:, j])):.3f}')
cm = np.zeros((3, 3), int)
np.add.at(cm, (cls, P['shape'][:, 0]), 1)
ax[3].imshow(cm, cmap='Blues'); ax[3].set_xticks(range(3), SHAPES); ax[3].set_yticks(range(3), SHAPES)
for i in range(3):
    for j in range(3): ax[3].text(j, i, cm[i, j], ha='center', va='center', color='k' if cm[i, j] < cm.max() / 2 else 'w')
ax[3].set_xlabel('predicted'); ax[3].set_ylabel('true'); ax[3].set_title(f'waveform: acc {np.trace(cm) / cm.sum():.3f}')
plt.tight_layout(); plt.show()"""),
md("""## 4. Inpainting: hide a stretch of signal and let the model fill it in

`FoundationModel.predict(batch, hide=...)` takes explicit token masks. Here we hide 2 of the 16 signal patches
(16 samples) in addition to the parameters and class. Hidden tokens keep only their position, so the model has
to continue the waveform from its neighbours. The reconstruction follows the phase and shape but is shrunk toward
zero: an MSE head predicts the conditional mean, and the mean of a slightly uncertain phase has a smaller amplitude."""),
code("""norm = Normalizer(store.schema, store.stats)
show = rows[[0, 3, 5, 8]]
b = apply_preset(batch_from_store(store, show, fm.mods, norm), store.schema, 'signal_only')
hide = fm.preset_hide(len(show), 'cpu', 'signal_only')
hide['signal'] = hide['signal'].clone(); hide['signal'][:, 7:9] = True           # samples 56-71
out = fm.predict(b, hide=hide)
rec_sig = norm.decode('signal', out['signal'].float()).numpy()
raw = store.take('signal', show)
fig, ax = plt.subplots(1, 4, figsize=(17, 3.2), sharey=True)
for i, a in enumerate(ax):
    a.axvspan(T[56], T[71], color='0.9', label='hidden')
    a.plot(T, raw[i], 'k', lw=1, label='data (gaps = NaN)'); a.plot(T[56:72], rec_sig[i, 56:72], 'C3', lw=2, label='FM inpainting')
    a.set_title(f'{SHAPES[cls[[0, 3, 5, 8][i]]]}'); a.set_xlabel('time')
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()"""),
md("""## 5. The embedding space

`fm.embed(batch, preset, pool='mean')` gives one vector per record: features for clustering, retrieval or a
downstream head. Two linear components already split off the sawtooths and spread records by frequency; sine and
square overlap here, although the class head separates them perfectly, so that information lives in other directions."""),
code("""b = apply_preset(batch_from_store(store, rows, fm.mods, norm), store.schema, 'signal_only')
E = fm.embed(b, 'signal_only', pool='mean').float().numpy()
E = E - E.mean(0); U, S, Vt = np.linalg.svd(E, full_matrices=False); Z = E @ Vt[:2].T
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for j, s in enumerate(SHAPES): ax[0].scatter(*Z[cls == j].T, s=4, alpha=.5, label=s)
ax[0].legend(markerscale=4); ax[0].set_title('PCA of embeddings, by waveform')
sc = ax[1].scatter(*Z.T, s=4, c=truth[:, 0], cmap='plasma'); plt.colorbar(sc, ax=ax[1], label='frequency')
ax[1].set_title('same, coloured by frequency'); plt.tight_layout(); plt.show()"""),
md("""## 6. From numbers to language: tasks

A `TaskSet` turns records into question/answer text. One template gives the training answer, the parser for
generated answers, the metric and the GRPO reward, so they can never disagree. The VLM examples
(`hep_jets`, `lightcurves`, `supermock`) bridge the frozen FM into a language model with these tasks
(`sciglot train-vlm`, `sciglot grpo`). Here we only show the text side, which needs no LLM."""),
code("""from sciglot.text.facts import FactsProvider
from sciglot.text.scoring import reward
ts = TaskSet({'object': 'signal',
    'derive': {'speed': {'from': 'freq', 'bins': [1.2, 2.2], 'labels': ['slowly', 'at a medium rate', 'quickly']}},
    'tasks': [
        {'name': 'waveform', 'questions': ['What waveform is this {object}?'], 'answer': 'It is a {waveform} wave.',
         'labels': {'waveform': {0: 'sine', 1: 'square', 2: 'sawtooth'}}},
        {'name': 'freq', 'questions': ['What is the frequency?'], 'answer': 'The frequency is {freq:.2f}.',
         'rewards': {'freq': {'kind': 'rel_1pz', 'scale': 0.05}}},
        {'name': 'damping', 'questions': ['Is it damped?'], 'answer': [
            {'when': 'damping > 0.4', 'text': 'It is strongly damped (rate {damping:.2f}).'},
            {'text': 'It is weakly damped (rate {damping:.2f}).'}]},
        {'name': 'speed', 'questions': ['Is it oscillating fast?'], 'answer': 'It oscillates {speed}.'}],
    'caption': ['waveform', 'freq', 'damping']}, 'signal')
facts = FactsProvider(store, ts)(int(rows[0]))
for t in ts.tasks:
    print(f'Q: {ts.question(t):32s} A: {ts.answer(t, facts)}')
print('\\ncaption:', ts.caption(facts))
print(f"\\nscoring model answers (truth: freq = {facts['freq']:.3f}):")
for guess in (f"The frequency is {facts['freq'] * 1.02:.2f}.", f"The frequency is {facts['freq'] * 1.5:.2f}.", 'It is about two.'):
    p = ts.parse('freq', guess)
    r, parts = reward(p, facts, ts.tasks['freq'], ts) if p else (0.0, {'format': 0.0, 'accuracy': 0.0})
    print(f"  {guess!r:28s} parsed {p} -> reward {r:.2f}  ({', '.join(f'{k} {v:.2f}' for k, v in parts.items())})")"""),
md("""## Next steps
* Your own data: write a schema and an `ingest.yaml` for the `files` adapter (npy / Parquet / HDF5 / CSV), then
  `sciglot ingest`, `sciglot pretrain`. See `docs/ADDING_A_DATASET.md`.
* A language model on top: `examples/hep_jets` and `examples/lightcurves` (small, CPU or 1 GPU) and
  `examples/supermock` (spectra + images + SigLIP2, multi-GPU)."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("quickstart.ipynb")
nbf.write(nb, out); print("wrote", out)
