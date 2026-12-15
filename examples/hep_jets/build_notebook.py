"""Build examples/hep_jets/hep_jets_walkthrough.ipynb (python build_notebook.py).

Needs the runs from ./run_all.sh (store + FM, CPU) and a VLM run. The notebook uses the best available VLM stage:
runs/vlm_sft_gpu and runs/vlm_align_gpu (1 GPU node, see README), else runs/vlm_grpo / runs/vlm_align (CPU smoke).
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# sciglot walkthrough: boosted-jet tagging

Synthetic boosted jets in three classes (QCD 1-prong, W → qq 2-prong, top → bqq 3-prong), stored as up to 64
constituents each. Everything comes from the YAML files in this folder and the `sciglot` API; there is no
dataset-specific code.

1. **Data**: jet images, substructure, and what separates the classes.
2. **Foundation model**: tagging, jet mass and N-subjettiness from the raw constituents; reconstructing masked particles.
3. **Language model**: a frozen jet FM → resampler → OLMo-1B (AllenAI), asked about held-out jets.

Run `./run_all.sh` first (CPU, minutes). Generation cells are faster on a GPU but also run on a CPU."""),
code("""import json, os
from pathlib import Path
import numpy as np, torch, matplotlib.pyplot as plt
HERE = Path.cwd() if (Path.cwd() / 'vlm.yaml').exists() else Path.cwd() / 'examples' / 'hep_jets'
os.chdir(HERE)                                       # configs use paths relative to this folder
from sciglot import ArrayStore, FoundationModel
from sciglot.config import load_yaml
from sciglot.data.dataset import apply_preset, batch_from_store
from sciglot.data.normalize import Normalizer
from sciglot.train.dist import pick_device
from sciglot.train.evaluate import predict_rows, score_targets
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
DEV = pick_device()
PRE, VLMCFG = load_yaml('pretrain.yaml'), load_yaml('vlm.yaml')
store = ArrayStore(PRE['store']); norm = Normalizer(store.schema, store.stats)
CLASSES = ['QCD', 'W', 'top']; COL = ['C0', 'C1', 'C3']
test = store.ids_of('test')
parts, jet = store.take('parts', test), store.take('jet', test)
label = store.take('label', test)[:, 0]; pile = store.take('event', test)[:, 0]
JN = store.schema.modalities['jet'].names
print(store.describe()); print('device:', DEV)"""),
md("""## 1. Data

Each constituent has `[log10 pT, Δη, Δφ, log10 E]` relative to the jet axis. The average jet image (pT-weighted
density in Δη–Δφ) gets broader with the number of prongs: a tight core for QCD, a ring for W (two prongs at a
fixed opening angle, averaged over orientations), a wide disc for top. Single jets (bottom row) show the prongs."""),
code("""bins = np.linspace(-0.8, 0.8, 41)
fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))
for c in range(3):
    sel = label == c
    p = parts[sel].reshape(-1, 4); p = p[np.isfinite(p[:, 0])]
    H, _, _ = np.histogram2d(p[:, 1], p[:, 2], bins=bins, weights=10 ** p[:, 0])
    ax[0, c].imshow(np.log10(H.T / sel.sum() + 1e-3), origin='lower', extent=[-.8, .8, -.8, .8], cmap='magma')
    ax[0, c].set_title(f'{CLASSES[c]}: mean jet image (log pT density)'); ax[0, c].set_xlabel('Δη'); ax[0, c].set_ylabel('Δφ')
    j = np.where(sel)[0][3]; q = parts[j][np.isfinite(parts[j][:, 0])]
    ax[1, c].scatter(q[:, 1], q[:, 2], s=8 * 10 ** (q[:, 0] - 0.5), c=q[:, 0], cmap='viridis', alpha=.8, edgecolor='k', lw=.3)
    ax[1, c].add_patch(plt.Circle((0, 0), 0.8, fill=False, ls='--', color='0.5'))
    ax[1, c].set_xlim(-.85, .85); ax[1, c].set_ylim(-.85, .85); ax[1, c].set_aspect('equal')
    m = jet[j, JN.index('mass')]
    ax[1, c].set_title(f'one {CLASSES[c]} jet: {len(q)} particles, m = {m:.0f} GeV'); ax[1, c].set_xlabel('Δη'); ax[1, c].set_ylabel('Δφ')
plt.tight_layout(); plt.show()"""),
code("""fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for a, (n, rng) in zip(ax, [('mass', (0, 300)), ('tau21', (0, 1.1)), ('tau32', (0, 1.1)), ('n_constituents', (0, 64))]):
    for c in range(3):
        a.hist(jet[label == c, JN.index(n)], bins=50, range=rng, histtype='step', lw=1.5, color=COL[c], label=CLASSES[c], density=True)
    a.set_xlabel(n); a.set_yticks([])
ax[0].legend(); fig.suptitle('Jet-level features (computed from the constituents; never needed by the FM)'); plt.tight_layout(); plt.show()"""),
md("""## 2. Foundation model

Under the preset `constituents_only` the model sees the 64 particles and nothing else; it reconstructs the
jet scalars, the event pileup level and the truth class (`role: target`, never an input)."""),
code("""fm, ck = FoundationModel.load(Path(PRE['out']) / 'ckpt_best.pt', map_location=DEV); fm.to(DEV).eval()
print(f"{sum(p.numel() for p in fm.parameters())/1e6:.2f}M params, {fm.n_tokens} tokens, best step {ck.get('step')}")
P = predict_rows(fm, store, test, 'constituents_only')
print(json.dumps({k: round(v, 4) for k, v in score_targets(P, store, test, PRE['eval']['targets']).items()}, indent=1))
base = json.load(open('runs/baseline.json')) if Path('runs/baseline.json').exists() else {}
print('baseline (runs/baseline.json):', json.dumps(base)[:400])"""),
code("""def confusion(ax, t, p, names, title):
    k = len(names); cm = np.zeros((k, k)); np.add.at(cm, (t, p), 1); cm /= cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1); ax.set_xticks(range(k), names); ax.set_yticks(range(k), names)
    for i in range(k):
        for j in range(k): ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='w' if cm[i, j] > .5 else 'k')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
confusion(ax[0], label, P['label'][:, 0], CLASSES, f"jet class (acc {np.mean(P['label'][:, 0] == label):.3f})")
for a, n in zip(ax[1:3], ['mass', 'tau21']):
    j = JN.index(n)
    for c in range(3): a.scatter(jet[label == c, j], P['jet'][label == c, j], s=3, alpha=.4, color=COL[c], label=CLASSES[c])
    lo, hi = np.nanpercentile(jet[:, j], [0.5, 99.5]); a.plot([lo, hi], [lo, hi], 'k--', lw=.8)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_xlabel(f'true {n}'); a.set_ylabel(f'FM {n}')
    a.set_title(f'{n} from constituents (MAE {np.nanmean(np.abs(P["jet"][:, j] - jet[:, j])):.3g})')
ax[1].legend(markerscale=4)
confusion(ax[3], pile, P['event'][:, 0], ['low', 'med', 'high', 'v.high'], f"pileup level (acc {np.mean(P['event'][:, 0] == pile):.3f})")
plt.tight_layout(); plt.show()"""),
md("""### Masked particles

The `parts` set keeps `Δη, Δφ` as anchor features: a hidden particle keeps its position and the model infers its
momentum and energy from the rest of the jet. Here we hide 30 % of the particles of every test jet."""),
code("""rng = np.random.default_rng(0)
rows = test[:2000]
b = apply_preset(batch_from_store(store, rows, fm.mods, norm, DEV), store.schema, 'constituents_only')
hide = fm.preset_hide(len(rows), DEV, 'constituents_only')
hp = torch.as_tensor(rng.random((len(rows), hide['parts'].shape[1])) < 0.3, device=DEV)
hide['parts'] = hide['parts'] | hp
out = fm.predict(b, hide=hide)
rec = norm.decode('parts', out['parts'].float()).cpu().numpy(); tru = store.take('parts', rows)
m = hp.cpu().numpy() & np.isfinite(tru[..., 0])
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].hexbin(tru[..., 0][m], rec[..., 0][m], gridsize=60, bins='log', mincnt=1); ax[0].plot([-1, 3], [-1, 3], 'r--', lw=.8)
ax[0].set_xlabel('true log10 pT (hidden particles)'); ax[0].set_ylabel('FM log10 pT')
ax[0].set_title(f'hidden-particle pT: median |Δlog pT| = {np.median(np.abs(tru[..., 0][m] - rec[..., 0][m])):.2f} dex')
for a, c in zip(ax[1:], [1, 2]):
    i = np.where(store.take('label', rows)[:, 0] == c)[0][0]; ok = np.isfinite(tru[i, :, 0])
    vis, hid = ok & ~m[i], m[i]
    a.scatter(tru[i, vis, 1], tru[i, vis, 2], s=8 * 10 ** (tru[i, vis, 0] - .5), color='0.7', label='shown')
    a.scatter(tru[i, hid, 1], tru[i, hid, 2], s=8 * 10 ** (tru[i, hid, 0] - .5), facecolor='none', edgecolor='k', label='hidden: true pT')
    a.scatter(tru[i, hid, 1], tru[i, hid, 2], s=8 * 10 ** (rec[i, hid, 0] - .5), color='C3', alpha=.6, label='hidden: FM pT')
    a.set_aspect('equal'); a.set_xlim(-.85, .85); a.set_ylim(-.85, .85); a.set_title(f'{CLASSES[c]} jet, marker area ∝ pT'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
code("""b = apply_preset(batch_from_store(store, test, fm.mods, norm, DEV), store.schema, 'constituents_only')
E = fm.embed(b, 'constituents_only', pool='mean').float().cpu().numpy(); E -= E.mean(0)
Z = E @ np.linalg.svd(E, full_matrices=False)[2][:2].T
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for c in range(3): ax[0].scatter(*Z[label == c].T, s=3, alpha=.4, color=COL[c], label=CLASSES[c])
ax[0].legend(markerscale=5); ax[0].set_title('FM embeddings (PCA), by class')
sc = ax[1].scatter(*Z.T, s=3, c=jet[:, JN.index('mass')], cmap='plasma', vmax=250); plt.colorbar(sc, ax=ax[1], label='jet mass [GeV]')
ax[1].set_title('same, by jet mass'); plt.tight_layout(); plt.show()"""),
md("""## 3. Language model

The frozen FM's 72 tokens are resampled to 16 LM tokens and placed before the question. `align` trains only
the resampler and lane markers; `sft` adds LoRA on the LM. We load the best stage available and ask about
held-out jets; answers are parsed with the task templates in `tasks.yaml` and scored against the truth."""),
code("""from sciglot.vlm import train as T
from sciglot.vlm.data import QAData
from sciglot.vlm.evaluate import eval_items, evaluate_vlm, generate_answers
have = lambda s: (Path('runs') / s / 'final' / 'trainable.safetensors').exists()
STAGES = [s for s in ('vlm_sft_gpu', 'vlm_align_gpu') if have(s)] or [s for s in ('vlm_grpo', 'vlm_align') if have(s)]   # GPU runs, else the CPU smoke runs
print('available stages:', STAGES)
def load_stage(stage):
    cfg = dict(VLMCFG, train={'init_from': f'runs/{stage}/final'})
    if DEV.type != 'cpu': cfg['llm'] = dict(cfg['llm'], dtype='bfloat16')
    model, data, st, ts = T.build(cfg, 'test', need_lora='align' not in stage)
    return model.to(DEV).eval(), data, ts
model, data, ts = load_stage(STAGES[0])
TASKS = ['jet_class', 'mass', 'prongs', 'boost', 'substructure']
ri = [r['name'] for r in data.regimes].index('constituents')
def ask(row, tasks=TASKS):
    items = [(row, ri, t) for t in tasks]
    b = data.build(items, model.encode_text, model.device, with_answer=False, questions=[ts.question(t) for t in tasks])
    return list(zip([ts.question(t) for t in tasks], model.generate(b, max_new_tokens=40, do_sample=False), b['answers']))
picks = [int(test[np.where(label == c)[0][7]]) for c in range(3)]
fig, ax = plt.subplots(3, 2, figsize=(15, 12), gridspec_kw={'width_ratios': [1, 2.2]})
for r, row in enumerate(picks):
    q = store.take('parts', [row])[0]; q = q[np.isfinite(q[:, 0])]
    ax[r, 0].scatter(q[:, 1], q[:, 2], s=8 * 10 ** (q[:, 0] - .5), c=q[:, 0], cmap='viridis', edgecolor='k', lw=.3)
    ax[r, 0].set_aspect('equal'); ax[r, 0].set_xlim(-.85, .85); ax[r, 0].set_ylim(-.85, .85)
    ax[r, 0].set_title(f'test jet {row} (true: {CLASSES[int(store.take("label", [row])[0, 0])]})')
    txt = '\\n\\n'.join(f'Q: {qq}\\nA: {a}\\n   truth: {ref}' for qq, a, ref in ask(row))
    ax[r, 1].text(0, 1, txt, va='top', family='monospace', fontsize=9.5, wrap=True); ax[r, 1].axis('off')
fig.suptitle(f'{STAGES[0]}: the model sees only the constituents', y=1.0); plt.tight_layout(); plt.show()"""),
code("""# Score every available stage on the same 150 held-out jets
results = {}
for stage in STAGES[::-1]:
    m, d, _ = (model, data, ts) if stage == STAGES[0] else load_stage(stage)
    results[stage] = evaluate_vlm(m, d, 'constituents', n_rows=150, tasks=TASKS + ['pileup'], max_new_tokens=40)
    if m is not model: del m
keys = sorted(set().union(*results.values()))
print(f"{'metric':32s}" + ''.join(f'{s:>15s}' for s in results))
for k in keys:
    print(f'{k:32s}' + ''.join(f"{results[s].get(k, float('nan')):15.3f}" for s in results))
print(f"\\nFM heads for reference: class acc {np.mean(P['label'][:, 0] == label):.3f}, mass MAE {np.nanmean(np.abs(P['jet'][:, JN.index('mass')] - jet[:, JN.index('mass')])):.2f} GeV")"""),
code("""recs = generate_answers(model, data, eval_items(data, 300, 'constituents', ['jet_class', 'mass']), max_new_tokens=40)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
cl = [((ts.parse('jet_class', r['answer']) or {}).get('jet_class'), r['facts']['jet_class']) for r in recs if r['task'] == 'jet_class']
cl = np.array([(p, t) for p, t in cl if p is not None], dtype=int).reshape(-1, 2)
if len(cl): confusion(ax[0], cl[:, 1], cl[:, 0], CLASSES, f'class parsed from answers (acc {np.mean(cl[:, 0] == cl[:, 1]):.3f}, n={len(cl)})')
else: ax[0].text(.5, .5, 'no parseable class answers', ha='center'); ax[0].axis('off')
ms = np.array([((ts.parse('mass', r['answer']) or {}).get('mass', np.nan), r['facts']['mass'], r['facts']['jet_class']) for r in recs if r['task'] == 'mass'])
for c in range(3): ax[1].scatter(ms[ms[:, 2] == c, 1], ms[ms[:, 2] == c, 0], s=10, alpha=.6, color=COL[c], label=CLASSES[c])
ax[1].plot([0, 300], [0, 300], 'k--', lw=.8); ax[1].set_xlabel('true jet mass [GeV]'); ax[1].set_ylabel('mass in answer [GeV]')
ax[1].legend(); ax[1].set_title(f'mass parsed from answers (MAE {np.nanmean(np.abs(ms[:, 0] - ms[:, 1])):.1f} GeV)')
fig.suptitle(f'{STAGES[0]}: numbers read from generated text'); plt.tight_layout(); plt.show()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("hep_jets_walkthrough.ipynb")
nbf.write(nb, out); print("wrote", out)
