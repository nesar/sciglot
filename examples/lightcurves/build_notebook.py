"""Build examples/lightcurves/lightcurves_walkthrough.ipynb (python build_notebook.py).

Needs the runs from ./run_all.sh (store + FM, CPU) and a VLM run. The notebook uses the best available VLM stage:
runs/vlm_sft_gpu and runs/vlm_align_gpu (1 GPU node, see README), else runs/vlm_grpo / runs/vlm_align (CPU smoke).
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# sciglot walkthrough: variable-star light curves

Synthetic two-band light curves (200 samples over 100 days, with seasonal gaps and dropouts) in four classes:
constant, pulsator, eclipsing binary, flare. The r-band curve is stored as Δmag around the mean, the g−r colour
as a second sequence. Everything comes from the YAML files in this folder and the `sciglot` API.

1. **Data**: what the classes look like, folded at the true period.
2. **Foundation model**: class, period and amplitude from the r-band curve alone; gap inpainting.
3. **Language model**: a frozen light-curve FM → MLP projector → OLMo-1B (AllenAI), asked about held-out sources.

Run `./run_all.sh` first (CPU, minutes). Generation cells are faster on a GPU but also run on a CPU."""),
code("""import json, os
from pathlib import Path
import numpy as np, torch, matplotlib.pyplot as plt
HERE = Path.cwd() if (Path.cwd() / 'vlm.yaml').exists() else Path.cwd() / 'examples' / 'lightcurves'
os.chdir(HERE)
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
CLASSES = ['constant', 'pulsator', 'eclipsing binary', 'flare']; COL = ['0.4', 'C0', 'C2', 'C3']
t = np.arange(200) * 0.5
test = store.ids_of('test')
lc, col = store.take('lc', test), store.take('color', test)
props, cls = store.take('props', test), store.take('cls', test)[:, 0]
PN = store.schema.modalities['props'].names
print(store.describe()); print('device:', DEV)"""),
md("## 1. Data"),
code("""fig, ax = plt.subplots(4, 3, figsize=(16, 10), sharex='col')
for c in range(4):
    i = np.where(cls == c)[0][2]; per = props[i, PN.index('period')]
    ax[c, 0].plot(t, lc[i], '.', ms=3, color=COL[c]); ax[c, 0].invert_yaxis(); ax[c, 0].set_ylabel('Δmag (r)')
    ax[c, 0].set_title(f'{CLASSES[c]}: amplitude {props[i, PN.index("amplitude")]:.2f} mag, mean r = {props[i, PN.index("mean_mag")]:.1f}', fontsize=10)
    ax[c, 1].plot(t, col[i], '.', ms=3, color=COL[c]); ax[c, 1].set_ylabel('g − r')
    if np.isfinite(per):
        ph = (t / per) % 1
        ax[c, 2].plot(ph, lc[i], '.', ms=3, color=COL[c]); ax[c, 2].plot(ph + 1, lc[i], '.', ms=3, color=COL[c], alpha=.3)
        ax[c, 2].invert_yaxis(); ax[c, 2].set_title(f'folded at P = {per:.2f} d', fontsize=10)
    else:
        ax[c, 2].text(.5, .5, 'not periodic', ha='center', va='center', transform=ax[c, 2].transAxes, color='0.5'); ax[c, 2].set_yticks([])
ax[-1, 0].set_xlabel('time [d]'); ax[-1, 1].set_xlabel('time [d]'); ax[-1, 2].set_xlabel('phase')
plt.tight_layout(); plt.show()"""),
md("""## 2. Foundation model

Under `lightcurve_only` the model sees the r-band Δmag curve; it reconstructs the class, the period, amplitude,
mean magnitude and SNR. (It also predicts the colour curve, but a source's mean colour is not encoded in Δmag,
so colour is only meaningful when part of it is shown: see the inpainting below.)"""),
code("""ck_path = Path('runs/fm_4k/ckpt_best.pt') if Path('runs/fm_4k/ckpt_best.pt').exists() else Path(PRE['out']) / 'ckpt_best.pt'
fm, ck = FoundationModel.load(ck_path, map_location=DEV); fm.to(DEV).eval()
print(f"{ck_path}: {sum(p.numel() for p in fm.parameters())/1e6:.2f}M params, {fm.n_tokens} tokens, best step {ck.get('step')}")
P = predict_rows(fm, store, test, 'lightcurve_only')
print(json.dumps({k: round(v, 4) for k, v in score_targets(P, store, test, PRE['eval']['targets']).items()}, indent=1))
if Path('runs/baseline.json').exists(): print('baselines:', json.dumps(json.load(open('runs/baseline.json')))[:500])"""),
code("""def confusion(ax, tr, pr, names, title):
    k = len(names); cm = np.zeros((k, k)); np.add.at(cm, (tr, pr), 1); cm /= cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1); ax.set_xticks(range(k), names, rotation=20); ax.set_yticks(range(k), names)
    for i in range(k):
        for j in range(k): ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', color='w' if cm[i, j] > .5 else 'k')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
confusion(ax[0], cls, P['cls'][:, 0], CLASSES, f"class from r band only (acc {np.mean(P['cls'][:, 0] == cls):.3f})")
j = PN.index('period'); ok = np.isfinite(props[:, j])
for c in (1, 2): s = ok & (cls == c); ax[1].scatter(props[s, j], P['props'][s, j], s=5, alpha=.5, color=COL[c], label=CLASSES[c])
ax[1].plot([1, 50], [1, 50], 'k--', lw=.8); ax[1].plot([1, 50], [.5, 25], 'k:', lw=.6); ax[1].plot([1, 50], [2, 100], 'k:', lw=.6)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlim(1, 50); ax[1].set_ylim(.5, 80)
ax[1].set_xlabel('true period [d]'); ax[1].set_ylabel('FM period [d]'); ax[1].legend(markerscale=3)
ax[1].set_title(f'period (periodic sources; dotted: ×2, ×½)\\nmedian rel. error {np.median(np.abs(P["props"][ok, j] / props[ok, j] - 1)):.3f}')
j = PN.index('amplitude')
for c in range(4): ax[2].scatter(props[cls == c, j], P['props'][cls == c, j], s=4, alpha=.4, color=COL[c], label=CLASSES[c])
ax[2].plot([0, 1.5], [0, 1.5], 'k--', lw=.8); ax[2].set_xlabel('true amplitude [mag]'); ax[2].set_ylabel('FM amplitude')
ax[2].set_title(f'amplitude (MAE {np.mean(np.abs(P["props"][:, j] - props[:, j])):.3f} mag)'); ax[2].legend(markerscale=3, fontsize=8)
plt.tight_layout(); plt.show()"""),
md("""### Inpainting gaps

Hide 10 samples (5 days, one token) and let the model fill them in. Left: the g−r colour, with both bands shown
(the model can use the colour around the gap and the r-band behaviour inside it). Right: the r band with only the
r band shown. **This small FM inpaints poorly.** The fill-in sits near the curve's mean level, not on the
neighbouring samples: even the flare's flat colour before the outburst comes back about 0.15 mag too blue. The
model was trained mostly to infer global labels (class, period, amplitude) from whole curves; it has not learned
local continuity. Smaller patches, more random-token masking and longer training are the levers to try if
inpainting matters for your data. Compare the quickstart, where it works on a simpler signal."""),
code("""rows = test[[int(np.where(cls == c)[0][k]) for c, k in ((1, 0), (1, 5), (2, 0), (3, 1))]]
W = slice(90, 100)                                                                  # token 9 of 20
b = apply_preset(batch_from_store(store, rows, fm.mods, norm, DEV), store.schema, 'lc_color')
hide = fm.preset_hide(len(rows), DEV, 'lc_color'); hide['color'] = hide['color'].clone(); hide['color'][:, 9] = True
pc = norm.decode('color', fm.predict(b, hide=hide)['color'].float()).cpu().numpy()
b = apply_preset(batch_from_store(store, rows, fm.mods, norm, DEV), store.schema, 'lightcurve_only')
hide = fm.preset_hide(len(rows), DEV, 'lightcurve_only'); hide['lc'] = hide['lc'].clone(); hide['lc'][:, 9] = True
pl = norm.decode('lc', fm.predict(b, hide=hide)['lc'].float()).cpu().numpy()
rl, rc = store.take('lc', rows), store.take('color', rows); rcls = store.take('cls', rows)[:, 0]
fig, ax = plt.subplots(4, 2, figsize=(16, 10), sharex=True)
for i in range(4):
    for a, raw, pr, lab in ((ax[i, 0], rc, pc, 'g − r'), (ax[i, 1], rl, pl, 'Δmag (r)')):
        a.axvspan(t[W.start], t[W.stop - 1], color='0.92', label='hidden')
        a.plot(t, raw[i], '.', ms=3, color='k', label='data'); a.plot(t[W], raw[i, W], 'o', ms=4, mfc='none', color='0.4', label='hidden truth')
        a.plot(t[W], pr[i, W], color='C3', lw=2, label='FM fill-in'); a.set_ylabel(lab)
    ax[i, 1].invert_yaxis(); ax[i, 0].set_title(CLASSES[rcls[i]], fontsize=10, loc='left')
ax[0, 0].legend(fontsize=8, ncol=4); ax[-1, 0].set_xlabel('time [d]'); ax[-1, 1].set_xlabel('time [d]')
plt.tight_layout(); plt.show()"""),
code("""b = apply_preset(batch_from_store(store, test, fm.mods, norm, DEV), store.schema, 'lightcurve_only')
E = fm.embed(b, 'lightcurve_only', pool='mean').float().cpu().numpy(); E -= E.mean(0)
Z = E @ np.linalg.svd(E, full_matrices=False)[2][:2].T
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for c in range(4): ax[0].scatter(*Z[cls == c].T, s=3, alpha=.4, color=COL[c], label=CLASSES[c])
ax[0].legend(markerscale=5); ax[0].set_title('FM embeddings (PCA), by class')
sc = ax[1].scatter(*Z.T, s=3, c=props[:, PN.index('log_snr')], cmap='viridis'); plt.colorbar(sc, ax=ax[1], label='log10(1 + amplitude / noise)')
ax[1].set_title('same, by variability SNR'); plt.tight_layout(); plt.show()"""),
md("""## 3. Language model

The FM's 45 tokens pass through an MLP projector into OLMo-1B (allenai/OLMo-1B-0724-hf). We load the best stage available and ask about
held-out sources in the `lc_only` regime (the LM sees the r-band curve through the FM)."""),
code("""from sciglot.vlm import train as T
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
TASKS = ['var_class', 'variability', 'period', 'amplitude', 'snr']
ri = [r['name'] for r in data.regimes].index('lc_only')
def ask(row, tasks=TASKS):
    f = data.facts(row); tasks = [k for k in tasks if ts.answer(k, f) is not None]
    b = data.build([(row, ri, k) for k in tasks], model.encode_text, model.device, with_answer=False, questions=[ts.question(k) for k in tasks])
    return list(zip([ts.question(k) for k in tasks], model.generate(b, max_new_tokens=40, do_sample=False), b['answers']))
picks = [int(test[np.where(cls == c)[0][4]]) for c in range(4)]
fig, ax = plt.subplots(4, 2, figsize=(16, 15), gridspec_kw={'width_ratios': [1.3, 2]})
for r, row in enumerate(picks):
    ax[r, 0].plot(t, store.take('lc', [row])[0], '.', ms=3, color=COL[r]); ax[r, 0].invert_yaxis()
    ax[r, 0].set_title(f'test source {row} (true: {CLASSES[r]})', fontsize=10); ax[r, 0].set_ylabel('Δmag (r)')
    txt = '\\n\\n'.join(f'Q: {q}\\nA: {a}\\n   truth: {ref}' for q, a, ref in ask(row))
    ax[r, 1].text(0, 1, txt, va='top', family='monospace', fontsize=9); ax[r, 1].axis('off')
ax[-1, 0].set_xlabel('time [d]')
fig.suptitle(f'{STAGES[0]}: the model sees only the r-band light curve', y=1.0); plt.tight_layout(); plt.show()"""),
code("""results = {}
for stage in STAGES[::-1]:
    m, d, _ = (model, data, ts) if stage == STAGES[0] else load_stage(stage)
    results[stage] = evaluate_vlm(m, d, 'lc_only', n_rows=150, tasks=TASKS + ['amp_level'], max_new_tokens=40)
    if m is not model: del m
keys = sorted(set().union(*results.values()))
print(f"{'metric':32s}" + ''.join(f'{s:>15s}' for s in results))
for k in keys:
    print(f'{k:32s}' + ''.join(f"{results[s].get(k, float('nan')):15.3f}" for s in results))
print(f"\\nFM heads for reference: class acc {np.mean(P['cls'][:, 0] == cls):.3f}")"""),
code("""recs = generate_answers(model, data, eval_items(data, 300, 'lc_only', ['var_class', 'period']), max_new_tokens=40)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cl = np.array([(p, r['facts']['var_class']) for r in recs if r['task'] == 'var_class'
               for p in [(ts.parse('var_class', r['answer']) or {}).get('var_class')] if p is not None], dtype=int).reshape(-1, 2)
if len(cl): confusion(ax[0], cl[:, 1], cl[:, 0], CLASSES, f'class parsed from answers (acc {np.mean(cl[:, 0] == cl[:, 1]):.3f}, n={len(cl)})')
else: ax[0].text(.5, .5, 'no parseable class answers', ha='center'); ax[0].axis('off')
pp = np.array([((ts.parse('period', r['answer']) or {}).get('period', np.nan), r['facts']['period'], r['facts']['var_class'])
               for r in recs if r['task'] == 'period'])
for c in (1, 2): s = pp[:, 2] == c; ax[1].scatter(pp[s, 1], pp[s, 0], s=10, alpha=.6, color=COL[c], label=CLASSES[c])
ax[1].plot([1, 50], [1, 50], 'k--', lw=.8); ax[1].set_xscale('log'); ax[1].set_yscale('log')
ax[1].set_xlabel('true period [d]'); ax[1].set_ylabel('period in answer [d]'); ax[1].legend()
ok = np.isfinite(pp[:, 0]); ax[1].set_title(f'period parsed from answers: median rel. error {np.median(np.abs(pp[ok, 0] / pp[ok, 1] - 1)):.3f} (n={ok.sum()})')
fig.suptitle(f'{STAGES[0]}: numbers read from generated text'); plt.tight_layout(); plt.show()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("lightcurves_walkthrough.ipynb")
nbf.write(nb, out); print("wrote", out)
