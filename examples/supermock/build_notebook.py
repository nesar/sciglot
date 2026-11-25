"""Build examples/supermock/supermock_walkthrough.ipynb (python build_notebook.py). Kernel: an env with torch + sciglot."""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# sciglot walkthrough — SuperMock galaxies

Everything here uses only the `sciglot` package API; the dataset-specific parts are the YAML files in this folder and
`supermock_plugin.py` (adapter + derived facts + cutout colour transform).

1. **Data** — the ArrayStore, its schema and presets.
2. **Foundation model** — what it infers from observables, and from the cutout alone.
3. **Language model** — ask the trained VLM about held-out galaxies, score its answers, compare the training stages.

Training ran as batch jobs (`run_all.sh`): `sciglot pretrain` → `sciglot train-vlm` (align) → `train-vlm train.stage=sft` → `sciglot grpo`.
Generation cells need a GPU/XPU (compute node); the rest runs anywhere."""),
code("""import json, os, sys
from pathlib import Path
import numpy as np, torch, yaml, matplotlib.pyplot as plt

# Run from examples/supermock (or the package root). Paths come from $SCIGLOT_WORK (default runs/) as in run_all.sh;
# set HF_HOME / HF_HUB_OFFLINE=1 in the kernel's environment if the node is offline.
HERE = Path.cwd() if (Path.cwd() / 'vlm.yaml').exists() else Path.cwd() / 'examples' / 'supermock'
ROOT = HERE.parents[1]; os.chdir(ROOT); sys.path.insert(0, str(HERE))
from sciglot import ArrayStore, FoundationModel, TaskSet
from sciglot.registry import import_modules
from sciglot.train.dist import pick_device
from sciglot.train.evaluate import predict_rows, score_targets
DEV = pick_device()
from sciglot.config import load_yaml
PRE = load_yaml(HERE / 'pretrain.yaml'); VLMCFG = load_yaml(HERE / 'vlm.yaml')
store = ArrayStore(PRE['store']); import_modules(store.schema.plugins)
CK = Path(VLMCFG['out']).parent
print(store.describe()); print('device', DEV)"""),
md("## 1. Data: modalities and presets"),
code("""for k, m in store.schema.modalities.items():
    print(f"{k:9s} {m.type:9s} role={m.role:5s} shape={m.feature_shape()} norm={m.norm}")
print('\\npresets:', json.dumps(store.schema.presets, indent=1))
from supermock_plugin import supermock_lupton
row = int(store.ids_of('test')[0])
raw = {k: store.take(k, [row])[0] for k in store.schema.modalities}
fig, ax = plt.subplots(1, 4, figsize=(18, 3.4))
ax[0].plot(np.geomspace(0.09, 35, 500), raw['sed']); ax[0].set_xscale('log'); ax[0].set_title('SED (log f_nu)')
ax[1].plot(store.schema.meta['phot_wl_um'], raw['phot'], '.'); ax[1].invert_yaxis(); ax[1].set_title('photometry (AB)')
ax[2].plot(store.schema.meta['sfh_age_gyr'], raw['sfh']); ax[2].set_title('SFH (to z_obs)')
ax[3].imshow(supermock_lupton(torch.as_tensor(raw['stamp'][None].astype(np.float32)))[0].permute(1, 2, 0), origin='lower'); ax[3].axis('off'); ax[3].set_title('g/r/i cutout')
plt.tight_layout(); plt.show()"""),
md("""The rendered g/r/i cutouts (64×64 px, Sérsic bulge + disk from the catalogue morphology, PSF and noise)
for 15 resolved test galaxies ordered by redshift (low z at the top left)."""),
code("""names = store.schema.modalities['scalars'].names; mnames = store.schema.modalities['morph'].names
gal = np.sort(np.random.default_rng(1).choice(store.ids_of('test'), 4000, replace=False))
sc, mo = store.take('scalars', gal), store.take('morph', gal)
re_ = mo[:, mnames.index('re_arcsec')]; big = np.where((re_ > 0.6) & (re_ < 4) & (sc[:, names.index('redshift')] > 0.02))[0]   # resolved, not nearby giants
big = big[np.argsort(sc[big, names.index('redshift')])]; order = big[np.linspace(0, len(big) - 1, 15).astype(int)]
imgs = supermock_lupton(torch.as_tensor(store.take('stamp', gal[order]).astype(np.float32))).permute(0, 2, 3, 1).numpy()
fig, ax = plt.subplots(3, 5, figsize=(15, 9.6))
for a, i, im in zip(ax.flat, order, imgs):
    a.imshow(im, origin='lower'); a.axis('off')
    a.set_title(f"z={sc[i, names.index('redshift')]:.2f}  logM*={sc[i, names.index('log_mstar_zobs')]:.1f}\\n"
                f"B/T={mo[i, mnames.index('bt')]:.2f}  r_e={mo[i, mnames.index('re_arcsec')]:.1f}\\"  sSFR={sc[i, names.index('log_ssfr')]:.1f}", fontsize=9)
fig.suptitle('SuperMock g/r/i cutouts (test sky)'); plt.tight_layout(); plt.show()"""),
md("""## 2. Foundation model

`predict_rows(model, store, rows, preset)` reconstructs everything a preset does not show, in physical units.
Shown features pass through unchanged; hidden ones come from the reconstruction heads."""),
code("""fm, ck = FoundationModel.load(Path(PRE['out']) / 'ckpt_best.pt', map_location=DEV); fm.to(DEV)
print(f"{sum(p.numel() for p in fm.parameters())/1e6:.1f}M params, {fm.n_tokens} tokens, best step {ck.get('step')}")
rows = np.sort(np.random.default_rng(0).choice(store.ids_of('test'), 6000, replace=False))   # rows are stored in redshift order: sample randomly
truth = store.take('scalars', rows); names = store.schema.modalities['scalars'].names
P = {p: predict_rows(fm, store, rows, p) for p in ('observation', 'image_only')}
for p in P:
    print(p, json.dumps({k: round(v, 4) for k, v in score_targets(P[p], store, rows, PRE['eval']['targets']).items()}))"""),
code("""fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for r, p in enumerate(P):
    for a, (n, lab) in zip(ax[r], [('redshift', 'z'), ('log_mstar_zobs', 'log M*'), ('log_ssfr', 'log sSFR'), ('log_mhalo_now', 'log M_halo')]):
        j = names.index(n); t, y = truth[:, j], P[p]['scalars'][:, j]
        a.hexbin(t, y, gridsize=70, bins='log', mincnt=1); lo, hi = np.percentile(t, [0.5, 99.5]); a.plot([lo, hi], [lo, hi], 'r--', lw=.8)
        a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_xlabel(f'true {lab}'); a.set_ylabel(f'FM {lab}'); a.set_title(f'{p}: {lab}')
plt.tight_layout(); plt.show()"""),
md("""### Whole curves, not just numbers

The same `predict_rows` call returns the hidden sequence modalities. From the SED + photometry the model
reconstructs the star-formation history and the halo mass-accretion history; from the cutout alone it
reconstructs the full SED. (Histories are defined only up to the observation epoch.)"""),
code("""lam = np.geomspace(0.09, 35, 500); t_sfh = np.array(store.schema.meta['sfh_age_gyr']); t_mah = np.array(store.schema.meta['mah_age_gyr'])
pick = [int(np.argsort(truth[:, names.index('log_mstar_zobs')])[k]) for k in (1500, 3500, 5000, 5900)]
fig, ax = plt.subplots(3, 4, figsize=(18, 10))
for c, i in enumerate(pick):
    r = rows[i]
    img = supermock_lupton(torch.as_tensor(store.take('stamp', [r]).astype(np.float32)))[0].permute(1, 2, 0).numpy()
    ins = ax[0, c].inset_axes([0.62, 0.02, 0.36, 0.36]); ins.imshow(img, origin='lower'); ins.axis('off')
    ax[0, c].plot(lam, store.take('sed', [r])[0], 'k', lw=1, label='true SED'); ax[0, c].plot(lam, P['image_only']['sed'][i], 'C3', lw=1, label='FM from cutout only')
    ax[0, c].set_xscale('log'); ax[0, c].set_title(f"z={truth[i, names.index('redshift')]:.2f}, logM*={truth[i, names.index('log_mstar_zobs')]:.2f}")
    ts_, tm_ = store.take('sfh', [r])[0], store.take('mah', [r])[0]                   # NaN after the observation epoch
    ax[1, c].plot(t_sfh, ts_, 'k', lw=1, label='true SFH'); ax[1, c].plot(t_sfh, np.where(np.isfinite(ts_), P['observation']['sfh'][i], np.nan), 'C0', lw=1.5, label='FM from SED + phot')
    ax[2, c].plot(t_mah, tm_, 'k', lw=1, label='true MAH'); ax[2, c].plot(t_mah, np.where(np.isfinite(tm_), P['observation']['mah'][i], np.nan), 'C0', lw=1.5, label='FM from SED + phot')
ax[0, 0].set_ylabel('SED (log f_nu)'); ax[1, 0].set_ylabel('SFH'); ax[2, 0].set_ylabel('halo MAH')
ax[0, 0].set_xlabel('wavelength [µm]'); ax[1, 0].set_xlabel('age [Gyr]'); ax[2, 0].set_xlabel('age [Gyr]')
for a in ax[:, 0]: a.legend(fontsize=8, loc='upper left')
plt.tight_layout(); plt.show()"""),
md("""### Where the errors are: redshift bins

Only ~1 % of galaxies are at z > 0.65, so averages hide the tail. Binned in redshift, the photo-z scatter from
SED + photometry stays small, while cutout-only estimates degrade quickly with redshift."""),
code("""z = truth[:, names.index('redshift')]; edges = np.array([0, .1, .2, .3, .45, .65, 1.0, 1.7])
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for p, c in zip(P, ('C0', 'C3')):
    dz = (P[p]['scalars'][:, names.index('redshift')] - z) / (1 + z)
    nm = [1.4826 * np.median(np.abs(dz[(z >= a) & (z < b)])) if ((z >= a) & (z < b)).sum() > 5 else np.nan for a, b in zip(edges[:-1], edges[1:])]
    ax[0].step(edges[:-1], nm, where='post', color=c, label=p)
ax[0].set_yscale('log'); ax[0].set_xlabel('true z'); ax[0].set_ylabel('NMAD of Δz/(1+z)'); ax[0].legend(); ax[0].set_title('photo-z scatter per redshift bin')
cnt = np.histogram(z, edges)[0]; lab = [f'{a:.2f}–{b:.2f}' for a, b in zip(edges[:-1], edges[1:])]
ax[1].bar(lab, cnt, color='0.6'); ax[1].set_yscale('log'); ax[1].tick_params(axis='x', rotation=30)
for k, n in enumerate(cnt): ax[1].text(k, n, str(n), ha='center', va='bottom', fontsize=8)
ax[1].set_xlabel('true z bin'); ax[1].set_ylabel('test galaxies (of 6000)'); ax[1].set_title('galaxies per bin')
plt.tight_layout(); plt.show()"""),
md("""## 3. Language model

Load the latest stage available (GRPO > SFT > align) and ask about a held-out galaxy under different regimes
(what the model is shown). Answers are parsed with the task templates and scored against the facts."""),
code("""from sciglot.vlm import train as T
from sciglot.vlm.data import QAData
from sciglot.vlm.evaluate import evaluate_vlm, eval_items, generate_answers
from sciglot.text.scoring import score_records
stages = [s for s in ('grpo', 'sft', 'align') if (CK / f'vlm_{s}' / 'final' / 'trainable.safetensors').exists()]
print('available stages:', stages)
def load_stage(stage):
    cfg = dict(VLMCFG, train={'init_from': str(CK / f'vlm_{stage}' / 'final')})
    model, _, st, ts = T.build(cfg, need_lora=stage != 'align')
    model.to(DEV).eval()
    data = QAData(st, ts, cfg['regimes'], cfg['lanes'], {n: l.modalities for n, l in model.lanes.items() if hasattr(l, 'modalities')}, 'test')
    return model, data, ts
model, data, ts = load_stage(stages[0])
row = int(data.rows[7]); f = data.facts(row)
print('truth:', ts.caption(f))
for reg in ('obs', 'image', 'obs_image'):
    ri = [r['name'] for r in data.regimes].index(reg)
    for task in ('redshift', 'sfr', 'central', 'morphology'):
        if task not in data.regimes[ri]['tasks']: continue
        b = data.build([(row, ri, task)], model.encode_text, model.device, with_answer=False, questions=[ts.question(task)])
        print(f"[{reg:9s}] {ts.question(task)}\\n            -> {model.generate(b)[0]}")"""),
md("""### Asking about galaxies from their image alone

The `image` regime shows the model only the g/r/i cutout (through the SigLIP2 lane). Answers next to each cutout,
with the truth underneath."""),
code("""def ask(row, reg, tasks):
    ri = [r['name'] for r in data.regimes].index(reg); f = data.facts(row)
    tasks = [t for t in tasks if t in data.regimes[ri]['tasks'] and ts.answer(t, f) is not None]
    b = data.build([(row, ri, t) for t in tasks], model.encode_text, model.device, with_answer=False, questions=[ts.question(t) for t in tasks])
    return list(zip([ts.question(t) for t in tasks], model.generate(b, max_new_tokens=64, do_sample=False), b['answers']))
zs = np.array([data.facts(int(r))['redshift'] for r in data.rows[:400]])
gals = [int(data.rows[i]) for i in np.argsort(zs)[[40, 160, 280, 380]]]       # spread in redshift
fig, ax = plt.subplots(4, 2, figsize=(16, 17), gridspec_kw={'width_ratios': [1, 3.2]})
for r, row in enumerate(gals):
    img = supermock_lupton(torch.as_tensor(store.take('stamp', [row]).astype(np.float32)))[0].permute(1, 2, 0).numpy()
    ax[r, 0].imshow(img, origin='lower'); ax[r, 0].axis('off'); ax[r, 0].set_title(f'held-out galaxy {row}')
    txt = '\\n'.join(f'Q: {q}\\nA: {a}\\n   truth: {ref}' for q, a, ref in ask(row, 'image', ['redshift', 'morphology', 'size', 'colour', 'sfr']))
    ax[r, 1].text(0, 1, txt, va='top', family='monospace', fontsize=9); ax[r, 1].axis('off')
fig.suptitle(f'{stages[0]} model, image-only regime', y=1.0); plt.tight_layout(); plt.show()"""),
code("""# Score every stage on the same held-out prompts (SED + photometry regime, and image-only regime)
results = {}
for stage in stages[::-1]:
    m, d, _ = load_stage(stage)
    results[stage] = {reg: evaluate_vlm(m, d, reg, n_rows=150, max_new_tokens=64) for reg in ('obs', 'image')}
    del m; torch.xpu.empty_cache() if DEV.type == 'xpu' else None
keys = [('obs', 'redshift/redshift/nmad_1pz'), ('obs', 'mstar/log_mstar_zobs/mae'), ('obs', 'sfr/log_ssfr/mae'),
        ('obs', 'central/variant_acc'), ('obs', 'sfr/state/acc'), ('image', 'redshift/redshift/nmad_1pz'),
        ('image', 'morphology/bt/mae'), ('image', 'colour/g_r/mae')]
print(f"{'metric':38s}" + ''.join(f'{s:>10s}' for s in results))
for reg, k in keys:
    print(f"{reg + ' ' + k:38s}" + ''.join(f"{results[s][reg].get(k, float('nan')):10.4f}" for s in results))"""),
code("""# Parsed answers vs truth for the best stage
recs = generate_answers(model, data, eval_items(data, 200, 'obs', ['redshift', 'mstar', 'sfr', 'halo']))
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for a, (task, fld, lab) in zip(ax, [('redshift', 'redshift', 'z'), ('mstar', 'log_mstar_zobs', 'log M*'), ('sfr', 'log_ssfr', 'log sSFR'), ('halo', 'log_mhalo_now', 'log M_halo')]):
    pr = [(ts.parse(task, r['answer']) or {}).get(fld) for r in recs if r['task'] == task]
    tr = [r['facts'][fld] for r in recs if r['task'] == task]
    pt = np.array([(p, t) for p, t in zip(pr, tr) if p is not None and t is not None])
    a.scatter(pt[:, 1], pt[:, 0], s=10, alpha=.6); lo, hi = np.percentile(pt, [1, 99]); a.plot([lo, hi], [lo, hi], 'r--', lw=.8)
    a.set_xlabel(f'true {lab}'); a.set_ylabel(f'answer {lab}'); a.set_title(f'{task} (n={len(pt)})')
fig.suptitle(f'{stages[0]} model: numbers parsed from its answers (held-out sky, SED + photometry)'); plt.tight_layout(); plt.show()"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("supermock_walkthrough.ipynb")
nbf.write(nb, out); print("wrote", out)
