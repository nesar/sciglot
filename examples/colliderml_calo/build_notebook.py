"""Build the two notebooks of examples/colliderml_calo (python build_notebook.py):

    colliderml_calo_training.ipynb    data -> pretrained backbone -> tokens -> align / SFT / GRPO -> evaluation
    colliderml_calo_deployment.ipynb  raw calorimeter hits of any event -> answers, with CaloAssistant (deploy.py)

Both read the outputs of run_aurora.sh (runs/) and the ssl_henp_aurora pretraining run. Environment variables change
the paths: CALO_RUNS (default runs; runs/smoke for the smoke test) and SSL_RUN (the ssl_hep_np run directory).
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = """import json, os, time
from pathlib import Path
import numpy as np, torch, matplotlib.pyplot as plt
HERE = Path.cwd() if (Path.cwd() / 'vlm.yaml').exists() else Path.cwd() / 'examples' / 'colliderml_calo'
os.chdir(HERE)                                       # configs use paths relative to this folder
from omegaconf import OmegaConf
from sciglot import ArrayStore
from sciglot.config import load_yaml
from sciglot.schema import Schema
from sciglot.text.tasks import TaskSet
from ssl_hep_np.data.dataset import label_classes, load_splits
from calo_tokens import FACTS, GEOM, encode, event_facts, load_backbone
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
RUNS = Path(os.environ.get('CALO_RUNS', 'runs'))
SSL_RUN = Path(os.environ.get('SSL_RUN', '../../../../codes/ssl_henp_aurora/runs/masked_particle/mae_aurora')).resolve()
SSL_CKPT = SSL_RUN / 'last.ckpt'
ts = TaskSet(load_yaml('tasks.yaml'), Schema.load('schema.yaml').object)
STAGES = [s for s in ('vlm_align', 'vlm_sft', 'vlm_grpo') if (RUNS / s / 'final' / 'trainable.safetensors').exists()]
print('backbone run:', SSL_RUN); print('VLM stages in', RUNS, ':', STAGES)"""

TEST_EVENTS = """def raw_test_split(cfg):
    \"\"\"The test split of the backbone run's datasets as stored (GeV, mm), and the class index of every dataset label.\"\"\"
    ds = [OmegaConf.merge(d, {'n_train': 1, 'n_val': 1, 'n_tune': 1, 'n_test': 'all'}) for d in cfg.datasets.values()]
    channels, class_of_label = label_classes(list(cfg.datasets), 'channel')
    return load_splits(ds, normalize=False)['test'].hf, channels, class_of_label

def hits_of(e):
    \"\"\"(N, 4) [E GeV, x, y, z mm] of one event row.\"\"\"
    return np.stack([e['total_energy'], e['x'], e['y'], e['z']], 1).astype(np.float32)

def truth_of(e, class_of_label):
    \"\"\"The facts the questions ask about, from the raw hits and the label of one event row.\"\"\"
    f = event_facts(np.asarray(e['total_energy']), np.asarray(e['detector']), str(e['source']))
    return ts.complete({**f, 'process': int(class_of_label[int(e['label'])])})"""

# ───────────────────────────────────────── training notebook ─────────────────────────────────────────
training = [
md("""# sciglot × ssl_hep_np: a language model that reads calorimeter events

ColliderML (CERN, Release 1) simulates proton–proton collisions in a full detector. Each event is a cloud of
20–50 thousand calorimeter hits `[E, x, y, z]`. Two processes are mixed: gluon-fusion Higgs (ggF) and top-quark
pairs (ttbar). This notebook walks through how a small language model learns to answer questions about these
events, using a self-supervised calorimeter foundation model as its eyes.

```
raw hits ──► ssl_hep_np Transformer (Point-MAE pretrained, frozen) ──► 63 regions + 1 event token (calo_tokens.py)
         ──► sciglot embedding lane ──► MLP projector ──► OLMo-1B (+ LoRA) ──► answer
```

| stage | code | what is trained |
|---|---|---|
| 0. pretrain the backbone | `ssl_henp_aurora` (`docs/aurora.md`) | the 4.3M-parameter Transformer, Point-MAE |
| 1. tokens + store | `embed.py encode`, `embed.py build` | nothing: the backbone is frozen |
| 2. align | `sciglot train-vlm` | the projector only |
| 3. SFT | `sciglot train-vlm train.stage=sft` | projector + LoRA on the LM |
| 4. GRPO (RL) | `sciglot grpo` | LoRA, rewarded by how close parsed answers are to the truth |

`run_aurora.sh` runs stages 1–4 and the evaluations on one Aurora node; this notebook reads their outputs. Set
`CALO_RUNS=runs/smoke` to read the outputs of the smoke run instead."""),
code(SETUP),
code("""store = ArrayStore(str(RUNS / 'store'))
CH = store.schema.meta['channels']; COL = ['C0', 'C3']
test, train = store.ids_of('test'), store.ids_of('train')
facts, proc = store.take('calo', test), store.take('process', test)[:, 0]
print(store.describe())"""),
md("""## 1. The events

The facts that the questions ask about are computed from the raw hits (`calo_tokens.event_facts`). ttbar events
are busier and more energetic than ggF events, but the distributions overlap: the process cannot be read off any
single number."""),
code("""fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for a, i, name in zip(ax, range(4), ['number of hits', 'total energy [GeV]', 'ECAL energy fraction', 'barrel energy fraction']):
    lo, hi = np.nanpercentile(facts[:, i], [0.5, 99.5])
    for c in range(len(CH)):
        a.hist(facts[proc == c, i], bins=50, range=(lo, hi), histtype='step', lw=1.5, color=COL[c], label=CH[c], density=True)
    a.set_xlabel(name); a.set_yticks([])
ax[0].legend(); plt.tight_layout(); plt.show()"""),
code(TEST_EVENTS + """

backbone, ssl_cfg = load_backbone(str(SSL_CKPT), torch.device('xpu', 0) if torch.xpu.is_available() else torch.device('cpu'))
hf, channels, class_of_label = raw_test_split(ssl_cfg)
e = hf[0]; hits = hits_of(e); truth = truth_of(e, class_of_label)
r = np.hypot(hits[:, 1], hits[:, 2]); le = np.log10(np.clip(hits[:, 0], 1e-4, None))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
ax[0].scatter(hits[:, 1], hits[:, 2], s=1, c=le, cmap='viridis'); ax[0].set_aspect('equal')
ax[0].set(xlabel='x [mm]', ylabel='y [mm]', title='transverse view')
sc = ax[1].scatter(hits[:, 3], r, s=1, c=le, cmap='viridis'); ax[1].set(xlabel='z [mm]', ylabel='r [mm]', title='side view')
plt.colorbar(sc, ax=ax[1], label='log10 E [GeV]')
fig.suptitle(f"test event 0: {channels[truth['process']]}, {int(truth['n_hits'])} hits, {truth['e_total']:.0f} GeV"); plt.tight_layout(); plt.show()"""),
md("""## 2. The pretrained backbone

The backbone was pretrained without labels: Point-MAE hides 60% of the hit patches and reconstructs them from
the rest. Its loss curve comes from the pretraining run. Below it, the event vector `h` (the first 256 numbers of
token 0) of held-out events: a linear classifier and a linear regression trained on these frozen vectors show how
much of the process and of the hit count the backbone already encodes, before any language model is involved."""),
code("""from ssl_hep_np.utils.plots import epoch_history
hist = epoch_history(SSL_RUN)
fig, ax = plt.subplots(figsize=(6, 4))
for split, style in (('train', 'o-'), ('val', 'o--')):
    ep, v = zip(*sorted(hist[f'{split}_ssl_loss'].items())); ax.plot(ep, v, style, label=split)
ax.set(xlabel='epoch', ylabel='Chamfer loss', title='Point-MAE pretraining (ssl_henp_aurora)', xticks=ep); ax.legend(); plt.show()"""),
code("""from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
D = backbone.backbone.out_dim
event_vectors = lambda ids: np.concatenate([store.take('tokens', ids[i:i + 2000])[:, 0, :D] for i in range(0, len(ids), 2000)]).astype(np.float32)
h_tr, h_te = event_vectors(train), event_vectors(test)     # token 0 of every event; read in chunks of 2000 events
y_tr, y_te = store.take('process', train)[:, 0], proc
n_tr, n_te = np.log(store.take('calo', train)[:, 0]), np.log(facts[:, 0])
mu, sd = h_tr.mean(0), h_tr.std(0) + 1e-6
clf = LogisticRegression(max_iter=2000).fit((h_tr - mu) / sd, y_tr)
reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit((h_tr - mu) / sd, n_tr)
auc = roc_auc_score(y_te, clf.predict_proba((h_te - mu) / sd)[:, 1]); r2 = r2_score(n_te, reg.predict((h_te - mu) / sd))
E = (h_te - mu) / sd; Z = E @ np.linalg.svd(E - E.mean(0), full_matrices=False)[2][:2].T
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for c in range(len(CH)): ax[0].scatter(*Z[proc == c].T, s=4, alpha=.4, color=COL[c], label=CH[c])
ax[0].legend(markerscale=4); ax[0].set_title(f'event vector h (PCA); linear probe ROC AUC {auc:.3f}')
sc = ax[1].scatter(*Z.T, s=4, c=n_te, cmap='plasma'); plt.colorbar(sc, ax=ax[1], label='log(number of hits)')
ax[1].set_title(f'same, by hit count; linear R² of log hits {r2:.3f}'); plt.tight_layout(); plt.show()"""),
md("""## 3. From hits to 64 tokens

`calo_tokens.encode` runs the backbone on every hit, then cuts the event into 63 regions with farthest-point
sampling. Each region token is the mean backbone feature of its hits plus five geometry numbers: log10 of the region
energy, and the energy-weighted centroid as r, η, cos φ, sin φ. Regions are sorted by energy. Token 0 is the event
vector `h` and log10 of the event energy. The language model sees only these 64 × 261 numbers."""),
code("""tok = encode(backbone, [hits])[0]
g = tok[1:, -GEOM:]; ok = np.isfinite(g[:, 0])
rr, eta, phi = g[ok, 1], g[ok, 2], np.arctan2(g[ok, 4], g[ok, 3])
fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [1, 1.6]})
he = np.arcsinh(hits[:, 3] / np.clip(r, 1e-6, None)); hp = np.arctan2(hits[:, 2], hits[:, 1])
ax[0].scatter(he, hp, s=1, c='0.8'); sc = ax[0].scatter(eta, phi, s=30 * (g[ok, 0] - g[ok, 0].min() + 0.2), c=g[ok, 0], cmap='magma', edgecolor='k', lw=.4)
plt.colorbar(sc, ax=ax[0], label='log10 region energy [GeV]'); ax[0].set(xlabel='η', ylabel='φ', title='hits (grey) and the 63 region centroids')
im = ax[1].imshow(np.nan_to_num((tok - np.nanmean(tok, 0)) / (np.nanstd(tok, 0) + 1e-6)), aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3)
ax[1].axvline(tok.shape[1] - GEOM - .5, color='k', lw=1); ax[1].set(xlabel='feature (last 5: geometry)', ylabel='token (0 = event, then regions by energy)', title='the 64 × 261 tokens, standardised per feature')
plt.tight_layout(); plt.show()"""),
md("""## 4. Training the language model

`align` trains only the projector that maps tokens into the LM's embedding space, on captions and questions
generated from the facts (`tasks.yaml`). `sft` adds LoRA adapters to the LM. `grpo` samples a group of answers per
question, parses each one with the answer templates, and rewards it by how close it is to the truth: exact class for
the process, relative error for counts and energies. Below: the training curves of each stage."""),
code("""def jsonl(p): return [json.loads(l) for l in open(p)] if Path(p).exists() else []
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
for s, c in (('vlm_align', 'C0'), ('vlm_sft', 'C1')):
    m = [r for r in jsonl(RUNS / s / 'metrics.jsonl') if 'loss' in r and 'step' in r]
    if m: ax[0].plot([r['step'] for r in m], [r['loss'] for r in m], color=c, label=s)
ax[0].set(xlabel='step', ylabel='next-token loss', title='align and SFT'); ax[0].legend()
g = [r for r in jsonl(RUNS / 'vlm_grpo' / 'metrics.jsonl') if 'reward' in r]
if g:
    st = [r['step'] for r in g]
    ax[1].plot(st, [r['reward'] for r in g], label='reward'); ax[1].plot(st, [r['accuracy'] for r in g], label='accuracy')
    ax[1].plot(st, [r['format'] for r in g], label='parseable'); ax[1].legend(); ax[2].plot(st, [r['kl'] for r in g], color='C3')
ax[1].set(xlabel='step', title='GRPO: mean over sampled answers'); ax[2].set(xlabel='step', ylabel='KL to the SFT model', title='GRPO')
plt.tight_layout(); plt.show()"""),
md("""## 5. Evaluation on held-out events

Each stage answered the same held-out questions after training (`eval.json`). Answers are parsed back into numbers
with the templates; `parse_rate` is the fraction that could be parsed, the other metrics are computed over the parsed
ones."""),
code("""ev = {s: json.loads((RUNS / s / 'eval.json').read_text())['calo'] for s in STAGES if (RUNS / s / 'eval.json').exists()}
keys = sorted(set().union(*ev.values())) if ev else []
print(f"{'metric':30s}" + ''.join(f'{s:>12s}' for s in ev))
for k in keys: print(f'{k:30s}' + ''.join(f"{ev[s].get(k, float('nan')):12.3f}" for s in ev))"""),
code("""best = STAGES[-1] if STAGES else None
recs = jsonl(RUNS / best / 'eval_calo.jsonl') if best else []
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
pc = np.array([(r['facts']['process'], (ts.parse('process', r['answer']) or {}).get('process', -1)) for r in recs if r['task'] == 'process']).reshape(-1, 2)
if len(pc):
    M = np.array([[np.sum((pc[:, 0] == t) & (pc[:, 1] == p)) for p in (*range(len(CH)), -1)] for t in range(len(CH))])
    ax[0].imshow(M, cmap='Blues'); [ax[0].text(j, i, M[i, j], ha='center', va='center') for i in range(M.shape[0]) for j in range(M.shape[1])]
    ax[0].set(xticks=range(len(CH) + 1), xticklabels=[*CH, 'unparsed'], yticks=range(len(CH)), yticklabels=CH, xlabel='answer', ylabel='truth')
    ax[0].set_title(f'process, {best}: accuracy {np.mean(pc[:, 0] == pc[:, 1]):.3f} (n={len(pc)})')
for a, task, fld, lab in ((ax[1], 'n_hits', 'n_hits', 'number of hits'), (ax[2], 'energy', 'e_total', 'total energy [GeV]')):
    v = np.array([((ts.parse(task, r['answer']) or {}).get(fld, np.nan), r['facts'][fld]) for r in recs if r['task'] == task]).reshape(-1, 2)
    if len(v):
        a.scatter(v[:, 1], v[:, 0], s=10, alpha=.6); lim = [np.nanmin(v), np.nanmax(v)]; a.plot(lim, lim, 'k--', lw=.8)
        a.set(xlabel=f'true {lab}', ylabel=f'{lab} in the answer', title=f'median relative error {np.nanmedian(np.abs(v[:, 0] / v[:, 1] - 1)):.3f}')
plt.tight_layout(); plt.show()"""),
code("""for r in [r for r in recs if r['task'] in ('process', 'n_hits', 'activity')][:6]:
    print(f"Q: {r['question']}\\nA: {r['answer']}\\n   reference: {r['reference']}\\n")"""),
md("""## 6. Running it yourself (Aurora)

```bash
# 0. backbone: ssl_henp_aurora/docs/aurora.md (Point-MAE, 8 tiles, about 1.5 h)
# 1-4. tokens, store, align, SFT, GRPO and their evaluations, one node:
qsub -A <project> -q capacity -v SSL_CKPT=<ssl_henp_aurora>/runs/masked_particle/mae_aurora/last.ckpt run_aurora.sh
```

`colliderml_calo_deployment.ipynb` uses the trained model on events that never went through the store."""),
]

# ───────────────────────────────────────── deployment notebook ─────────────────────────────────────────
deployment = [
md("""# Deploying the calorimeter assistant

A deployed model needs three things: the ssl_hep_np backbone checkpoint (`last.ckpt` of the pretraining run), the
trained VLM parts (`runs/<stage>/final`: projector and LoRA weights, about 60 MB), and the base language model
(OLMo-1B, allenai/OLMo-1B-0724-hf, read from the Hugging Face cache; compute nodes are offline). `deploy.CaloAssistant` puts them
together. An event goes through the same path as in training, `raw hits → backbone → calo_tokens.encode → projector
→ LM`, but nothing is read from the store: any event the backbone accepts can be asked about.

```python
from deploy import CaloAssistant
bot = CaloAssistant(ssl_ckpt='<run>/last.ckpt', vlm_ckpt='runs/vlm_grpo/final')
bot.ask(hits, 'Which physics process produced this collision event?')     # hits: (N, 4) [E GeV, x, y, z mm]
```

From a shell: `python deploy.py --ssl-ckpt <run>/last.ckpt --vlm-ckpt runs/vlm_grpo/final --event 0 "<question>"`."""),
code(SETUP),
code(TEST_EVENTS + """

from deploy import CaloAssistant
VLM_CKPT = RUNS / STAGES[-1] / 'final'
t0 = time.time(); bot = CaloAssistant(str(SSL_CKPT), str(VLM_CKPT)); print(f'loaded {VLM_CKPT} on {bot.device} in {time.time() - t0:.1f} s')
hf, channels, class_of_label = raw_test_split(bot.ssl_cfg)
QUESTIONS = {name: ts.question(name) for name in ts.tasks}
print(len(hf), 'test events;', 'questions:', json.dumps(QUESTIONS, indent=1))"""),
md("""## 1. One event, every question

One event of each process from the test split of the backbone run. `bot.tokens` computes the 64 tokens once; passing
them to `bot.ask` skips the backbone for the following questions."""),
code("""labels = np.asarray(hf['label'])
picks = [int(np.where(np.asarray([class_of_label[int(l)] for l in labels]) == c)[0][5]) for c in range(len(channels))]
for i in picks:
    e = hf[i]; hits = hits_of(e); truth = truth_of(e, class_of_label)
    t0 = time.time(); tok = bot.tokens(hits); t1 = time.time()
    answers = bot.ask(hits, list(QUESTIONS.values()), tokens=tok); t2 = time.time()
    print(f"=== test event {i}: {channels[truth['process']]}, {int(truth['n_hits'])} hits   (tokens {t1 - t0:.2f} s, {len(answers)} answers {t2 - t1:.2f} s)")
    for (task, q), a in zip(QUESTIONS.items(), answers):
        print(f'Q: {q}\\nA: {a}\\n   truth: {ts.answer(task, truth)}')
    print()"""),
md("""## 2. Many events: accuracy and speed

`N` events per process, each asked the process question and the hit-count question. Answers are parsed with the
templates of `tasks.yaml`."""),
code("""N = int(os.environ.get('N_EVENTS', 25))
rng = np.random.default_rng(1); cls = np.asarray([class_of_label[int(l)] for l in labels])
rows = np.concatenate([rng.choice(np.where(cls == c)[0], N, replace=False) for c in range(len(channels))])
res, t_tok, t_gen = [], [], []
for i in rows:
    e = hf[int(i)]; hits = hits_of(e); truth = truth_of(e, class_of_label)
    t0 = time.time(); tok = bot.tokens(hits); t1 = time.time()
    a_proc, a_hits = bot.ask(hits, [QUESTIONS['process'], QUESTIONS['n_hits']], tokens=tok); t2 = time.time()
    t_tok.append(t1 - t0); t_gen.append(t2 - t1)
    res.append((truth['process'], (ts.parse('process', a_proc) or {}).get('process', -1),
                truth['n_hits'], (ts.parse('n_hits', a_hits) or {}).get('n_hits', np.nan)))
res = np.array(res, dtype=float)
print(f'process accuracy {np.mean(res[:, 0] == res[:, 1]):.3f}, unparsed {np.mean(res[:, 1] < 0):.3f}  (n={len(res)})')
print(f'hit count: median relative error {np.nanmedian(np.abs(res[:, 3] / res[:, 2] - 1)):.3f}, parsed {np.mean(np.isfinite(res[:, 3])):.3f}')
print(f'time per event: tokens {np.median(t_tok):.2f} s, two answers {np.median(t_gen):.2f} s (median, {bot.device})')
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for c in range(len(channels)):
    s = res[:, 0] == c; ax[0].scatter(res[s, 2], res[s, 3], s=14, alpha=.7, color=['C0', 'C3'][c], label=channels[c])
lim = [np.nanmin(res[:, 2:]), np.nanmax(res[:, 2:])]; ax[0].plot(lim, lim, 'k--', lw=.8); ax[0].legend()
ax[0].set(xlabel='true number of hits', ylabel='number in the answer', title='hit count from text')
ax[1].hist(t_tok, bins=20, alpha=.7, label='backbone + tokens'); ax[1].hist(t_gen, bins=20, alpha=.7, label='LM, two answers')
ax[1].set(xlabel='seconds per event'); ax[1].legend(); plt.tight_layout(); plt.show()"""),
md("""## 3. Questions outside the templates

The model was trained on the question wordings of `tasks.yaml` and on captions. Other wordings test how far that
generalises; answers to them are not scored."""),
code("""e = hf[picks[-1]]; hits = hits_of(e); tok = bot.tokens(hits)
for q in ['Describe this collision event.', 'Is most of the energy in the electromagnetic calorimeter?',
          'Was this event likely to contain top quarks?']:
    print(f'Q: {q}\\nA: {bot.ask(hits, q, tokens=tok)}\\n')
print('truth:', truth_of(e, class_of_label))"""),
]

kernel = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
for name, cells in (("colliderml_calo_training.ipynb", training), ("colliderml_calo_deployment.ipynb", deployment)):
    out = Path(__file__).with_name(name)
    nbf.write(nbf.v4.new_notebook(cells=cells, metadata=kernel), out)
    print("wrote", out)
