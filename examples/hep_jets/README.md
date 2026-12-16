# hep_jets: boosted-jet tagging with sciglot (particle sets)

This example shows that sciglot is not tied to galaxies. It uses only the public API and YAML configs, with
no custom adapter or plugin code. The data are synthetic boosted jets in three classes: QCD (1-prong),
W → qq (2-prong) and top → bW → bqq (3-prong). Each jet is stored as up to 64 pT-ordered constituents.

| file | what |
|---|---|
| `make_jets.py` | seeded generator. Writes `data/constituents.npy` (N, 64, 4) `[log_pt, d_eta, d_phi, log_e]`, NaN-padded, and `data/jets.parquet` (jet scalars, `pileup_bin`, `jet_class`, `event_id`, `run_id`) |
| `schema.yaml` | `parts` (set, `ordered`, `anchor_features: [d_eta, d_phi]`), `jet` (scalars), `event` (categorical pileup), `label` (categorical, `role: target`) and presets |
| `ingest.yaml` | generic `files` adapter with a `group` split on `event_id`. The two jets of an event never straddle splits (verified: 0 events) |
| `pretrain.yaml` | d_model 128, 4 layers, 1500 steps, batch 128. Evaluates under `constituents_only` and `with_kinematics` |
| `tasks.yaml` | `jet_class` (labels), `mass` (`{mass:.1f}`, rel reward), `prongs` (`derive: bins` from the truth class), `boost` (conditional variants on pT), `pileup` (labels), `substructure` (two numbers) |
| `vlm.yaml` | one `fm` lane → `resampler` (72 FM tokens → 16 LM tokens) → OLMo-1B (`allenai/OLMo-1B-0724-hf`). Regimes use the presets |
| `baseline.py` | majority class plus sklearn HistGradientBoosting on the six jet scalars |
| `run_all.sh`, `run_vlm.sh` | CPU end-to-end |
| `build_notebook.py` → `hep_jets_walkthrough.ipynb` | jet images, FM tagging / mass / masked-particle reconstruction, embeddings, VLM answers next to each jet |

## Physics of the generator (toy, but self-consistent)
* Each event holds 2 jets of the same process and shares one pileup level (μ ∈ {20, 40, 60, 80}).
* A parent with momentum P and mass m splits into daughters with momentum fractions z and 1−z. Their
  separation ΔR follows from m² ≈ m₂²/(1−z) + z(1−z)P²ΔR², which handles a massive daughter such as t → b W.
* QCD jets are a hard core plus a soft, collinear emission with a falling mass spectrum.
* Each prong becomes Poisson(3 + pT/35) particles with Dirichlet pT sharing. Soft pileup is spread over the
  R = 0.8 disc.
* Every jet-level number is computed from the stored constituents: pt, eta, mass from the summed four-vectors,
  n_constituents, and tau21/tau32 from N-subjettiness with pT-weighted k-means axes. A model given only the
  constituents can therefore in principle recover all of them.
* Median jet mass (30k jets): QCD 52 GeV (falling), W 90 GeV (the peak is pulled up by pileup), top 175 GeV.
  Median tau21: W 0.10 vs QCD 0.60. Median tau32: top 0.12 vs W 0.83.

## Commands
```bash
# activate an environment with torch + sciglot; set HF_HOME if allenai/OLMo-1B-0724-hf is cached elsewhere
cd examples/hep_jets
export SCIGLOT_DEVICE=cpu OMP_NUM_THREADS=16
python make_jets.py --n 30000 --out data
sciglot ingest --adapter files --config ingest.yaml           # -> runs/store (24k / 3.0k / 3.1k jets)
sciglot pretrain --config pretrain.yaml                       # -> runs/fm/{ckpt_best.pt, eval_test.json}
sciglot eval-fm --ckpt runs/fm/ckpt_best.pt --store runs/store --preset with_pileup --targets targets.yaml
python baseline.py runs/store
sciglot train-vlm --config vlm.yaml                           # align, 200 steps
sciglot eval-vlm  --config vlm.yaml --ckpt runs/vlm_align/final --regime constituents --n-rows 5
sciglot grpo      --config vlm.yaml out=runs/vlm_grpo train.init_from=runs/vlm_align/final grpo.steps=3
# or simply: ./run_all.sh
```
All config paths are relative to the current directory, so run the commands from this directory.

## Results (CPU login node, 16 threads, test split = 3,080 jets)

| `constituents_only` (FM sees only the 64 particles) | sciglot FM (0.8M params, 1500 steps) | baseline |
|---|---|---|
| jet_class accuracy | **0.982** | majority 0.384; GBDT on all 6 jet scalars* 0.978 |
| jet mass MAE [GeV] | **4.23** (median rel 3.4%) | train mean 41.2; GBDT on the other 5 scalars 8.06 |
| jet pT, median rel. error | 0.018 | |
| tau21 MAE | 0.078 | |
| pileup_bin accuracy (4 classes) | 0.670 | majority ~0.25 |

\* The GBDT is given the engineered substructure variables (mass, tau21, tau32) directly. The FM has to infer
all of them from the raw constituents, and the truth label (`role: target`) is never an input.

`with_kinematics` (pt and eta also shown) gives the same accuracy (0.982) and mass MAE (4.29). Do not read its
`pt/rel` = 0.207: pt is an input under that preset, and the reported value is an artefact explained under
caveats below.

VLM smoke test (OLMo-1B, fp32, CPU of an Aurora compute node, 16 threads; quality was not the goal):
* align: 200 steps at batch 4. LM loss fell from 3.79 to 0.53 (0.75 s/step); the whole command, including model
  load and eval, took 239 s.
* `eval-vlm` on 5 test jets × 6 tasks, 17 s. Parse rate 1.0 on every task. jet_class accuracy 0.40,
  pileup 0.60, boost variant accuracy 1.0, mass MAE 38 GeV. Align trains only the projector, so the answers
  are template-perfect but mostly guesses.
* `grpo`: 3 steps, group 2 × 2 prompts, LoRA r=8 (6.03M trainable), 23 s. Reward went 0.70 → 0.20 → 0.20,
  format 1.0 at every step, KL ≤ 0.01.

Wall times on a quiet node: generate 30k jets about 25–60 s, ingest 5 s, pretrain 164 s of training plus
startup. Each Python start-up was 2 s on a quiet filesystem and up to 2–3 min when Lustre was congested.

## VLM on one GPU node (Aurora: 12 tiles, about 4 min per stage)
The CPU settings in `vlm.yaml` are a smoke test. For answers worth reading, run align and then SFT on a GPU node
(this is what `hep_jets_walkthrough.ipynb` uses when present):
```bash
O="llm.dtype=bfloat16 train.batch=16 train.steps=1000 train.warmup=50 train.save_every=500 eval.n_rows=200 eval.max_new_tokens=40"
CMD="cd $PWD && sciglot train-vlm --config vlm.yaml out=runs/vlm_align_gpu train.lr=1.0e-3 $O && \
     sciglot train-vlm --config vlm.yaml out=runs/vlm_sft_gpu train.stage=sft train.init_from=runs/vlm_align_gpu/final train.lr=2.0e-4 $O"
qsub -A <project> -q <queue> -v CMD="$CMD",SCIGLOT_ENV=<env.sh> ../../jobs/aurora.pbs
```

Results (Aurora, 1 node, OLMo-1B bf16, 192 prompts per step; `constituents` regime; 200 test jets; numbers
parsed from the generated answers):

| metric | align (projector only) | SFT (+ LoRA r=8) | FM head, for reference |
|---|---|---|---|
| jet class accuracy | 0.995 | 0.990 | 0.982 |
| jet mass MAE [GeV] | 3.8 | **3.1** | 4.2 |
| prongs accuracy | 0.985 | 0.990 | |
| boost variant accuracy / pT rel. error | 0.970 / 0.025 | 0.985 / 0.013 | |
| pileup accuracy (4 levels) | 0.645 | 0.660 | 0.670 |
| tau21 / tau32 MAE | 0.074 / 0.095 | 0.072 / 0.096 | 0.078 / – |

Parse rate is 1.0 for every task. Each stage takes about 2–2.5 min of training plus about 1.5 min of model loading
and evaluation.

## Larger LMs and reasoning (Gemma 4 12B-it)
Results and the comparison with OLMo-1B and Gemma 4 E2B/E4B are in [docs/LM_BACKBONES.md](../../docs/LM_BACKBONES.md).
The steps, on one node each (transformers ≥ 5):
```bash
# 1. bridge: projector + LoRA in one stage (projector-only align collapses on 12B-it), 2,000 steps, ~70 min
CMD="cd $PWD && sciglot train-vlm --config vlm_gemma4_12b_it.yaml"
qsub -A <project> -q <queue> -l walltime=02:00:00 -v CMD="$CMD",SCIGLOT_ENV=<env.sh> ../../jobs/aurora.pbs
# 2. teacher answers: 12B-it gets the true jet facts in words and answers 5 question families step by step (~10 min)
qsub -A <project> -q <queue> -v TEACHER=google/gemma-4-12B-it,SCIGLOT_ENV=<env.sh> run_rationales.pbs
# 3. reasoning SFT: template tasks + teacher answers (qa_files), jet tokens instead of facts, 1,000 steps, ~55 min
CMD="cd $PWD && sciglot train-vlm --config vlm_gemma4_12b_it_reason.yaml"
qsub -A <project> -q <queue> -l walltime=01:30:00 -v CMD="$CMD",SCIGLOT_ENV=<env.sh> ../../jobs/aurora.pbs
# 4. trained and held-out question families, answered step by step
qsub -A <project> -q <queue> -v RUNS="vlm_joint_gemma4_12b_it:google/gemma-4-12B-it vlm_joint_gemma4_12b_it_reason:google/gemma-4-12B-it",\
EVAL_ARGS="--tasks tasks_transfer_reason.yaml --max-new-tokens 768 --tag reason",SCIGLOT_ENV=<env.sh> run_eval_transfer.pbs
```
`probe_lm_text.py` (`run_probe_text.pbs`) scores an LM given the facts in words, without any bridge: the ceiling for
a bridged model on each question.

## Caveats
* (Fixed in core after these runs) `FoundationModel.predict` now passes shown features through unchanged, so
  shown-feature scores (e.g. `pt/rel` under `with_kinematics`, 0.207 above) are no longer artefacts — they become
  exact. Read inference skill from targets the preset hides.
* (Fixed in core) `eval-fm --targets` also accepts a pretrain config (reads its `eval.targets`).
