# hep_jets: boosted-jet tagging with scifm (particle sets)

This example shows that scifm is not tied to galaxies. It uses only the public API and YAML configs, with
no custom adapter or plugin code. The data are synthetic boosted jets in three classes: QCD (1-prong),
W → qq (2-prong) and top → bW → bqq (3-prong). Each jet is stored as up to 64 pT-ordered constituents.

| file | what |
|---|---|
| `make_jets.py` | seeded generator. Writes `data/constituents.npy` (N, 64, 4) `[log_pt, d_eta, d_phi, log_e]`, NaN-padded, and `data/jets.parquet` (jet scalars, `pileup_bin`, `jet_class`, `event_id`, `run_id`) |
| `schema.yaml` | `parts` (set, `ordered`, `anchor_features: [d_eta, d_phi]`), `jet` (scalars), `event` (categorical pileup), `label` (categorical, `role: target`) and presets |
| `ingest.yaml` | generic `files` adapter with a `group` split on `event_id`. The two jets of an event never straddle splits (verified: 0 events) |
| `pretrain.yaml` | d_model 128, 4 layers, 1500 steps, batch 128. Evaluates under `constituents_only` and `with_kinematics` |
| `tasks.yaml` | `jet_class` (labels), `mass` (`{mass:.1f}`, rel reward), `prongs` (`derive: bins` from the truth class), `boost` (conditional variants on pT), `pileup` (labels), `substructure` (two numbers) |
| `vlm.yaml` | one `fm` lane → `resampler` (72 FM tokens → 16 LM tokens) → Qwen3-0.6B. Regimes use the presets |
| `baseline.py` | majority class plus sklearn HistGradientBoosting on the six jet scalars |
| `run_all.sh`, `run_vlm.sh` | CPU end-to-end |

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
source /lus/flare/projects/AuroraGPT/nesar/Projects/GM_hackathon/FMs/fm_env.sh default   # sets HF_HOME (Qwen3-0.6B cache)
cd examples/hep_jets
export SCIFM_DEVICE=cpu OMP_NUM_THREADS=16
python make_jets.py --n 30000 --out data
scifm ingest --adapter files --config ingest.yaml           # -> runs/store (24k / 3.0k / 3.1k jets)
scifm pretrain --config pretrain.yaml                       # -> runs/fm/{ckpt_best.pt, eval_test.json}
scifm eval-fm --ckpt runs/fm/ckpt_best.pt --store runs/store --preset with_pileup --targets targets.yaml
python baseline.py runs/store
scifm train-vlm --config vlm.yaml                           # align, 200 steps
scifm eval-vlm  --config vlm.yaml --ckpt runs/vlm_align/final --regime constituents --n-rows 5
scifm grpo      --config vlm.yaml out=runs/vlm_grpo train.init_from=runs/vlm_align/final grpo.steps=3
# or simply: ./run_all.sh
```
All config paths are relative to the current directory, so run the commands from this directory.

## Results (CPU login node, 16 threads, test split = 3,080 jets)

| `constituents_only` (FM sees only the 64 particles) | scifm FM (0.8M params, 1500 steps) | baseline |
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

VLM smoke test (Qwen3-0.6B, fp32, CPU; quality was not the goal):
* align: 200 steps at batch 4. LM loss fell from 4.30 to 0.42 in 141 s (0.7 s/step); the whole command,
  including model load and eval, took 162 s.
* `eval-vlm` on 5 test jets × 6 tasks, 25 s. Parse rate 1.0 on every task. jet_class accuracy 0.40,
  pileup 0.60, boost variant accuracy 1.0, mass MAE 56 GeV. Align trains only the projector, so the answers
  are template-perfect but mostly guesses.
* `grpo`: 3 steps, group 2 × 2 prompts, LoRA r=8 (5.05M trainable), 29 s. Reward went 0.35 → 0.35 → 0.40,
  format 0.75 → 1.0, KL ≈ 1e-3.

Wall times on a quiet node: generate 30k jets about 25–60 s, ingest 5 s, pretrain 164 s of training plus
startup. Each Python start-up was 2 s on a quiet filesystem and up to 2–3 min when Lustre was congested.

## Caveats
* `scifm.train.evaluate` also scores features that the preset shows. `FoundationModel.predict` returns head
  outputs at the visible tokens, and those outputs are never trained, so shown features come out wrong.
  Example: eta MAE is 1.09 when eta is shown and 0.083 when it is inferred. Only read targets that the preset
  hides.
* `eval-fm --targets` needs a file with a top-level `targets:` list (`targets.yaml`); it cannot read
  `pretrain.yaml`'s `eval:` block.
