# lightcurves: variable-star / transient classification with scifm (two-band time series)

This is the second dataset that uses only the public API, after `hep_jets`. The data are synthetic two-band
light curves on a fixed grid of 200 samples (100 days, dt = 0.5 d), in four classes: constant, pulsator,
eclipsing binary and flare/transient. The curves have observing gaps (NaN) and magnitude-dependent noise.

| file | what |
|---|---|
| `make_lightcurves.py` | seeded generator. Writes `data/dmag.npy`, `data/color.npy` (N, 200) and `data/catalog.parquet` |
| `schema.yaml` | `lc` (sequence, r-band Δmag), `color` (sequence, g−r), `props` (scalars: period, amplitude, mean_mag, log_snr), `cls` (categorical, `role: both`), `extra` (scalars snr and noise, `role: aux`, so they are text facts only and never shown to the model) |
| `ingest.yaml` | generic `files` adapter with a `random` split (16.0k / 2.0k / 2.0k) |
| `pretrain.yaml` | d_model 128, 4 layers, 1500 steps. Evaluates under `lightcurve_only` and `lc_color` |
| `tasks.yaml` | class (labels), period (`{period:.2f}`, rel reward), amplitude, `amp_level` (`derive: bins`), `variability` (3 conditional variants: constant / periodic with a period / aperiodic), brightness, snr (from the aux modality) |
| `vlm.yaml` | `fm` lane → MLP projector (45 tokens) → Qwen3-0.6B. Regimes: lc only, lc + colour, lc + mean mag, describe |
| `baseline.py` | majority class; GBDT on 12 light-curve summary features plus periodogram peak; least-squares periodogram period |

Generator details:
* Pulsators use a fundamental plus 2 harmonics and are bluer when brighter.
* Eclipsing binaries have Gaussian primary and secondary eclipses, and their colour changes with the companion's
  temperature contrast.
* Flares have a fast rise and exponential decay and turn strongly blue.
* `period` is NaN for non-periodic classes, so period tasks and metrics skip those records automatically.
* NaN fraction: 16% in `lc`, 24% in `color`.

Two choices in the generator work around current limits of the core (see "rough edges" below):
* The light curve is stored as Δmag (magnitude minus mean magnitude), with `mean_mag` kept as a scalar.
* The SNR is fed to the model as `log_snr`.

## Commands
```bash
source /lus/flare/projects/AuroraGPT/nesar/Projects/GM_hackathon/FMs/fm_env.sh default
cd examples/lightcurves
export SCIFM_DEVICE=cpu OMP_NUM_THREADS=16
python make_lightcurves.py --n 20000 --out data
scifm ingest --adapter files --config ingest.yaml
scifm pretrain --config pretrain.yaml                 # add: out=runs/fm_4k train.steps=4000 for the longer run
python baseline.py runs/store
./run_vlm.sh                                          # align (200 steps) -> eval-vlm (5 rows) -> grpo (3 steps)
# or simply: ./run_all.sh
```

## Results (CPU login node, 16 threads, test split = 1,978 light curves; preset `lightcurve_only`)

| metric | FM 1500 steps (107 s) | FM 4000 steps (~5 min) | baselines |
|---|---|---|---|
| var_class accuracy | 0.949 | 0.948 | majority 0.290; GBDT on LC features 0.971 |
| period MAE [d] (periodic sources only) | 2.26 | 1.95 | periodogram peak 3.32; with EB 2× alias fixed by the GBDT class 1.04 |
| period median relative error | 0.158 | 0.129 | periodogram 0.0075; with EB 2× 0.0022 |
| amplitude MAE [mag] | 0.068 | 0.057 | |

What the numbers say:
* The FM matches a hand-engineered feature classifier to within about 2 points of accuracy.
* On period, a dedicated periodogram is far better than a small masked model trained for a few minutes. That is
  expected: it is an exact algorithm for exactly this signal.
* Adding the colour curve (`lc_color` preset) did not change class accuracy (0.949). The class is already
  visible in the r-band shape for these toy classes.

VLM smoke test (Qwen3-0.6B fp32, CPU):
* align: 200 steps at batch 4, loss 3.74 → 0.36, 190 s (0.95 s/step).
* `eval-vlm` on 5 test rows × 6 tasks, 17 s. Parse rate 1.0 for amp_level, variability, snr and period;
  0.8 for amplitude; 0.2 for var_class. For var_class the LM invents class names such as "pulsating eclipsing
  binary" or "regular variable", which the label parser correctly rejects. amp_level accuracy 0.6, variability
  variant accuracy 0.8.
* `grpo`: 3 steps, group 2 × 2 prompts, 29 s. Rewards 0.58 / 0.21 / 0.37, KL ≈ 1e-5. This shows the RL path runs.

## Caveats
* (Fixed in core) the `random` split used to draw the same stream as a generator seeded with the same integer,
  which correlated split and class; the split stream is now salted. Numbers above were obtained before that fix with
  seed 2024, so a re-run gives a different (equally random) split.
* (Fixed in core) features a preset shows now pass through `predict` unchanged, so scoring them under a preset that
  shows them is trivially exact rather than meaningless.
* The template "This source is a {var_class}." reads "a eclipsing binary". This is cosmetic: the parser does
  not care.
