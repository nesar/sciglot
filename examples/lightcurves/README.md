# lightcurves: variable-star / transient classification with sciglot (two-band time series)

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
| `vlm.yaml` | `fm` lane → MLP projector (45 tokens) → OLMo-1B (`allenai/OLMo-1B-0724-hf`). Regimes: lc only, lc + colour, lc + mean mag, describe |
| `baseline.py` | majority class; GBDT on 12 light-curve summary features plus periodogram peak; least-squares periodogram period |
| `build_notebook.py` → `lightcurves_walkthrough.ipynb` | light curves per class (raw + folded), FM class / period / amplitude, gap inpainting in both bands, embeddings, VLM answers next to each light curve |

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
# activate an environment with torch + sciglot
cd examples/lightcurves
export SCIGLOT_DEVICE=cpu OMP_NUM_THREADS=16
python make_lightcurves.py --n 20000 --out data
sciglot ingest --adapter files --config ingest.yaml
sciglot pretrain --config pretrain.yaml                 # add: out=runs/fm_4k train.steps=4000 for the longer run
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

VLM smoke test (OLMo-1B fp32, CPU of an Aurora compute node, 16 threads):
* align: 200 steps at batch 4, loss 3.85 → 0.39, 277 s for the whole command (1.3 s/step).
* `eval-vlm` on 5 test rows × 6 tasks, 17 s. Parse rate 1.0 for every task, including var_class.
  var_class accuracy 0.0, amp_level accuracy 0.2, variability variant accuracy 1.0: align trains only the projector,
  so the answers are well formed but mostly guesses.
* `grpo`: 3 steps, group 2 × 2 prompts, 28 s. Rewards 0.48 / 0.20 / 0.80, KL ≤ 3e-4. This shows the RL path runs.

## VLM on one GPU node (Aurora: 12 tiles, about 4–5 min per stage)
The CPU settings in `vlm.yaml` are a smoke test. For answers worth reading, run align and then SFT on a GPU node
(this is what `lightcurves_walkthrough.ipynb` uses when present):
```bash
O="llm.dtype=bfloat16 train.batch=16 train.steps=1000 train.warmup=50 train.save_every=500 eval.n_rows=200 eval.max_new_tokens=40"
CMD="cd $PWD && sciglot train-vlm --config vlm.yaml out=runs/vlm_align_gpu train.lr=1.0e-3 $O && \
     sciglot train-vlm --config vlm.yaml out=runs/vlm_sft_gpu train.stage=sft train.init_from=runs/vlm_align_gpu/final train.lr=2.0e-4 $O"
qsub -A <project> -q <queue> -v CMD="$CMD",SCIGLOT_ENV=<env.sh> ../../jobs/aurora.pbs
```

Results (Aurora, 1 node, OLMo-1B bf16; `lc_only` regime; 200 test sources; numbers parsed from the answers):

| metric | align | SFT (+ LoRA r=8) | FM head (1500 steps), for reference |
|---|---|---|---|
| class accuracy | **0.955** | 0.945 | 0.949 |
| period MAE [d] / median rel. error | 1.99 / 0.123 | **1.80 / 0.096** | 2.26 / 0.158 |
| amplitude MAE [mag] | 0.084 | **0.067** | 0.068 |
| amplitude level accuracy | 0.935 | 0.930 | |
| variability variant accuracy | 0.960 | 0.965 | |
| SNR rel. error (aux fact, never shown to the FM) | 0.23 | 0.21 | |

Parse rate is 1.0 for every task after SFT; after align it is 0.995 for amplitude and SNR (one answer in 200 each).

## Caveats
* (Fixed in core) the `random` split used to draw the same stream as a generator seeded with the same integer,
  which correlated split and class; the split stream is now salted. Numbers above were obtained before that fix with
  seed 2024, so a re-run gives a different (equally random) split.
* (Fixed in core) features a preset shows now pass through `predict` unchanged, so scoring them under a preset that
  shows them is trivially exact rather than meaningless.
* The template "This source is a {var_class}." reads "a eclipsing binary". This is cosmetic: the parser does
  not care.
