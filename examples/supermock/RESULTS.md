# SuperMock results with sciglot (2026-10-16, Aurora, 1 node = 12 tiles per stage)

Held-out sky (RA wedge 0 = test for the FM; VLM evaluated on the val wedge); noiseless mock photometry/SEDs.

## Foundation model (`sciglot pretrain`, 8000 steps, 26 min incl. data loading; d=384, 8 layers, 168 tokens incl. cutout)

Test split, reconstruction heads, physical units:

| shown | photo-z NMAD | outliers | log M* MAE | log sSFR MAE | log M_halo MAE | central acc | SFH RMSE | MAH RMSE |
|---|---|---|---|---|---|---|---|---|
| SED + photometry | 0.0046 | 0.000 | 0.029 | 0.110 | 0.151 | 0.872 | 0.50 | 0.18 |
| g/r/i cutout only | 0.0210 | 0.003 | 0.139 | 0.226 | 0.231 | 0.716 | 0.78 | 0.26 |

(The pre-package GalaxyFM, spectra only: 0.0040 / 0.026 / 0.100 / 0.145 / 0.88 — the joint model shares capacity
with the image and matches it within ~10 %.)

## Language model (OLMo-1B + FM lane + SigLIP2 lane), answers parsed from generated text

Stage 1 — align (projectors + lane markers, 2000 steps × 16/rank × 12 ranks, 37 min incl. eval), 200 val galaxies per regime:

| regime (shown) | z NMAD | log M* MAE | log sSFR MAE | SF state acc | central acc | morph class acc | B/T MAE | g−r MAE | parse rate |
|---|---|---|---|---|---|---|---|---|---|
| SED + photometry | 0.0074 | 0.038 | 0.167 | 0.945 | 0.865 | – | – | – | 1.00 |
| cutout only | 0.0234 | 0.170 | 0.264 | 0.900 | 0.665 | 0.935 | 0.042 | 0.022 | 1.00 |
| SED + phot + cutout | 0.0075 | 0.058 | 0.159 | 0.950 | 0.835 | 0.920 | 0.046 | 0.029 | 1.00 |

(PRISM stage 1 on the same task family, spectra lane: z NMAD 0.028, log M* 0.22 — the projector output normalisation
and EOS-terminated answers are the main differences.)

Stage 2 — SFT (init from align; + LoRA r=16 on the LM, lr 2e-4, 800 steps × 16/rank × 12 ranks, ~20 min), same
200 val galaxies per regime:

| regime (shown) | z NMAD | log M* MAE | log sSFR MAE | SF state acc | central acc | morph class acc | B/T MAE | g−r MAE | parse rate |
|---|---|---|---|---|---|---|---|---|---|
| SED + photometry | 0.0042 | 0.024 | 0.116 | 0.940 | 0.860 | – | – | – | 1.00 |
| cutout only | 0.0242 | 0.145 | 0.252 | 0.895 | 0.730 | 0.960 | 0.039 | 0.013 | 1.00 |
| SED + phot + cutout | 0.0044 | 0.031 | 0.126 | 0.945 | 0.835 | 0.935 | 0.042 | 0.018 | 0.995 |

Also in SFT eval (SED + photometry): log M_halo MAE 0.18, formation t50 lookback MAE 0.44 Gyr, peak-SF lookback 0.84 Gyr.
Answers parsed from generated text now match the FM's own regression heads (z 0.0046, M* 0.029 above).

Stage 3 — GRPO (init from SFT; 100 steps × 4 prompts × 8 samples per rank × 12 ranks, lr 5e-6, ~35 min;
reward = format + smooth accuracy). Training was stable (format 1.0, KL ≤ 1e-3, within-group reward std ~0.1), but
the eval is **neutral within noise** vs SFT (same 200 val galaxies/regime): SED+phot z NMAD 0.0045 (SFT 0.0042),
log M* 0.025 (0.024), log sSFR 0.113 (0.116), SF state 0.945 (0.940); cutout-only z 0.0230 (0.0242), r_e 0.183″
(0.196″); everything else ±5 %. Expected: the accuracy reward rewards the same point estimate SFT already
regresses, and 100 small steps is a short run. Where GRPO should pay off — not yet done:
* rewards SFT cannot express: calibrated intervals (interval score), physical-consistency checks across answers
  (sSFR = SFR − M*, central ⇒ M_host = M_halo), multi-quantity descriptions scored jointly;
* harder regimes (noisy photometry once survey-depth noise is added, cutout-only satellites);
* longer runs (≥ 1000 steps) and larger evals (≥ 2000 galaxies) to resolve < 5 % changes.

## Caveat: the high-redshift tail
Only ~1 % of galaxies have z > 0.65 (median z ≈ 0.16, 99th pct 0.64, max 1.6, in every split), so a 200-galaxy eval
essentially never contains one and the numbers above describe z < 0.65. The walkthrough's demo galaxy happens to be
in the tail (z = 1.13, log M* = 11.95): the VLM answers z = 0.85 from SED + photometry and saturates at "z = 1.9" from
the cutout. Before quoting VLM numbers at high z: evaluate in redshift bins (or `n_rows` ≥ 5000), and reweight /
oversample the tail in `regimes` or at ingest. The FM heads see the same imbalance.
