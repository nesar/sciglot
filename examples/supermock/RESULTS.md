# SuperMock results with scifm (2026-10-16, Aurora, 1 node = 12 tiles per stage)

Held-out sky (RA wedge 0 = test for the FM; VLM evaluated on the val wedge); noiseless mock photometry/SEDs.

## Foundation model (`scifm pretrain`, 8000 steps, 26 min incl. data loading; d=384, 8 layers, 168 tokens incl. cutout)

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

Stage 2 — SFT (+ LoRA r=16): see below. Stage 3 — GRPO: see below.
