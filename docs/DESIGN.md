# Design notes

## Principles
* **Schema first.** A dataset is a set of typed modalities; the model, data loading, masking, evaluation and text all
  derive from the schema. Nothing in the core knows about galaxies, jets or stars.
* **Missing is explicit.** NaN (float) / -1 (categorical) everywhere. Tokens embed `[values, validity]`; tokens with
  nothing observed are hidden; losses use only observed entries. Truncation, gaps, padding and "not shown" are the same
  mechanism.
* **Conditions are presets.** The questions you will ask at inference ("properties from photometry only") are named
  presets, practised during pre-training (`masking.presets`) and used for evaluation and for VLM regimes.
* **One template, four uses.** A task's answer template generates training text, parses generations, defines
  metrics, and defines GRPO rewards — they cannot drift apart.
* **Portable HPC.** Rank discovery for torchrun / PALS / PMI / OpenMPI / SLURM; device xpu > cuda > mps > cpu.
  No site paths in code.

## Foundation model
Masked multimodal modelling (BERT/MAE-style, as in AION-1) with per-type tokenizers into one sequence:
modality + position embeddings (positions omitted for unordered sets), a pre-norm transformer encoder, per-modality
heads (MSE for continuous types, cross-entropy for categorical). Masking curriculum per example:
preset (prob `preset_prob`, weighted) → hide everything not shown; else modality dropout + random token masking.
`role: target` modalities are always hidden (pure inference targets); `role: input` are never losses.

## Language bridge
Mid-fusion: lane tokens (all FM hidden states, or a resampler's K queries for long token sets; or a vision
tower's patch tokens) → projector → LM embedding space, framed by learned per-lane start/end vectors, followed by
`Question: … Answer:`. A lane is omitted for samples that do not show it. Answers end with EOS so generation stops.
Projectors end in a LayerNorm with a learned gain initialised to the LM's token-embedding RMS, so projected tokens
start at the scale the LM expects (without it, alignment at lr ~1e-3 diverged to NaN in bf16 within 50 steps on
OLMo-1B); updates with non-finite (all-reduced) gradients are skipped and logged. Generation groups samples by length and never pads (left padding + fully-masked rows can produce NaN attention on
some backends). Training sequences are right-padded to a multiple of 64 (`pad_to_multiple`): arbitrary
lengths triggered a deterministic GPU page fault in LoRA SFT on Intel XPU. LoRA is built in (nn.Linear and GPT-2-style Conv1D) and wraps only the LM's text decoder; only projectors, markers
and LoRA are saved.

LM backbones tested: OLMo-1B (`allenai/OLMo-1B-0724-hf`, transformers ≥ 4.45) and Gemma 4
(`google/gemma-4-E2B` …, transformers ≥ 5). Gemma 4 needs three things that are generic in the code:
* Its checkpoints load as the multimodal class (`Gemma4ForConditionalGeneration`, image and audio towers included);
  the text decoder is found as `model.language_model`.
* It multiplies token embeddings by √d inside the lookup, so the projector gain starts at the RMS of the *scaled*
  embeddings (the module's `embed_scale`), not of the raw weight.
* E2B/E4B add per-layer token embeddings looked up from token ids. Called with `inputs_embeds` alone, the LM would
  try to recover the ids by comparing against the whole vocabulary (fails for lane tokens, and costs B·L·V·d memory),
  so sciglot passes `per_layer_inputs` with the pad token at lane positions, as Gemma does for its own image tokens.

A BOS token the tokenizer adds is kept at position 0, ahead of the lanes (Gemma's tokenizer adds `<bos>`; OLMo's adds
none, so nothing changes for it). Gemma 4 12B loads as `Gemma4UnifiedForConditionalGeneration` (no vision or audio
tower, no per-layer embeddings); its bidirectional attention applies only to its own image tokens, so lane tokens
see a causal mask like text.

Training recipe. The default is two stages: `align` (projector and markers only, lr ~1e-3), then `sft` (+ LoRA).
That fails on Gemma 4 12B-it: projector-only alignment cannot steer the large instruction-tuned model to the answer
format, and the projector collapses to a constant prompt (lane tokens vary 0.8% from record to record, against 64%
for a fresh projector and 15% after E2B-it alignment). SFT on top then answers the most common class and value for
every record. `stage: sft` without `init_from` trains a fresh projector and LoRA together from step 1 (`proj_lr`
sets a separate projector learning rate). LoRA then takes on the answer format, and the projector stays
informative. When bringing up a new LM, check that answers vary from record to record after the first stage.
`grad_ckpt: true` recomputes LM activations in backward (needed for 12B LoRA SFT on one 64 GB tile).

Fixed question/answer records (`qa_files`) join the generated tasks as an extra task per file: one JSON line per
record, `{"row", "question", "answer"}`, used for teacher-written answers (e.g. step-by-step reasoning). Only rows in
the split are used, and a regime whose tasks have no rows in the split is dropped (val/test).

## GRPO
G samples per prompt, group-normalised advantages, per-token KL to the reference policy (k3 estimator), one on-policy
update per batch. The reference is the starting checkpoint's trainable tensors swapped in, so no second LM copy is
held. Policy and reference passes run in eval mode (no dropout), so KL = 0 at the start. Rewards: `format` +
smooth `accuracy` (exponential in the error beyond the template's rounding precision; 1/0 for labels and variants);
register more (interval scores for calibrated uncertainty, physical-consistency checks).

## Known limitations / next steps
* In-memory training data per rank (fast up to ~10⁷ records); the memory-mapped path works but is not prefetching.
  A streaming, prefetching loader is the next piece for 10⁸+ records.
* No observational-noise model in the core: add noise as an augmentation hook or in the adapter.
* Single-LM-per-run; tensor/pipeline parallelism for large LMs is out of scope (use DDP + LoRA while the bf16
  weights fit one device: about 12B parameters on a 64 GB Intel Max tile).
* The vision lane uses HF `AutoModel` towers with simple resize + mean/std preprocessing.
* Interval / uncertainty answers: supported by templates (`{z_lo:.3f}`–`{z_hi:.3f}`) but no interval reward ships yet.
