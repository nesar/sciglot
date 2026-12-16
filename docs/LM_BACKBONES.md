# Language-model backbones: OLMo-1B and Gemma 4

sciglot bridges its encoders into any Hugging Face causal LM. Two families are tested: AllenAI's OLMo-1B
(`allenai/OLMo-1B-0724-hf`, the default) and Google's Gemma 4 (`google/gemma-4-E2B`, `-E4B`, `-12B`, `-31B`, and their
`-it` instruction-tuned versions; Apache 2.0, ungated). Gemma 4 needs transformers ≥ 5; the code details are in
[DESIGN.md](DESIGN.md#language-bridge).

```yaml
llm: {model_id: google/gemma-4-E2B, dtype: bfloat16}                       # base model: default prompt
# instruction-tuned: its chat format, with the encoder tokens inside the user turn
llm: {model_id: google/gemma-4-E2B-it, dtype: bfloat16}
prompt: "<|turn>user\n{lanes}{question}<turn|>\n<|turn>model\n"
```

All numbers below are from Aurora (Intel Max 1550), December 2026, with the GPU recipe of each example's README
(align 1,000 steps at lr 1e-3, then SFT with LoRA 1,000 steps at lr 2e-4; 200 held-out records).

## 1. The examples' own tasks: a tie

After SFT, every backbone scores the same within noise (200 records: ±0.01–0.02 on accuracies).

| hep_jets (`constituents`) | OLMo-1B | Gemma 4 E2B | Gemma 4 E4B | Gemma 4 E2B-it | Gemma 4 12B-it ¹ |
|---|---|---|---|---|---|
| jet class accuracy | 0.990 | 0.985 | 0.990 | 0.985 | 0.995 |
| jet mass MAE [GeV] | 3.07 | 3.28 | 3.38 | 3.57 | 3.42 |
| prongs accuracy | 0.990 | 0.990 | 0.990 | 0.995 | 0.995 |
| pT relative error | 0.014 | 0.018 | 0.015 | 0.017 | 0.024 |
| pileup accuracy (4 levels) | 0.680 | 0.675 | 0.655 | 0.660 | 0.635 |
| tau21 / tau32 MAE | 0.068 / 0.093 | 0.080 / 0.097 | 0.075 / 0.089 | 0.083 / 0.096 | 0.094 / 0.093 |
| training time per 1,000 steps, align / SFT (12 tiles) | 103 / 129 s | 407 / 469 s | 645 / 720 s | 401 / 460 s | – / 2,050 s ² |

¹ One stage, projector and LoRA together, 2,000 steps (section 4); the two-stage recipe fails on 12B-it.
² Gradient checkpointing on.

| lightcurves (`lc_only`) | OLMo-1B | Gemma 4 E2B |
|---|---|---|
| class accuracy | 0.945 | 0.955 |
| period relative error | 0.096 | 0.112 |
| amplitude MAE | 0.067 | 0.077 |
| SNR relative error | 0.211 | 0.246 |

| colliderml_calo (`calo`, one tile) | OLMo-1B | Gemma 4 E2B |
|---|---|---|
| process accuracy (ttbar vs ggF) | 0.89 | 0.90 |
| total energy relative error | 0.096 | 0.094 |
| hit count relative error | 0.078 | 0.072 |
| activity accuracy | 0.84 | 0.86 |

Why: these answers restate quantities the encoder already estimates (the jet FM alone gets 0.982 class accuracy and
4.2 GeV mass MAE), so any LM that can copy a number into a template does as well. After align alone (projector only),
Gemma is weaker on numbers than OLMo (hep_jets mass MAE 5.5 vs 3.6 GeV); SFT closes the gap. The OLMo rerun on the
transformers-5 stack reproduced the published OLMo numbers (mass MAE 3.07 vs 3.10), so the stacks agree.

## 2. Questions never trained on: no transfer yet

`examples/hep_jets/tasks_transfer.yaml` asks seven held-out questions that need perception plus something only the LM
knows: is the jet heavier than a W boson, within 10 GeV of the Z, could it be a top quark, is pT above 0.5 TeV, the
mass in TeV, the prongs as a digit, the mass in other words (`eval_transfer.py`, `run_eval_transfer.pbs`).

* No bridged model beats the majority answer on the yes/no questions (majority accuracy 0.63–0.70). Template SFT
  trains the format in: OLMo replies in its training templates ("This is a top quark jet."), Gemma follows "Answer yes
  or no" but says "Yes" to almost everything. No model converts GeV to TeV.
* Gemma generalises the rephrased mass question (median relative error 0.025 vs 0.19 for OLMo).
* With room to reason (`tasks_transfer_reason.yaml`), the bridged E2B-it sometimes states the mass it reads from the
  jet tokens and reasons from it ("The jet mass is 172.0 GeV … heavier than the W boson. Answer: yes"; right in 92% of
  the W answers it finishes), but it finishes only 3–52% of the time depending on the question.

## 3. What the LMs themselves know (text-only probe)

`probe_lm_text.py` gives an LM the true jet facts in words ("A jet has an invariant mass of 86.1 GeV. Is it heavier
than a W boson?") and scores it with the same parser: an upper limit for any bridged model on that LM.

Answer at once ("Answer with only yes or no"; 300 jets, accuracy):

| question | majority | OLMo-1B | E2B | E2B-it | E4B | E4B-it | 12B-it |
|---|---|---|---|---|---|---|---|
| heavier than W | 0.68 | 0.32 | 0.32 | 0.32 | 0.32 | 0.68 | 0.73 |
| within 10 GeV of Z | 0.65 | 0.65 | 0.65 | 0.68 | 0.65 | 0.69 | 0.36 |
| could be a top quark | 0.73 | 0.19 | 0.73 | 0.70 | 0.73 | 0.73 | 0.78 |
| pT above 0.5 TeV | 0.60 | 0.60 | 0.61 | 0.92 | 0.60 | 0.63 | 0.65 |
| mass in TeV (median rel. error) | – | 999 | 99 | 999 | 999 | 0.0003 | 0.0003 |

Mostly constant answers: forced to answer at once, models up to 12B do not use the numbers.

Think step by step, then "Answer: yes/no" (`--reason`, 1,024 new tokens; 60 jets, accuracy):

| question | majority | E2B-it | E4B-it | 12B-it |
|---|---|---|---|---|
| heavier than W | 0.67 | 1.00 | 1.00 | 1.00 |
| within 10 GeV of Z | 0.73 | 1.00 | 1.00 | 1.00 |
| could be a top quark (needs m_top ≈ 172 GeV, 3 prongs) | 0.67 | 0.53 | 0.67 | **0.88** |
| pT above 0.5 TeV | 0.58 | 1.00 | 1.00 | 1.00 |
| mass in TeV (median rel. error) | – | 0.0003 | 0.0003 | 0.0003 |

With reasoning, even E2B-it solves comparisons and unit conversion; physics knowledge (the top-quark question)
improves with size.

## 4. Gemma 4 12B-it: bridging, then teacher answers

### Bridging: train the projector and LoRA together

The two-stage recipe fails on 12B-it. Projector-only alignment stalls (loss 6.4 → 7.5 during warmup at lr 1e-3, then
about 3.6 after 1,000 steps; at lr 1e-4 no progress in 240 steps), while E2B-it reaches 0.3 within 200 steps. The
projector collapses to a constant prompt. Across jets its output tokens vary by 0.8% of their size, against 64% for a
fresh projector and 15% after E2B-it alignment. LoRA SFT on top then answers "This is a QCD jet. The jet mass is
179.1 GeV." for all 200 held-out jets (class accuracy 0.42, mass MAE 84 GeV). The cause is not the plumbing: 12B-it reacts
to the lane tokens (replacing them with zeros moves the logits by up to 20).

Fix: one stage, a fresh projector and LoRA trained together (`stage: sft` with no `init_from`, both at lr 2e-4,
`vlm_gemma4_12b_it.yaml`). LoRA takes on the answer format, so the projector can carry the jet. After 2,000 steps
12B-it matches the small LMs on the template tasks (table in section 1), at about 16× OLMo's cost per step. When
bringing up a new LM, check that answers change from record to record before trusting a run.

### Teacher answers: reasoning from the jet tokens

Recipe (`make_rationales.py`, `vlm_gemma4_12b_it_reason.yaml`):
1. 12B-it gets the true facts of 1,600 training jets in words and answers five question families step by step:
   heavier than W, within 10 GeV of Z, pT above 0.5 TeV, mass in TeV, more than one prong.
2. Correct answers that state the needed value are kept: 7,997 of 8,000; median length 225 characters.
3. The bridged model (from the one-stage run) is trained on them for 1,000 steps, 30% of the mix, with jet tokens
   instead of the facts. The template tasks stay in the mix (3.2 s/step).

The teacher answers barely change the template tasks: class 0.995, mass MAE 3.33 GeV, prongs 0.995, pT relative
error 0.019, pileup 0.65.

Answering step by step (60 test jets, `tasks_transfer_reason.yaml`, 768 new tokens). Accuracy is over all 60 jets,
with answers that do not finish counted as wrong. The teacher reads the true facts in words.

| question | trained | majority | teacher | 12B-it, template SFT | 12B-it + teacher answers |
|---|---|---|---|---|---|
| heavier than W | yes | 0.75 | 1.00 | 0.00 ³ | **1.00** |
| within 10 GeV of Z | yes | 0.62 | 1.00 | 0.00 | **0.95** |
| pT above 0.5 TeV | yes | 0.67 | 0.98 | 0.00 | **0.97** |
| more than one prong | yes | 0.68 | 1.00 | 0.00 | **0.98** |
| mass in TeV (median rel. error) | yes | – | 0.0003 | – | **0.019** |
| could be a top quark | no | 0.68 | 0.93 | 0.00 | 0.63 |
| could be a W decay | no | 0.63 | 0.78 | 0.00 | 0.63 |
| heavier than the Higgs | no | 0.68 | 1.00 | 0.00 | 0.57 |
| prongs as a digit | no | 0.37 | 1.00 | 0.00 | 0.00 (template reply) |
| mass in other words | no | – | 0.0003 | – | answers in TeV (finishes 38%) |
| mass in MeV | no | – | 0.0003 | – | answers in TeV (finishes 58%) |
| pT in TeV | no | – | 0.0005 | – | converts the mass instead |

³ Never finishes: it replies with a training template ("It has one hard prong.", "The jet mass is 69.1 GeV.").

On the trained question types, the bridged model answers new jets almost as well as the teacher that reads the true
values. It states what it reads from the jet tokens and reasons from it in the teacher's words: "The measured
invariant mass of the jet is 33.1 GeV. A W boson has a known mass of approximately 80.4 GeV. Since 33.1 GeV is
significantly less than 80.4 GeV, the jet is not heavier than a W boson. Answer: no".

On held-out types, perception carries over but question-following does not. Whatever it is asked, it states the jet
mass (median error about 2%) and then answers the nearest trained question instead:
* the Higgs, top-quark and W-decay questions get the W-boson comparison ("A W boson has a known mass of approximately
  80.4 GeV …");
* MeV, pT in TeV and "how heavy" get the GeV-to-TeV mass conversion.

The facts it states would be enough: deciding "heavier than the Higgs" from the mass in its own answers is right for
60/60 jets, against 0.57 for the answers it gives. Five question families, about seven passes over 8,000 answers,
taught it five answer patterns rather than how to use what it sees.

## Conclusions

1. For the template tasks of the examples, the LM does not matter: OLMo-1B is 4–7× cheaper per step than Gemma 4
   E2B/E4B (16× cheaper than 12B-it) for the same scores.
2. Template SFT removes an LM's reasoning: after it, no backbone answers held-out questions better than the majority
   answer, and 12B-it no longer even finishes a step-by-step answer.
3. Teacher answers keep the reasoning and connect it to the encoder: bridged 12B-it reasons from the jet tokens at
   0.95–1.00 on the trained question types (the teacher with the true facts: 0.98–1.00), with no loss on the template
   tasks.
4. Transfer to new question types needs variety, not size: with five question families, 12B-it reads the jet
   correctly but answers the nearest trained question. Next steps:
   * many question families and phrasings: teacher-generated questions, other particles and units, comparisons
     between quantities;
   * fewer passes over each answer;
   * a two-step pipeline: the bridged model states the facts and the unbridged LM reasons from them, which would
     answer the Higgs question for 60/60 jets;
   * GRPO with verifiable rewards on held-out families.
5. Bring-up check for a new or larger LM: projector-only alignment can collapse silently. Look at whether answers
   vary across records, or use one-stage training.
6. Size: the text probe gives each LM's ceiling in minutes; 12B-it is the first clear step up in physics knowledge
   (top quark 0.88 vs 0.53 for E2B-it). Gemma 4 31B (62 GB in bf16) does not fit one 64 GB tile for training and
   needs FSDP or tensor parallelism, which sciglot does not have yet.
