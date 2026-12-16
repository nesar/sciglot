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

| hep_jets (`constituents`) | OLMo-1B | Gemma 4 E2B | Gemma 4 E4B | Gemma 4 E2B-it |
|---|---|---|---|---|
| jet class accuracy | 0.990 | 0.985 | 0.990 | 0.985 |
| jet mass MAE [GeV] | 3.07 | 3.28 | 3.38 | 3.57 |
| prongs accuracy | 0.990 | 0.990 | 0.990 | 0.995 |
| pT relative error | 0.014 | 0.018 | 0.015 | 0.017 |
| pileup accuracy (4 levels) | 0.680 | 0.675 | 0.655 | 0.660 |
| tau21 / tau32 MAE | 0.068 / 0.093 | 0.080 / 0.097 | 0.075 / 0.089 | 0.083 / 0.096 |
| training time per 1,000 steps, align / SFT (12 tiles) | 103 / 129 s | 407 / 469 s | 645 / 720 s | 401 / 460 s |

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

## Conclusions

1. For the template tasks of the examples, the LM does not matter: OLMo-1B is 4–7× cheaper per step than Gemma 4
   E2B/E4B for the same scores.
2. A bigger LM pays off only for questions that need knowledge or reasoning, and only if training keeps the LM's
   reasoning: template SFT removes it. Next steps: start from an `-it` model; train answers that first state what the
   encoder sees and then reason ("The jet mass is 86 GeV; the W mass is 80.4 GeV, so it is heavier. Answer: yes"),
   or use GRPO with verifiable rewards on such questions with a thinking budget; keep some question types out of
   training to measure transfer.
3. Size: the reasoning probe gives the ceiling per LM before any bridging, at a few minutes per model; on these
   questions 12B-it is the first clear step up. Gemma 4 31B (62 GB in bf16) does not fit one 64 GB tile for training
   and needs FSDP or tensor parallelism, which sciglot does not have yet.
