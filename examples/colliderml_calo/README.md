# ColliderML calorimeter events with an external foundation model

This example connects a calorimeter-hit foundation model trained outside sciglot, the Transformer backbone of
[ssl_hep_np](https://eicweb.phy.anl.gov/gm-foundation/ssl_hep_np) (Aurora port: `ssl_henp_aurora`, same package
name), to a language model. It is the first example whose encoder is not sciglot's own FM. sciglot needs one small
addition for it, the `embedding` lane (`sciglot/vlm/model.py`): tokens that another model computed and stored are
passed to the projector unchanged.

```
ColliderML event (10k-80k hits: E, x, y, z, detector)
  -> ssl_hep_np backbone (frozen; pretrained with Point-MAE or SimCLR)      per-hit features (256) + event vector h
  -> calo_tokens.encode: 1 event token + 63 region tokens (FPS centres, every hit joins its nearest centre)
  -> ArrayStore `tokens` [64, 261]  (embed.py, once)
  -> embedding lane -> MLP projector -> Qwen3-0.6B (align -> SFT with LoRA -> GRPO)
```

Why precompute: an event has tens of thousands of hits, and the backbone needs a GPU; computing the 64 tokens once
makes every LM step cheap and lets the LM run in any environment that has sciglot alone. `deploy.py` runs the same
encoder online for a new event.

## Files
| file | what it does |
|---|---|
| `calo_tokens.py` | backbone loading, event -> 64 tokens, and the facts the questions use (n_hits, E_total, ECAL / barrel energy fractions) |
| `embed.py` | `encode` (mpiexec, one rank per GPU tile) writes shards; `build` writes the sciglot store `runs/store` |
| `schema.yaml`, `tasks.yaml`, `vlm.yaml` | store layout, question templates (process, n_hits, energy, ECAL / barrel fractions, activity), LM settings |
| `deploy.py` | `CaloAssistant(ssl_ckpt, vlm_ckpt).ask(hits, question)` |
| `run_aurora.sh` | the whole example on one Aurora node (PBS job): tokens, store, align, SFT, GRPO, evaluations, notebooks |
| `colliderml_calo_training.ipynb` | data, the pretrained backbone (loss curve, linear probes of its event vector), the 64 tokens of one event, the training curves of align / SFT / GRPO, and the evaluation of each stage |
| `colliderml_calo_deployment.ipynb` | `CaloAssistant` on raw test events: every question for one event, accuracy and time per event over many events, questions outside the templates |
| `build_notebook.py` | writes the two notebooks |

## Run (Aurora)
The environment is the one of `ssl_henp_aurora` (`scripts/aurora_env.sh`): it has ssl_hep_np, sciglot, and the
torch of the ALCF frameworks module, and sets `HF_HOME` to the folder that holds Qwen3-0.6B (compute nodes are
offline).
```bash
# 0. the backbone: pretrain with ssl_henp_aurora (its docs/aurora.md) -> runs/masked_particle/<run_id>/last.ckpt
# 1-3. tokens + store, align -> SFT -> GRPO with evaluations, both notebooks executed (about 30 min on one node)
qsub -A <project> -q <queue> -v SSL_CKPT=<ssl_henp_aurora>/runs/masked_particle/<run_id>/last.ckpt run_aurora.sh
# the same on a few hundred events and a few steps, into runs/smoke/ (debug queue, about 10 min)
qsub -A <project> -q debug -v SMOKE=1,RUNS=runs/smoke,SSL_CKPT=<...>/last.ckpt run_aurora.sh
# ask about one test event
python deploy.py --ssl-ckpt <...>/last.ckpt --vlm-ckpt runs/vlm_grpo/final --event 0 "Which physics process produced this collision event?"
```
`embed.py encode` splits the events over the processes that `mpiexec` starts. Aurora's `mpiexec` does not export the
number of processes, so `embed.py` takes it from `WORLD_SIZE` or, if that is unset, from `PALS_LOCAL_SIZE` times the
nodes of the job.

## Results (Aurora, one node)
Backbone: Point-MAE from `ssl_henp_aurora` (`runs/masked_particle/mae_aurora/last.ckpt`, 3 epochs on 20,000 events).
Store: 26,000 events (20,000 train, 2,000 val, 4,000 test). LM: Qwen3-0.6B, settings of `vlm.yaml`. Each stage is
scored on 200 test events per question (`eval.json`); a numeric answer counts by its error, a category by accuracy.

| question | align | SFT | GRPO |
|---|---|---|---|
| process (ttbar / ggF), accuracy | 0.827 | 0.880 | **0.885** |
| hit count, median relative error | 0.296 | **0.094** | 0.101 |
| total energy, median relative error | 0.330 | 0.151 | **0.143** |
| ECAL energy fraction, mean absolute error | 0.066 | 0.051 | **0.050** |
| barrel energy fraction, mean absolute error | 0.155 | 0.117 | 0.117 |
| activity (quiet / typical / busy), accuracy | 0.455 | 0.770 | **0.800** |

For comparison, a logistic regression on the backbone's frozen event vector (training notebook) separates ttbar from
ggF with ROC AUC 0.959, and a ridge regression predicts log(hit count) with R² 0.917. After SFT every answer parses
except 1 of the 200 hit counts. GRPO (100 steps) changes each score by at most 0.03.

Time of `run_aurora.sh` (job of 30 min): tokens of 26,000 events on 12 tiles about 5 min, store 12 s, align 1000 steps
5.5 min, SFT 1000 steps 6.7 min, GRPO 100 steps 10.3 min (each with its evaluation), notebooks 3 min. Deployment
(`deploy.py`, one tile): 0.07 s for the tokens of one event and 1.5 s for two answers (medians over 50 events).
