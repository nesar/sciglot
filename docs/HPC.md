# Running on HPC

`sciglot` discovers rank / world size / local rank from torchrun, PALS (Aurora), PMI (MPICH), OpenMPI or SLURM, and
picks the device (xpu > cuda > mps > cpu; override `SCIGLOT_DEVICE`). PALS does not export a world size, so job
scripts export `WORLD_SIZE` (the templates do). One rank per GPU / GPU tile.

| system | template | notes |
|---|---|---|
| ALCF Aurora (Intel GPU Max, 12 tiles/node) | `jobs/aurora.pbs` | `qsub -A <proj> -q <queue> -v CMD="sciglot …",SCIGLOT_ENV=<env.sh> jobs/aurora.pbs`; backend `xccl` |
| ALCF Polaris (4×A100/node) | `jobs/polaris.pbs` | backend `nccl` |
| NERSC Perlmutter / any SLURM | `jobs/slurm.sbatch` | `srun`; backend `nccl` |
| laptop / single GPU | — | run `sciglot …` directly, or `torchrun --nproc-per-node N $(which sciglot) …` |

`SCIGLOT_ENV` is a script that loads site modules and activates the Python environment that has torch (site build)
and sciglot (`pip install --no-deps -e .`). On Aurora, e.g.:
```bash
module load frameworks            # PyTorch with XPU
source /path/to/venv/bin/activate  # venv created with --system-site-packages, sciglot installed
```

Throughput notes
* Pre-training keeps the train split resident per rank (`train.data: memory`); float16 modalities (images) stay float16
  on the device. For very large stores use `train.data: mmap` (or `max_rows`) until a streaming loader lands.
* Validation runs on rank 0 every `eval_every` steps; other ranks wait at the next all-reduce.
* Aurora specifics found in development: the fused eval-mode TransformerEncoder path rejects bf16 autocast (disabled
  globally in `sciglot.model.fm`); `mpiexec` needs `cray-pals` loaded; nodes in some reservations cannot stream PBS logs
  (output appears when the job ends) — every run also writes `metrics.jsonl` in its output directory.
* Intel GPU page faults (`Segmentation fault from GPU … banned`, rank aborts with signal 6) in LoRA SFT on Aurora
  were deterministic: one specific batch (sequence length / shape) faulted every time, reproducible on one tile with
  the same `train.seed`. Not caused by NaNs, LoRA dtype or dropout. Padding the assembled sequence to a multiple of
  64 (`vlm.pad_to_multiple`, now the default) fixes it; attention-only LoRA (`lora.targets=attention`) without
  padding also avoided it. If you see a fault, first try a different `pad_to_multiple`; keep `save_every` modest
  and restart from the last `step_*` with `train.init_from=<run>/step_N` (weights only; the optimizer restarts).
* Chaining commands in one job (`CMD="sciglot train-vlm … && sciglot train-vlm train.stage=sft …"`) runs the chain
  on every rank. Every command therefore ends with a barrier (`dist.cleanup`), so no rank starts the next command
  while rank 0 is still evaluating. (Without it, the early ranks joined rank 0's old rendezvous and the second
  command hung.)
