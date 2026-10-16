# Running on HPC

`scifm` discovers rank / world size / local rank from torchrun, PALS (Aurora), PMI (MPICH), OpenMPI or SLURM, and
picks the device (xpu > cuda > mps > cpu; override `SCIFM_DEVICE`). PALS does not export a world size, so job
scripts export `WORLD_SIZE` (the templates do). One rank per GPU / GPU tile.

| system | template | notes |
|---|---|---|
| ALCF Aurora (Intel GPU Max, 12 tiles/node) | `jobs/aurora.pbs` | `qsub -A <proj> -q <queue> -v CMD="scifm …",SCIFM_ENV=<env.sh> jobs/aurora.pbs`; backend `xccl` |
| ALCF Polaris (4×A100/node) | `jobs/polaris.pbs` | backend `nccl` |
| NERSC Perlmutter / any SLURM | `jobs/slurm.sbatch` | `srun`; backend `nccl` |
| laptop / single GPU | — | run `scifm …` directly, or `torchrun --nproc-per-node N $(which scifm) …` |

`SCIFM_ENV` is a script that loads site modules and activates the Python environment that has torch (site build)
and scifm (`pip install --no-deps -e .`). Example used for development on Aurora:
`FMs/fm_env.sh` (frameworks/2025.3.1 + venv).

Throughput notes
* Pre-training keeps the train split resident per rank (`train.data: memory`); float16 modalities (images) stay float16
  on the device. For very large stores use `train.data: mmap` (or `max_rows`) until a streaming loader lands.
* Validation runs on rank 0 every `eval_every` steps; other ranks wait at the next all-reduce.
* Aurora specifics found in development: the fused eval-mode TransformerEncoder path rejects bf16 autocast (disabled
  globally in `scifm.model.fm`); `mpiexec` needs `cray-pals` loaded; nodes in some reservations cannot stream PBS logs
  (output appears when the job ends) — every run also writes `metrics.jsonl` in its output directory.
