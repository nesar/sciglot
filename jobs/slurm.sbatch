#!/bin/bash
#SBATCH -J sciglot
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH -t 01:00:00
# SLURM (e.g. NERSC Perlmutter: add -C gpu -A <account> -q regular; use a reservation with --reservation=<name>).
#   sbatch --export=ALL,CMD="sciglot pretrain --config cfg.yaml",SCIGLOT_ENV=env.sh jobs/slurm.sbatch
set -eo pipefail
ulimit -c "${CORE_LIMIT:-0}"          # GPU faults otherwise drop multi-GB core files in the work dir
[ -n "${SCIGLOT_ENV:-}" ] && source "$SCIGLOT_ENV"
: "${CMD:?set CMD}"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=${MASTER_PORT:-29511}
export PYTHONUNBUFFERED=1
srun bash -c "$CMD"            # sciglot reads SLURM_PROCID / SLURM_NTASKS / SLURM_LOCALID
