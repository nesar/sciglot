#!/bin/bash -l
#PBS -N calo_vlm
#PBS -l select=1
#PBS -l walltime=02:00:00
#PBS -l filesystems=home:flare
#PBS -k doe
#PBS -j oe
# The whole example on one Aurora node, from a pretrained ssl_hep_np checkpoint SSL_CKPT:
#   1. tokens of every event (embed.py encode, one process per GPU tile) and the store (embed.py build)
#   2. align -> SFT -> GRPO, each followed by its evaluation on held-out events (one tile)
#   3. both notebooks, executed in place so that they keep their figures
#   qsub -A <project> -q <queue> -v SSL_CKPT=<ssl_henp_aurora>/runs/masked_particle/<run_id>/last.ckpt run_aurora.sh
# RUNS (default runs) is the output folder. SMOKE=1 runs every step on a few hundred events and a few steps.
# SCIGLOT_ENV is the environment script (default: scripts/aurora_env.sh of ssl_henp_aurora, which has both packages).
set -eo pipefail
ulimit -c 0
cd "${PBS_O_WORKDIR:-$(dirname "$0")}"
source "${SCIGLOT_ENV:-/lus/flare/projects/AuroraGPT/nesar/Projects/GM_hackathon/FMs/codes/ssl_henp_aurora/scripts/aurora_env.sh}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
: "${SSL_CKPT:?set SSL_CKPT, the ssl_hep_np checkpoint}"
RUNS=${RUNS:-runs}
if [ "${SMOKE:-0}" = 1 ]; then
  ENCODE="--n-train 240 --n-val 48 --n-test 48"
  ALIGN="train.steps=20 train.batch=4 train.save_every=20 eval.n_rows=40"
  SFT="train.steps=10 train.batch=4 train.save_every=10 eval.n_rows=40"
  GRPO="grpo.steps=2 grpo.group=4 grpo.prompts=2 eval.n_rows=40"
  export N_EVENTS=3
fi
NNODES=$(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null | wc -l); [ "$NNODES" -ge 1 ] || NNODES=1
NPROC=$((NNODES * 12))

echo "[calo] 1. tokens and store -> $RUNS"
# WORLD_SIZE only for this command: sciglot's one-process stages below would wait for WORLD_SIZE processes
WORLD_SIZE=$NPROC mpiexec -n "$NPROC" -ppn 12 --cpu-bind depth --depth 8 \
  python embed.py encode --ckpt "$SSL_CKPT" --shards "$RUNS/shards" ${ENCODE:-}
python embed.py build --shards "$RUNS/shards" --out "$RUNS/store"

echo "[calo] 2. align -> SFT -> GRPO"
export ZE_AFFINITY_MASK=0
sciglot train-vlm --config vlm.yaml store="$RUNS/store" out="$RUNS/vlm_align" ${ALIGN:-}
sciglot train-vlm --config vlm.yaml store="$RUNS/store" out="$RUNS/vlm_sft" train.stage=sft \
  train.init_from="$RUNS/vlm_align/final" train.lr=2.0e-4 ${SFT:-}
sciglot grpo --config vlm.yaml store="$RUNS/store" out="$RUNS/vlm_grpo" train.init_from="$RUNS/vlm_sft/final" ${GRPO:-}

echo "[calo] 3. notebooks"
export CALO_RUNS="$RUNS" SSL_RUN="$(dirname "$SSL_CKPT")"
where=(--inplace); [ "${SMOKE:-0}" = 1 ] && where=(--output-dir "$RUNS")   # a smoke run keeps the notebooks as they are
for nb in colliderml_calo_training.ipynb colliderml_calo_deployment.ipynb; do
  python -m nbconvert --to notebook --execute "${where[@]}" --ExecutePreprocessor.timeout=3600 "$nb"
done
echo "[calo] done"
