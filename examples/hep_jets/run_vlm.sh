#!/bin/bash
# VLM smoke (CPU): align -> eval-vlm -> GRPO.  Run from this directory after the FM is trained.
set -euo pipefail
export SCIGLOT_DEVICE=${SCIGLOT_DEVICE:-cpu} OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
t() { local s=$SECONDS; "$@"; echo "[time] $* : $((SECONDS - s)) s" >&2; }
t sciglot train-vlm --config vlm.yaml
t sciglot eval-vlm --config vlm.yaml --ckpt runs/vlm_align/final --regime constituents --n-rows 5 --split test
t sciglot grpo --config vlm.yaml out=runs/vlm_grpo train.init_from=runs/vlm_align/final grpo.steps=3 grpo.save_every=3
