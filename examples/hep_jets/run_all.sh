#!/bin/bash
# End-to-end on CPU (login node OK, no PBS): generate -> ingest -> FM pretrain -> baselines -> VLM align/eval/GRPO.
#   (activate an env with torch + sciglot) ./run_all.sh            (N=30000 by default; N=3000 ./run_all.sh for a quick pass)
set -euo pipefail
cd "$(dirname "$0")"                                  # all config paths are relative to this directory
export SCIGLOT_DEVICE=${SCIGLOT_DEVICE:-cpu} OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
N=${N:-30000}
t() { local s=$SECONDS; "$@"; echo "[time] $* : $((SECONDS - s)) s" >&2; }
mkdir -p runs
t python make_jets.py --n "$N" --out data
rm -rf runs/store runs/fm runs/vlm_align runs/vlm_grpo
t sciglot ingest --adapter files --config ingest.yaml
t sciglot pretrain --config pretrain.yaml 2>&1 | tee runs/pretrain.log | grep -E '^(val|test) '
t sciglot eval-fm --ckpt runs/fm/ckpt_best.pt --store runs/store --preset with_pileup --targets targets.yaml --split test
t python baseline.py runs/store --out runs/baseline.json
./run_vlm.sh 2>&1 | tee runs/vlm.log | grep -E '^\[time|^eval|parse_rate|variant_acc|"step"'
