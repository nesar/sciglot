#!/bin/bash
# SuperMock end to end on a PBS system (written for ALCF Aurora; jobs/aurora.pbs):
#   cutouts -> ingest -> FM pre-training -> VLM align -> SFT -> GRPO, chained with afterok dependencies.
# Usage (from anywhere):
#   SUPERMOCK_DATA=<supermock3d data dir> SCIGLOT_WORK=<work dir> ACCOUNT=<proj> QUEUE=<queue> SCIGLOT_ENV=<env.sh> \
#     bash examples/supermock/run_all.sh
# Cutouts and ingest run on the current (login/compute) node; the training stages are PBS jobs.
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${SUPERMOCK_DATA:?}" "${ACCOUNT:?}" "${QUEUE:?}" "${SCIGLOT_ENV:?}"
export SCIGLOT_WORK=${SCIGLOT_WORK:-$PWD/runs}
E=examples/supermock
W=$SCIGLOT_WORK/supermock
sub() { qsub -A "$ACCOUNT" -q "$QUEUE" -o "$SCIGLOT_WORK/" ${DEP:+-W depend=afterok:$DEP} \
          -v CMD="$1",SCIGLOT_ENV="$SCIGLOT_ENV",SCIGLOT_WORK="$SCIGLOT_WORK" jobs/aurora.pbs; }
mkdir -p "$W"
[ -f "$W/stamps/morph.npy" ] || python $E/stamps.py --source "$SUPERMOCK_DATA" --out "$W/stamps"
[ -f "$W/store/store.json" ] || sciglot ingest --adapter supermock --config $E/ingest.yaml --plugins $E/supermock_plugin.py
DEP=$(sub "sciglot pretrain --config $E/pretrain.yaml")                                                      && echo "pretrain $DEP"
DEP=$(sub "sciglot train-vlm --config $E/vlm.yaml")                                                          && echo "align    $DEP"
DEP=$(sub "sciglot train-vlm --config $E/vlm.yaml out=$W/vlm_sft train.stage=sft train.steps=800 train.save_every=200 train.init_from=$W/vlm_align/final train.lr=2.0e-4") && echo "sft      $DEP"
DEP=$(sub "sciglot grpo --config $E/vlm.yaml out=$W/vlm_grpo train.init_from=$W/vlm_sft/final grpo.steps=100 grpo.prompts=4 grpo.group=8 grpo.max_new_tokens=48 grpo.lr=5.0e-6") && echo "grpo     $DEP"
