#!/bin/bash
# SuperMock end to end on Aurora: ingest -> FM pre-training -> VLM align -> SFT -> GRPO -> eval.
# Usage (from the package root):  ACCOUNT=<proj> QUEUE=<queue> SCIFM_ENV=<env.sh> bash examples/supermock/run_all.sh
# Each stage is a PBS job (jobs/aurora.pbs) chained with afterok dependencies.
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${ACCOUNT:?}" "${QUEUE:?}" "${SCIFM_ENV:?}"
E=examples/supermock
CK=${CK:-$(python -c "import yaml;print(yaml.safe_load(open('$E/vlm.yaml'))['out'].rsplit('/',1)[0])")}
sub() { qsub -A "$ACCOUNT" -q "$QUEUE" -o runs/ ${DEP:+-W depend=afterok:$DEP} -v CMD="$1",SCIFM_ENV="$SCIFM_ENV",FM_CLEAN=1 jobs/aurora.pbs; }
mkdir -p runs
[ -f "$(python -c "import yaml;print(yaml.safe_load(open('$E/ingest.yaml'))['out'])")/store.json" ] || \
  scifm ingest --adapter supermock --config $E/ingest.yaml --plugins $E/supermock_plugin.py
DEP=$(sub "scifm pretrain --config $E/pretrain.yaml")                                                    && echo "pretrain $DEP"
DEP=$(sub "scifm train-vlm --config $E/vlm.yaml")                                                        && echo "align    $DEP"
DEP=$(sub "scifm train-vlm --config $E/vlm.yaml out=$CK/supermock_vlm_sft train.stage=sft train.init_from=$CK/supermock_vlm_align/final train.lr=2.0e-4") && echo "sft      $DEP"
DEP=$(sub "scifm grpo --config $E/vlm.yaml out=$CK/supermock_vlm_grpo train.init_from=$CK/supermock_vlm_sft/final grpo.steps=200 grpo.prompts=4 grpo.group=8 grpo.max_new_tokens=48 grpo.lr=5.0e-6") && echo "grpo     $DEP"
