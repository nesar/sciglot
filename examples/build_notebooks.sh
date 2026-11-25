#!/bin/bash
# Rebuild and execute example notebooks in place (their outputs are committed so they render on GitHub).
#   bash examples/build_notebooks.sh                       # all
#   bash examples/build_notebooks.sh quickstart hep_jets   # some
# quickstart needs nothing; the others need their example's runs (see each README). Run on a GPU node for the
# VLM sections (on Aurora: qsub -v PPN=1,CMD="bash examples/build_notebooks.sh",SCIGLOT_ENV=... jobs/aurora.pbs).
set -eo pipefail
cd "$(dirname "$0")"
for ex in ${@:-quickstart hep_jets lightcurves supermock}; do
  python "$ex/build_notebook.py"
  for nb in "$ex"/*.ipynb; do
    echo "[notebooks] executing $nb"
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb"
  done
done
