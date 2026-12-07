#!/bin/bash
# Step 0: raw CREACTIVE files -> data/preprocessed_data/ (notebook) -> data/preprocessed_data_GN/ (10-family regrouping).
# Needs the raw data in data/processed_data/ (and data/creactive-mn/ for the CT scans); see README "Data".
set -u; source "$(dirname "$0")/_common.sh"
export CMA_DATA_DIR=${CMA_DATA_DIR:-$PWD/data}
echo "== preprocess.ipynb (rpy2 + R, nrrd/nii readers) $(date +%H:%M:%S)"
(cd notebooks && $PY -m jupyter nbconvert --to notebook --execute --inplace preprocess.ipynb --ExecutePreprocessor.timeout=-1) > logs/preprocess_notebook.log 2>&1
echo "== regroup into the 10 families of the paper (config/variables_per_modality_GN.json)"
$PY -m cma.preprocessing.preprocess_regroup GN > logs/preprocess_regroup.log 2>&1
echo "done $(date)"
