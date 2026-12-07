#!/bin/bash
# Stage B: benchmark table (Table 2) on the same centre-held-out split -- presence / tabular logistic regression,
# XGBoost, LightGBM, EBM, NeuMiss, residual logistic regression, event transformer (no dropout and coalition dropout,
# loaded from stage A), GRU-D -- with the paired centre bootstrap; GRU-D with coalition dropout; and the
# remove-and-retrain references of XGBoost and NeuMiss (2^10 coalitions x 2 seeds each, 8 parallel chunks).
set -u; source "$(dirname "$0")/_common.sh"
BENCH_THREADS=12 $PY -m cma.benchmark.benchmark_split > logs/benchmark.log 2>&1 || echo "FAILED benchmark (see logs/benchmark.log)"
MD_MODE=coalition GD_PDROPS=0.0,0.5,1.0 GD_SEEDS=42,43,44 MD_THREADS=8 $PY -m cma.benchmark.grud_coalition_dropout > logs/grud_coalition_dropout.log 2>&1 &
K=${CHUNKS:-8}
for k in $(seq 0 $((K-1))); do
  MD_MODE=coalition MD_THREADS=4 RC_CHUNK=$k/$K $PY -m cma.retrain.retrain_coalitions_tabular > logs/retrain_tab_chunk$k.log 2>&1 &
done
wait
echo "stage B done $(date)"
