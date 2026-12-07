#!/bin/bash
# Stage A: the present-event transformer with coalition dropout (p in {0, 0.5, 1}) and with token dropout
# (p in {0, 0.1, 0.2, 0.3}), 3 seeds each, plus the remove-and-retrain reference of the transformer
# (2^10 family coalitions x 2 seeds, 12 parallel chunks). ~ a few hours on a 48-core CPU machine.
set -u; source "$(dirname "$0")/_common.sh"
MD_MODE=coalition MD_PDROPS=0.0,0.5,1.0 MD_SEEDS=42,43,44 MD_THREADS=6 $PY -m cma.core.moddrop_experiment > logs/moddrop_coalition.log 2>&1 &
MD_MODE=token MD_PDROPS=0.0,0.1,0.2,0.3 MD_SEEDS=42,43,44 MD_THREADS=6 $PY -m cma.core.moddrop_experiment > logs/moddrop_token.log 2>&1 &
K=${CHUNKS:-12}
for k in $(seq 0 $((K-1))); do
  MD_MODE=coalition MD_THREADS=3 RC_CHUNK=$k/$K $PY -m cma.retrain.retrain_coalitions > logs/retrain_chunk$k.log 2>&1 &
done
wait
echo "stage A done $(date)"
