#!/bin/bash
# Ablations of the coalition-dropout sampler, on the same data and the same retrain reference as stage A:
#   GNne : the empty coalition is excluded from the dropout sampler (MD_EMPTY=0)
#   GNf  : coalitions are sampled over the 10 families (the game's players) instead of the 15 event types
# Both reuse data/preprocessed_data_GN and the stage-A retrain reference through symbolic links.
set -u; source "$(dirname "$0")/_common.sh"
D=${CMA_DATA_DIR:-$PWD/data}; RS=${CMA_RESULTS_DIR:-$PWD/results}
for t in GNne GNf; do ln -sfn "$D/preprocessed_data_GN" "$D/preprocessed_data_$t"; done
ln -sfn "$RS/retrain_coalitions_coalition_cb_GN" "$RS/retrain_coalitions_coalition_cb_GNf"
ln -sfn "$RS/moddrop_results_cb_GN" "$RS/moddrop_results_cb_GNf"
MD_TAG=GNne MD_EMPTY=0 MD_MODE=coalition MD_PDROPS=0.0,0.5,1.0 MD_SEEDS=42,43,44 MD_THREADS=16 $PY -m cma.core.moddrop_experiment > logs/moddrop_coalition_GNne.log 2>&1
export MD_TAG=GNf MD_CD_PLAYERS=families MD_EMPTY=1 MD_MODE=coalition MD_THREADS=16
MD_PDROPS=0.0,0.5,1.0 MD_SEEDS=42,43,44 $PY -m cma.core.moddrop_experiment > logs/moddrop_coalition_GNf.log 2>&1
for s in cma.figures.plot_shapley_perpatient cma.validation.compare_retrain cma.validation.check_strata cma.validation.check_redundancy; do run $s _GNf; done
echo "ablations done $(date)"
