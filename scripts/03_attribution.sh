#!/bin/bash
# Stage C: attribution figures and tables (Fig. 3, Tables 3-4 and the strata table), masked-vs-retrain comparison,
# removal-operator ablation, coalition dropout for the tabular baselines, GRU-D retrain reference + operators,
# and the reviewer checks (availability identity, landmark, presence game, strata, redundancy).
set -u; source "$(dirname "$0")/_common.sh"
export MD_MODE=coalition MD_THREADS=${MD_THREADS:-16}
run cma.figures.plot_shapley_perpatient                      # Fig. 3 (masked game, per-patient ordinal score)
MD_FIG3_REPLOT=1 MD_FIG3_TWIN=all $PY -m cma.figures.plot_shapley_perpatient > logs/plot_shapley_perpatient_twin.log 2>&1
run cma.figures.plot_shapley_fig3                            # QWK-unit game (Table 3 hidden signal, QWK column)
run cma.figures.plot_shapley_perpatient_retrain              # retrain reference, transformer
RC_MODEL=xgb     $PY -m cma.figures.plot_shapley_perpatient_retrain > logs/plot_shapley_perpatient_retrain_xgb.log 2>&1
RC_MODEL=neumiss $PY -m cma.figures.plot_shapley_perpatient_retrain > logs/plot_shapley_perpatient_retrain_neumiss.log 2>&1
run cma.validation.compare_retrain                           # masked vs retrain agreement (Table 4 rows, Fig. retrain_agreement)
run cma.validation.masking_operators                         # removal operators (Table 4)
run cma.benchmark.tabular_coalition_dropout                  # XGBoost / NeuMiss with coalition dropout (Tables 2 and 4)
run cma.validation.check_biomarkers                          # availability identity, landmark, presence game
run cma.validation.check_strata                              # 48-h GCS strata
run cma.validation.check_redundancy                          # interaction index, hidden signal
# GRU-D: remove-and-retrain reference (2^10 x 2 seeds, 12 chunks) then its removal operators (Table 4 rows)
K=${CHUNKS:-12}
for k in $(seq 0 $((K-1))); do
  MD_THREADS=4 RC_CHUNK=$k/$K $PY -m cma.retrain.grud_retrain_operators retrain > logs/grud_retrain_chunk$k.log 2>&1 &
done
wait
$PY -m cma.retrain.grud_retrain_operators operators > logs/grud_operators.log 2>&1 || echo "FAILED grud operators"
run cma.figures.plot_patient_timeline                        # Fig. 1
echo "stage C done $(date)"
