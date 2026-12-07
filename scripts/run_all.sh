#!/bin/bash
# Full replication after step 0 (preprocessing): stages A, B, C, then the ablations. Logs in logs/.
set -u; cd "$(dirname "$0")"
bash 01_train_transformer.sh && bash 02_benchmark.sh && bash 03_attribution.sh && bash 04_ablations.sh
