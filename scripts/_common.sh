# shared header for the pipeline scripts: run from the repository root, logs in logs/
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PYTHON:-python}
export MD_TAG=${MD_TAG:-GN} MD_SPLIT=${MD_SPLIT:-country}
mkdir -p logs
run() { echo "== $1 $(date +%H:%M:%S)"; $PY -m "$1" > "logs/${1##*.}${2:-}.log" 2>&1 || echo "   FAILED: $1 (see logs/${1##*.}${2:-}.log)"; }
