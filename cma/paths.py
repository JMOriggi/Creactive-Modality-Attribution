# ============================================================
# Repository paths. Every script resolves data, results and figures through
# these three variables, so the whole pipeline can be pointed elsewhere with
# environment variables and nothing is hard-coded:
#   CMA_DATA_DIR     folder holding processed_data/ and preprocessed_data*/   (default <repo>/data)
#   CMA_RESULTS_DIR  folder receiving moddrop_results*/ benchmark_*/ retrain_coalitions*/ (default <repo>/results)
#   CMA_FIGURES_DIR  folder receiving the figures                             (default <repo>/figures)
# ============================================================
import os
from pathlib import Path

REPO = Path(os.environ.get('CMA_ROOT', Path(__file__).resolve().parents[1]))
DATA = str(Path(os.environ.get('CMA_DATA_DIR', REPO / 'data')).expanduser()) + '/'
RESULTS = str(Path(os.environ.get('CMA_RESULTS_DIR', REPO / 'results')).expanduser()) + '/'
FIGURES = str(Path(os.environ.get('CMA_FIGURES_DIR', REPO / 'figures')).expanduser()) + '/'
CONFIG = str(REPO / 'config') + '/'
NOTEBOOKS = str(REPO / 'notebooks') + '/'
for _d in (RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)
