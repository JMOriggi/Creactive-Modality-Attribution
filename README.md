# Creactive-Modality-Attribution

Code for the paper

> **Present-Event Transformer as an Epidemiological Instrument for Modality Attribution in Traumatic Brain Injury Cohort with Informative Missingness**
> Juan Manuel Origgi¹˒², Giovanni Nattino², Maurice Zeegers¹, Anke Wesselius¹
> ¹ Istituto di Ricerche Farmacologiche Mario Negri IRCCS, Milan, Italy
> ² Department of Epidemiology, NUTRIM, Maastricht University, Maastricht, Netherlands
> Manuscript, 2026 (see [Citing](#citing)).

The repository contains everything needed to retrain the models, rebuild the benchmark and
regenerate every table and figure of the paper, **except the data** (see [Data](#data)).
Aggregate outputs of the published run are included under `results/reference/` and
`figures/` so that a replication can be checked number by number.

## What the paper does

The CREACTIVE cohort (5,928 ICU patients with traumatic brain injury, 78 centres, 6-month
GOSe outcome in 4 ordinal classes) is recorded as a set of clinical *modalities* that are not
all present for every patient (biomarker panels in 16 % of patients, archived CT scans in 3 %,
48-hour GCS unscorable in a quarter, and so on). The paper asks how much each modality is
worth for prognosis **when its presence is itself informative**, and builds an instrument to
answer it:

1. **Present-event transformer.** Every recorded event (a GCS assessment, the admission
   clinical record, a biomarker draw, a CT reading, ...) is one token; absent events are simply
   not in the sequence. A patient is a sequence of 6 to 21 tokens.
2. **Coalition dropout.** During training, each patient's present event types are replaced by
   a random coalition drawn from the Shapley kernel (size uniform on 0..n, subset uniform given
   the size), and the tokens outside the coalition are deleted. The model is thereby trained on
   exactly the sub-sequences that the Shapley evaluation will present to it.
3. **Modality Shapley game.** With a frozen reader, the value of every coalition of the 10
   modality families (2¹⁰ = 1,024 coalitions) is the mean per-patient ordinal score on held-out
   centres; exact Shapley values, interaction indices, the availability identity
   (φ̄ = π · φ̄_present), a presence-only game and the stratified (48-h GCS scorable / unscorable)
   values follow from that matrix.
4. **Validation against remove-and-retrain.** The same game is computed with a model retrained
   from scratch on every coalition (1,024 × 2 seeds), for the transformer and for the
   tabular/recurrent baselines, and the agreement of each *removal operator* (token deletion,
   NaN + mask, placeholder, mean imputation, native missing codes) with its retrained reference
   is reported.

Headline result on the 23 held-out centres (n = 1,206): the transformer with coalition dropout
reaches a test QWK of 0.711, above every baseline by a paired centre-bootstrap margin whose
95 % interval excludes zero (XGBoost 0.679, NeuMiss 0.686, GRU-D 0.680, LightGBM 0.678,
EBM 0.675, transformer without dropout 0.665), and its masked value function reproduces the
remove-and-retrain reference to within the retraining seed noise (coalition MAE 0.015 vs floor
0.012; Shapley L₁ 0.060 vs floor 0.037).

## Repository layout

```
cma/                            Python package (run modules with  python -m cma.<sub>.<module>)
  paths.py                      data / results / figures locations (env: CMA_DATA_DIR, CMA_RESULTS_DIR, CMA_FIGURES_DIR)
  core/
    moddrop_experiment.py       data loading, centre-held-out split, tokenizer, EventBert, token / coalition
                                dropout, training, exact Shapley, paired centre bootstrap  (stage A)
    game_utils.py               shared helpers for the family game: Shapley from a (2^G, n) score matrix,
                                masked scores, retrain reference, presence game
  preprocessing/
    preprocess_regroup.py       regroups the exported modalities into the 10 families of the paper
  benchmark/
    benchmark_split.py          Table 2: every baseline + the transformer on one split, paired centre bootstrap
    tabular_coalition_dropout.py  XGBoost / NeuMiss trained with coalition dropout in their own missing code
    grud_coalition_dropout.py   GRU-D trained with coalition dropout
  retrain/
    retrain_coalitions.py       remove-and-retrain reference, transformer (2^10 coalitions x seeds)
    retrain_coalitions_tabular.py  same for XGBoost and NeuMiss
    grud_retrain_operators.py   same for GRU-D, plus its removal operators
  validation/
    compare_retrain.py          masked vs retrained value functions (MAE, bias, Spearman, Shapley L1, bootstrap CI)
    masking_operators.py        removal-operator ablation for every model (Table 4)
    check_biomarkers.py         availability identity, landmark (day-5) analysis, presence game
    check_strata.py             values by 48-h GCS scorability stratum
    check_redundancy.py         pairwise interaction index and hidden signal (Table 3)
  figures/
    plot_shapley_perpatient.py  Fig. 3 (masked game, per-patient ordinal score)
    plot_shapley_perpatient_retrain.py  the same chart from the retrained references (transformer / XGBoost / NeuMiss)
    plot_shapley_fig3.py        family game in test-QWK units
    moddrop_plot_present_subset.py  attribution on the subset where each modality is present
    plot_patient_timeline.py    Fig. 1 (example event sequences)
notebooks/
  preprocess.ipynb              raw clinical RDS files + CT scans  ->  data/preprocessed_data/   (step 0)
  modelling.ipynb               the baselines; its cells are executed headless by benchmark_split.py
config/
  variables_per_modality_GN.json        the 15 event types and their fields (the grouping used in the paper)
  variables_per_modality_original.json  the earlier 11-type grouping, kept for reference
scripts/                        00_preprocess.sh, 01_train_transformer.sh, 02_benchmark.sh, 03_attribution.sh,
                                04_ablations.sh, run_all.sh
results/reference/              aggregate outputs of the published run (tables, reports, summaries)
figures/                        figures of the published run
```

Outputs created by a run go to `results/<experiment>/` and `figures/` (both configurable), and
logs to `logs/`. Per-patient score matrices (`*.npz`) and model weights (`*.pt`) are written
there too and are not tracked by git.

## Data

The CREACTIVE data are **not distributed with this repository**. They were made available to
the authors by the CREACTIVE consortium (Istituto di Ricerche Farmacologiche Mario Negri IRCCS)
under a data-use agreement, and requests for access should be addressed to the data holder.

To run the pipeline, place the files under `data/` (or point `CMA_DATA_DIR` elsewhere):

```
data/
  processed_data/
    data_CREACTIVE_clinicalInfo.rds        clinical record (one row per ICU admission)
    data_CREACTIVE_circBiom.rds            circulating biomarker panels
    Dictionary_CREACTIVE_clinicalInfo.xlsx variable dictionary (the considerForModel flag selects the fields)
    data_CREACTIVE_selected_ct.rds         CT series selection
  creactive-mn/                            CT volumes (.nrrd), clinician segmentations (.nii), Info.xlsx
  preprocessed_data/                       written by notebooks/preprocess.ipynb
  preprocessed_data_GN/                    written by cma.preprocessing.preprocess_regroup
```

The exported `preprocessed_data_GN/` folder (the only input of stages A to C) holds
`index_account.csv` (one row per patient: pseudonymous id, label, per-modality presence flags),
one `modality_<event>.csv` per event type with the encoded fields and the validated event time,
and `modalities_meta.json`.

## Installation

Python 3.12 and the versions listed in `requirements.txt` were used for the published run
(CPU only; no GPU is needed).

```bash
python3 -m venv .env && source .env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Step 0 (preprocessing from the raw files) additionally needs R (the clinical files are `.rds`)
and the imaging readers:

```bash
sudo apt install -y r-base r-base-dev libtirpc-dev libpcre2-dev liblzma-dev libbz2-dev zlib1g-dev libicu-dev
pip install -r requirements-preprocessing.txt
```

Run every module from the repository root (`python -m cma....`), or `pip install -e .` once.

## Reproducing the paper

All scripts read the data from `data/`, write to `results/` and `figures/`, and keep logs in
`logs/`. Wall-clock times refer to a 48-core CPU machine.

| step | command | what it produces | time |
|---|---|---|---|
| 0 | `bash scripts/00_preprocess.sh` | `data/preprocessed_data/`, `data/preprocessed_data_GN/` | ~1 h (CT reading dominates) |
| A | `bash scripts/01_train_transformer.sh` | coalition-dropout and token-dropout grids (3 seeds), the chosen reader `model_moddrop.pt`, the transformer retrain reference (2,048 fits) | ~3 h |
| B | `bash scripts/02_benchmark.sh` | Table 2 (`benchmark_country_GN/final_table.*`, `bootstrap.txt`), GRU-D with coalition dropout, XGBoost / NeuMiss retrain references (4,096 fits) | ~2 h |
| C | `bash scripts/03_attribution.sh` | Fig. 1, Fig. 3, Tables 3 and 4, strata table, all `check_*` reports, GRU-D retrain reference and operators | ~2 h |
| D | `bash scripts/04_ablations.sh` | dropout sampler without the empty coalition (`_GNne`), sampler over families (`_GNf`) | ~1 h |

`bash scripts/run_all.sh` chains A to D. Each stage can also be run module by module; the
scripts show the exact environment variables of the published run.

### Environment variables

| variable | default | meaning |
|---|---|---|
| `CMA_DATA_DIR` / `CMA_RESULTS_DIR` / `CMA_FIGURES_DIR` | `data/`, `results/`, `figures/` | locations |
| `MD_TAG` | `GN` in the scripts | export to use (`preprocessed_data_<TAG>/`) and suffix of every result folder |
| `MD_SPLIT` | `country` | centre hold-out balanced on outcome, missingness, size and per-country share (`legacy` = the earlier search) |
| `MD_MODE` | `token` | `coalition` = coalition dropout (the paper); `token` = independent token dropout |
| `MD_PDROPS`, `MD_SEEDS` | `0.0,0.1,0.2,0.3` / `42,43,44` | dropout grid and seeds; the reader is the value of p selected on validation at seed 42 |
| `MD_EMPTY` | `1` | the sampler may draw the empty coalition (`0` = ablation) |
| `MD_CD_PLAYERS` | `events` | coalitions over the 15 event types, or over the 10 `families` (ablation) |
| `MD_THREADS`, `BENCH_THREADS` | 16 / 12 | torch threads |
| `RC_SEEDS`, `RC_CHUNK`, `RC_MODELS` | `42,43` / `0/1` / `xgb,neumiss` | retrain reference: seeds, chunk `k/K` of the coalition list, tabular models |
| `RC_MODEL` | transformer | `xgb` or `neumiss` for `plot_shapley_perpatient_retrain` |
| `GD_PDROPS`, `GD_SEEDS` | `0.0,0.5` / `42` | GRU-D coalition-dropout grid |
| `MD_SCORE` | `ordinal` | per-patient score of the game (`loglik` alternative) |
| `MD_FIG3_TWIN`, `MD_FIG3_REPLOT` | `partial` / `0` | Fig. 3 layout (dashed bar for every family) and redraw from the saved table |

### Where each number of the paper comes from

| paper item | file (under `results/`) | produced by |
|---|---|---|
| Table 1 (cohort, families, presence) | `moddrop_results_coalition_cb_GN/summary.json` (`train_presence_rate`), `benchmark_country_GN/split.json` | stage A, B |
| Dropout grid, centre bootstrap (Sec. 4.1) | `moddrop_results_coalition_cb_GN/grid_summary.csv`, `summary.json` | `cma.core.moddrop_experiment` |
| Table 2 (benchmark) | `benchmark_country_GN/final_table.csv`, `bootstrap.txt`; `moddrop_results_coalition_cb_GN/grud_coalition_dropout.json`; `retrain_coalitions_coalition_cb_GN/tabular_coalition_dropout.txt` | stage B, C |
| Fig. 3 | `figures/fig3_shapley_perpatient_coalition_cb_GN.*`, table `perpatient_shapley_ordinal.csv` | `cma.figures.plot_shapley_perpatient` |
| Availability identity, landmark, presence game | `moddrop_results_coalition_cb_GN/check_biomarkers_report.txt`, `presence_game_shapley.csv` | `cma.validation.check_biomarkers` |
| Table 3 (hidden signal), interactions | `check_redundancy_report.txt`, `hidden_signal_*.csv`, `interaction_matrix_*.csv` | `cma.validation.check_redundancy` |
| Strata table (48-h GCS) | `check_strata_report.txt`, `strata_shares.csv` | `cma.validation.check_strata` |
| Masked vs retrain agreement | `retrain_coalitions_coalition_cb_GN/compare_report.txt`, `compare_*.csv` | `cma.validation.compare_retrain` |
| Table 4 (removal operators) | `operators_report.txt`, `operators_agreement.csv`, `tabular_coalition_dropout.txt`, `grud_operators_report.txt` | `cma.validation.masking_operators`, `cma.benchmark.tabular_coalition_dropout`, `cma.retrain.grud_retrain_operators` |
| Ablations | `moddrop_results_coalition_cb_GNne/summary.json`, `moddrop_results_coalition_cb_GNf/`, `retrain_coalitions_coalition_cb_GNf/compare_report.txt` | stage D |

The same files from the published run are in `results/reference/`, with the same folder names.

### Determinism

Seeds are fixed (42, 43, 44) and training runs on CPU, so a replication on the same library
versions should reproduce the reference tables up to floating-point differences in the last
digit; different versions of PyTorch or XGBoost can move individual numbers by about the
reported seed noise without changing any conclusion.

## Citing

If you use this code or build on the method, please cite the paper. A machine-readable
citation is in `CITATION.cff` (GitHub's "Cite this repository" button reads it).
Update the venue and DOI once the article is published.

**BibTeX**

```bibtex
@article{origgi2026modality,
  title   = {Present-Event Transformer as an Epidemiological Instrument for Modality Attribution
             in Traumatic Brain Injury Cohort with Informative Missingness},
  author  = {Origgi, Juan Manuel and Nattino, Giovanni and Zeegers, Maurice and Wesselius, Anke},
  year    = {2026},
  note    = {Manuscript. Code: \url{https://github.com/JMOriggi/Creactive-Modality-Attribution}}
}

@software{origgi2026cma_code,
  title   = {Creactive-Modality-Attribution: code for the present-event transformer and the modality Shapley game},
  author  = {Origgi, Juan Manuel},
  year    = {2026},
  url     = {https://github.com/JMOriggi/Creactive-Modality-Attribution}
}
```

**APA (7th)**
Origgi, J. M., Nattino, G., Zeegers, M., & Wesselius, A. (2026). *Present-event transformer as an epidemiological instrument for modality attribution in traumatic brain injury cohort with informative missingness* [Manuscript]. https://github.com/JMOriggi/Creactive-Modality-Attribution

**Vancouver**
Origgi JM, Nattino G, Zeegers M, Wesselius A. Present-event transformer as an epidemiological instrument for modality attribution in traumatic brain injury cohort with informative missingness. Manuscript; 2026. Available from: https://github.com/JMOriggi/Creactive-Modality-Attribution

**IEEE**
J. M. Origgi, G. Nattino, M. Zeegers, and A. Wesselius, "Present-event transformer as an epidemiological instrument for modality attribution in traumatic brain injury cohort with informative missingness," manuscript, 2026. [Online]. Available: https://github.com/JMOriggi/Creactive-Modality-Attribution

**Chicago (author-date)**
Origgi, Juan Manuel, Giovanni Nattino, Maurice Zeegers, and Anke Wesselius. 2026. "Present-Event Transformer as an Epidemiological Instrument for Modality Attribution in Traumatic Brain Injury Cohort with Informative Missingness." Manuscript. https://github.com/JMOriggi/Creactive-Modality-Attribution.

**Harvard**
Origgi, J.M., Nattino, G., Zeegers, M. and Wesselius, A. (2026) *Present-event transformer as an epidemiological instrument for modality attribution in traumatic brain injury cohort with informative missingness*. Manuscript. Available at: https://github.com/JMOriggi/Creactive-Modality-Attribution

## Methods cited in the code

- Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports*, 8, 6085. (GRU-D)
- Le Morvan, M., Josse, J., Moreau, T., Scornet, E., & Varoquaux, G. (2020). NeuMiss networks: differentiable programming for supervised learning with missing values. *NeurIPS 33*. (NeuMiss)
- Tipirneni, S., & Reddy, C. K. (2022). Self-supervised transformer for sparse and irregularly sampled multivariate clinical time-series. *ACM TKDD*, 16(6). (STraTS, notebook baselines)
- Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*. (Shapley value)
- Grabisch, M., & Roubens, M. (1999). An axiomatic approach to the concept of interaction among players in cooperative games. *International Journal of Game Theory*, 28, 547–565. (interaction index)
- Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, 31, 82. (remove-and-retrain reference)

## License

To be set by the authors before public release (no license file is included yet; until then
all rights are reserved).

## Contact

Juan Manuel Origgi, Istituto di Ricerche Farmacologiche Mario Negri IRCCS / Maastricht University.
