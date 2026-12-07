# ============================================================
# Re-run the modelling.ipynb benchmark (final table + paired center
# bootstrap) on a chosen split, headless.
#
#   BENCH_SPLIT=country   center hold-out balanced on outcome, missingness,
#                         size AND per-country share (same search as
#                         moddrop_experiment.py, MD_SPLIT=country)
#   BENCH_SPLIT=legacy    the notebook's original search (verbatim)
#
# The notebook cells are executed verbatim in one namespace, in notebook
# order; only the Setup cell is patched (the test-center search score) and
# TabPFN is skipped (not in the table, slow on CPU). Models in the table:
#   S1 presence logreg, S2 tabular logreg, S3 XGBoost, S3b LightGBM / EBM /
#   NeuMiss, S4 residual logreg, S6 event-BERT d=64, S7 GRU-D.
# OUTPUT: Creactive/benchmark_<split>/  final_table.csv, final_table.tex,
#         bootstrap.txt, run.log
# ============================================================
import os, sys, json, re, io, contextlib, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import torch

SPLIT = os.environ.get('BENCH_SPLIT', 'country')
assert SPLIT in ('country', 'legacy')
torch.set_num_threads(int(os.environ.get('BENCH_THREADS', '12')))
from cma.paths import DATA, RESULTS, NOTEBOOKS, REPO
os.environ.setdefault('CMA_DATA_DIR', DATA)   # the notebook cells read root from this variable
TEST_RATIO = float(os.environ.get('BENCH_TEST_RATIO', '0.20'))
TAG = os.environ.get('MD_TAG', '')            # '' = preprocessed_data/, 'GN' = preprocessed_data_GN/ (+ dir suffix _GN)
_tsuf = ('' if abs(TEST_RATIO - 0.20) < 1e-9 else f'_t{int(round(TEST_RATIO * 100))}') + ('' if not TAG else f'_{TAG}')
OUT = RESULTS + f'benchmark_{SPLIT}{_tsuf}/'
os.makedirs(OUT, exist_ok=True)
sys.modules['tabpfn'] = None          # -> ImportError inside the 3b try/except

_logf = open(OUT + 'run.log', 'w')
def log(s=''):
    print(s, flush=True); _logf.write(str(s) + '\n'); _logf.flush()

nb = json.load(open(NOTEBOOKS + 'modelling.ipynb'))
cells = {i: ''.join(c['source']) for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code'}

# ---------------------------------------------------------------- patch the data dir (1) + Section 6 (41) for the tagged export
if TAG:
    old1 = "PREP_DIR = root + 'preprocessed_data/'"
    assert old1 in cells[1]
    cells[1] = cells[1].replace(old1, f"PREP_DIR = root + 'preprocessed_data_{TAG}/'")
    # every timed field modality gets its validated t_hours (not only biom_adm / biom_5day)
    old41a = "for m, nom in (('biom_adm', 0.0), ('biom_5day', 120.0)):\n"
    new41a = ("for m, nom in [(m, float(MODALITIES[m]['nominal_hours'])) for m in MODALITY_ORDER\n"
              "               if MODALITIES[m].get('has_t_hours') and not MODALITIES[m].get('long_format')]:\n")
    old41b = "        s.proj['biom_5day'] = s.proj['biom_adm']\n"
    new41b = ("        for m in EV_TYPES:\n"
              "            if m.endswith('_5day') and m[:-5] + '_adm' in EV_TYPES and EV_NF[m] == EV_NF[m[:-5] + '_adm']:\n"
              "                s.proj[m] = s.proj[m[:-5] + '_adm']\n")
    assert old41a in cells[41] and old41b in cells[41]
    cells[41] = cells[41].replace(old41a, new41a).replace(old41b, new41b)

# ---------------------------------------------------------------- patch Setup cell (6)
setup = cells[6]
setup = setup.replace('TEST_RATIO   = 0.20', f'TEST_RATIO   = {TEST_RATIO}')
setup = setup.replace('if not (0.18 <= frac <= 0.22):', 'if not (TEST_RATIO - 0.02 <= frac <= TEST_RATIO + 0.02):')
assert f'TEST_RATIO   = {TEST_RATIO}' in setup and 'TEST_RATIO - 0.02' in setup
if SPLIT == 'country':
    setup = setup.replace('N_CENTER_TRIALS = 20000', 'N_CENTER_TRIALS = 200000')
    old_score = """    score = (np.abs(_ymat[idx].mean(0) - _glob_y).sum()
             + np.abs(_mmat[idx].mean(0) - _glob_m).sum()
             + 2.0 * abs(frac - TEST_RATIO))
"""
    new_score = old_score + """    # COUNTRY term: each multi-center country holds out ~TEST_RATIO of its
    # patients (whole centers); single-center countries (CY, IL) penalised
    # if held out (that would be a leave-country-out test with no training).
    pc = _center_country[pick]
    share = np.array([_sizes[pick][pc == c].sum() / _country_n[c] for c in _multi])
    score += W_COUNTRY * (np.abs(share - TEST_RATIO).sum()
                          + sum((pc == c).any() for c in _single))
"""
    assert old_score in setup
    setup = setup.replace(old_score, new_score)
    old_pre = "_rng = np.random.default_rng(SPLIT_SEED)\n_best = None\n"
    new_pre = """W_COUNTRY = 1.0
country_of = pd.Series(center_of).str.extract(r'^([A-Z]{2})')[0].values
_countries = pd.unique(country_of)
_center_country = np.array([country_of[_by_center[c][0]] for c in _centers])
_multi = [c for c in _countries if pd.Series(center_of[country_of == c]).nunique() >= 2]
_single = [c for c in _countries if c not in _multi]
_country_n = {c: float((country_of == c).sum()) for c in _countries}
""" + old_pre
    assert old_pre in setup
    setup = setup.replace(old_pre, new_pre)
cells[6] = setup

# ---------------------------------------------------------------- patch Section 0a (12)
# On the country split the earliest modality (neuro_preH) has >= SEC0_MIN_EVENTS
# missing in train, so its propensity would be fit on an EMPTY preceding-covariate
# pool (nothing precedes it). Treat that like the too-few-events case: residual 0.
old12 = "        Xm = Xp[:, sel]\n"
new12 = old12 + """        if Xm.shape[1] == 0:
            rows.append({**base, 'n_cov': 0, 'C*': np.nan, 'auc_train': np.nan,
                         'auc_val': np.nan, 'auc_test': np.nan,
                         'resid_std': 0.0, 'corr_resid_y_train': np.nan})
            residuals[f'res::{m}'] = 0.0
            continue
"""
assert old12 in cells[12]
cells[12] = cells[12].replace(old12, new12)

# ---------------------------------------------------------------- synthetic cell: event-BERT + coalition dropout
# The Shapley-conditional ("coalition") modality dropout variant trained by
# moddrop_experiment.py (MD_MODE=coalition) on the SAME split: p_drop selected
# on val among the grid at seed 42, frozen model loaded from its results dir.
cells['cd'] = f"""
import os as _os, json as _json, importlib as _il
from sklearn.metrics import cohen_kappa_score
_os.environ['MD_MODE'] = 'coalition'; _os.environ['MD_SPLIT'] = '{SPLIT}'; _os.environ['MD_TEST_RATIO'] = '{TEST_RATIO}'; _os.environ['MD_TAG'] = '{TAG}'
_os.environ.setdefault('MD_THREADS', '{os.environ.get('BENCH_THREADS', '12')}')
import sys as _sys; _sys.path.insert(0, '{REPO}')
E = _il.import_module('cma.core.moddrop_experiment')
assert np.array_equal(E.idx_test, idx_test) and np.array_equal(E.idx_train, idx_train), 'split mismatch'
_sm = _json.load(open(E.OUT + 'summary.json'))
P_CD = _sm['models']['moddrop']['p_drop']
_mcd = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
_mcd.load_state_dict(torch.load(E.OUT + 'model_moddrop.pt', map_location='cpu')); _mcd.eval()
bert6cd_proba = E._make_proba(_mcd)
print(f'event-BERT d=64 + coalition dropout: p_drop={{P_CD}} (val-selected, seed 42), loaded from {{E.OUT}}')
for _tag, _ii in (('train', idx_train), ('val', idx_val), ('test', idx_test)):
    _P = bert6cd_proba(_ii)
    print(f'  {{_tag:5s}} QWK={{cohen_kappa_score(y_model[_ii], _P.argmax(1), weights="quadratic"):.3f}}')
"""
old56 = "for _d in sorted(bert6_runs):\n"
new56 = """if 'bert6cd_proba' in globals():
    _MODELS.append((f'S6 event-BERT d=64 + coalition dropout (p={P_CD})', bert6cd_proba))
""" + old56
assert old56 in cells[56]
cells[56] = cells[56].replace(old56, new56)

ORDER = [1, 5, 6, 12, 13, 24, 27, 30, 32, 35, 41, 'cd', 55, 56, 58]
ns = {'__name__': '__bench__'}
t_all = time.time()
for i in ORDER:
    log(f'\n{"=" * 70}\n>>> cell {i}  ({cells[i].splitlines()[1].strip("# ") if len(cells[i].splitlines()) > 1 else ""})\n{"=" * 70}')
    buf = io.StringIO(); t0 = time.time()
    with contextlib.redirect_stdout(buf):
        exec(compile(cells[i], f'<cell {i}>', 'exec'), ns)
    matplotlib.pyplot.close('all')
    out = buf.getvalue()
    log(out if len(out) < 20000 else out[:10000] + '\n...[truncated]...\n' + out[-8000:])
    log(f'[cell {i} done in {time.time() - t0:.0f}s]')
    if i == 6:
        ct = pd.DataFrame({'country': pd.Series(ns['center_of']).str.extract(r'^([A-Z]{2})')[0].values,
                           'center': ns['center_of'],
                           'test': np.isin(np.arange(len(ns['center_of'])), ns['idx_test'])})
        cs = ct.groupby('country').agg(n=('center', 'size'), centers=('center', 'nunique'),
                                       n_test=('test', 'sum'))
        cs['centers_test'] = ct[ct.test].groupby('country').center.nunique().reindex(cs.index).fillna(0).astype(int)
        cs['share_test'] = (cs.n_test / cs.n).round(3)
        log('test composition by country:\n' + cs.sort_values('n', ascending=False).to_string())
        json.dump({'split': SPLIT, 'test_centers': sorted(ns['test_centers']),
                   'n_train': int(len(ns['idx_train'])), 'n_val': int(len(ns['idx_val'])),
                   'n_test': int(len(ns['idx_test']))}, open(OUT + 'split.json', 'w'), indent=2)
    if i == 56:
        ft = ns['final_table']; ft.to_csv(OUT + 'final_table.csv')
    if i == 58:
        open(OUT + 'bootstrap.txt', 'w').write(out)
        # frozen test predictions + centre ids -> few-cluster inference below / offline
        np.savez(OUT + 'test_predictions.npz', y=ns['y_model'][ns['idx_test']],
                 center=ns['center_of'][ns['idx_test']],
                 **{n.replace(' ', '_'): p for n, p in ns['_yp8'].items()})
        from sklearn.metrics import cohen_kappa_score as _qwk
        yt, ct = ns['y_model'][ns['idx_test']], ns['center_of'][ns['idx_test']]
        cs = pd.unique(ct); nsz = np.array([(ct == c).sum() for c in cs])
        n_eff = nsz.sum() ** 2 / (nsz ** 2).sum()
        names = list(ns['_yp8']); yp = ns['_yp8']
        qwk = lambda m: _qwk(yt, yp[m], weights='quadratic', labels=list(range(ns['N_CLASSES'])))
        pts = {n: qwk(n) for n in names}; ref = max(pts, key=pts.get)
        lines = [f'{len(cs)} test centres, effective clusters (sum n)^2/sum n^2 = {n_eff:.1f}',
                 f'reference (best test QWK): {ref}', '',
                 'few-cluster inference on paired dQWK = ref - model',
                 f'{"model":48s} {"dQWK":>7s} {"jackknife SE":>13s} {"t":>6s}  {"sign-flip p":>11s}']
        rng = np.random.default_rng(42)
        for n in names:
            if n == ref: continue
            d = pts[ref] - pts[n]
            # leave-one-centre-out jackknife of the paired delta
            loo = []
            for c in cs:
                k = ct != c
                loo.append(_qwk(yt[k], yp[ref][k], weights='quadratic', labels=list(range(ns['N_CLASSES'])))
                           - _qwk(yt[k], yp[n][k], weights='quadratic', labels=list(range(ns['N_CLASSES']))))
            loo = np.array(loo); J = len(cs)
            se = np.sqrt((J - 1) / J * ((loo - loo.mean()) ** 2).sum())
            # sign-flip test: per-centre contribution to the delta, centre-size weighted;
            # under H0 (exchangeable models) each centre's paired difference is symmetric about 0
            pc = np.array([_qwk(yt[ct == c], yp[ref][ct == c], weights='quadratic', labels=list(range(ns['N_CLASSES'])))
                           - _qwk(yt[ct == c], yp[n][ct == c], weights='quadratic', labels=list(range(ns['N_CLASSES'])))
                           if len(np.unique(yt[ct == c])) > 1 else 0.0 for c in cs])
            w = nsz / nsz.sum(); stat = (w * pc).sum()
            flips = rng.choice([-1.0, 1.0], size=(20000, J))
            null = (flips * (w * pc)[None, :]).sum(1)
            p_sf = (np.abs(null) >= abs(stat) - 1e-12).mean()
            lines.append(f'{n:48s} {d:+7.3f} {se:13.3f} {d / se if se > 0 else np.nan:6.2f}  {p_sf:11.3f}')
        few = '\n'.join(lines); open(OUT + 'few_cluster_tests.txt', 'w').write(few); log('\n' + few)

# ---------------------------------------------------------------- LaTeX in the thesis format
NAMES = {
    'S6 event-BERT d=64 + coalition dropout': r'Event Transformer, $d{=}64$, coalition dropout (ours)',
    'S6 event-BERT d=64': r'Event Transformer, $d{=}64$, no dropout',
    'S3 XGBoost': r'XGBoost ($-1$ missing)',
    'S3b EBM': 'EBM (glass-box GAM)',
    'S3b LightGBM': 'LightGBM',
    'S7 GRU-D': 'GRU-D (9-day grid)',
    'S2 tabular logreg': r'Logistic regression ($-1$ missing)',
    'S3b NeuMiss': 'NeuMiss (NaN input)',
    'S4 residual logreg': 'Residual-informed regression',
    'S1 presence logreg': 'Presence-only regression (no values)',
}
ft = ns['final_table'].copy()
def _match(idx):
    for k in NAMES:
        if idx.startswith(k) or k.split(' ', 1)[1] in idx:
            return k
    return None
ft['key'] = [_match(i) for i in ft.index]
ft = ft[ft.key.notna()]
# The benchmark compares model families on the SAME training set, so the
# dropout-trained transformer (a different training distribution; it is the
# attribution reader) is left out of the .tex by default. BENCH_TEX_DROPOUT=1 keeps it.
if os.environ.get('BENCH_TEX_DROPOUT', '0') != '1':
    ft = ft[ft.key != 'S6 event-BERT d=64 + coalition dropout']
    NAMES['S6 event-BERT d=64'] = r'Event Transformer, $d{=}64$ (ours)'
# transformer rows first (dropout variant, then plain), the rest by test QWK
_first = [k for k in NAMES if k.startswith('S6')]
ft['_ord'] = [(_first.index(k) if k in _first else len(_first), -r.test_QWK) for k, r in zip(ft.key, ft.itertuples())]
ft = ft.sort_values('_ord').drop(columns='_ord')
best = {c: ft[c].max() for c in ft.columns if c != 'key'}
lines = [r'\begin{table}[]', r'\centering',
         r'\caption{All models, centre-isolated split' + (', test centres balanced by country' if SPLIT == 'country' else '') + '.}',
         r'\label{tab:bench' + ('-cb' if SPLIT == 'country' else '') + '}',
         r'\begin{tabular}{@{}lccc@{}}', r'\toprule',
         r'Model & Train QWK/AUC & Val QWK/AUC & Test QWK/AUC \\', r'\midrule']
def _cell(r, tag):
    q, a = r[f'{tag}_QWK'], r[f'{tag}_AUC']
    if tag == 'train':                       # train is an overfitting diagnostic, not a score to win
        return '%.3f / %.3f' % (q, a)
    fq = (r'\textbf{%.3f}' % q) if q == best[f'{tag}_QWK'] else '%.3f' % q
    fa = (r'\textbf{%.3f}' % a) if a == best[f'{tag}_AUC'] else '%.3f' % a
    return f'{fq} / {fa}'
for idx, r in ft.iterrows():
    lines.append(f"{NAMES[r.key]} & {_cell(r, 'train')} & {_cell(r, 'val')} & {_cell(r, 'test')} \\\\")
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
tex = '\n'.join(lines)
open(OUT + 'final_table.tex', 'w').write(tex)
log('\n' + tex)
log(f'\nDONE in {(time.time() - t_all) / 60:.1f} min -> {OUT}')
