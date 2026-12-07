# ============================================================
# Effect of the REMOVAL OPERATOR on frozen-model attribution.
# One frozen model per family, 2^7 family coalitions, held-out centres,
# per-patient ordinal score; each coalition's value is obtained by "removing"
# the absent families with a different operator, and compared with that
# family's own remove-and-retrain reference (retrain_coalitions*.py).
#   transformer (coalition-dropout reader and no-dropout reader):
#     drop   : token deleted (structural; what the thesis uses)
#     nan    : token kept, all fields NaN  -> [0 | 1] mask input
#     neg1   : token kept, all fields = -1 placeholder, mask 0
#     mean   : token kept, fields = train mean, mask 0 (mean imputation)
#   XGBoost (full model, -1 missing in training):
#     neg1   : columns set to -1 (its own missing code)
#     nan    : columns set to NaN (xgboost default-direction branch)
#     mean   : train-mean imputation
#   NeuMiss (full model, NaN input):
#     nan    : columns set to NaN (native)
#     neg1   : columns set to -1
#     mean   : train-mean imputation
# OUTPUT: retrain_coalitions<SUFFIX>/operators_*.csv, operators_report.txt,
#         figures/masking_operators<SUFFIX>.png/.pdf
# ============================================================
import os, glob, math
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E
from cma.retrain import retrain_coalitions_tabular as Tb

GROUPS = Tb.GROUPS; G = len(GROUPS); NC = 1 << G
EV = E.EV_TYPES; N = len(EV)
GB = [sum(1 << EV.index(m) for m in ms) for ms in GROUPS.values()]
S_of = lambda T: sum(GB[g] for g in range(G) if (T >> g) & 1)
fact = [math.factorial(k) for k in range(G + 1)]
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
rows = E.idx_test; y = E.y_model[rows]; n = len(y); K = np.arange(E.N_CLASSES)
score = lambda P: 1 - (P * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)
lines = []
def say(s=''):
    print(s); lines.append(s)

def shap(Smat):
    PHI = np.zeros((Smat.shape[1], G))
    for g in range(G):
        for T in range(NC):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (Smat[T | (1 << g)] - Smat[T])
    return PHI

def load_ref(pat):
    R = {}
    for f in sorted(glob.glob(RD + pat)):
        z = np.load(f); R.setdefault(int(z['T']), []).append(z['ordinal'])
    assert len(R) == NC
    return np.stack([np.mean(R[T], 0) for T in range(NC)])
REF = {'transformer': load_ref('S*_seed*.npz'), 'XGBoost': load_ref('tab_xgb_S*_seed*.npz'), 'NeuMiss': load_ref('tab_neumiss_S*_seed*.npz')}

# ---- transformer operators ------------------------------------------------------
modR, tR, fR, nR = E.X6_mod[rows], E.X6_t[rows], E.X6_f[rows], E.X6_nan[rows]
# train mean of each field per event type (over observed values, in [0,1])
mean_f = np.zeros((N, E.F_MAX6), np.float32)
for m in E._field_mods6:
    k = E._tid[m]; sel = E.X6_mod[E.idx_train] == k
    vals = E.X6_f[E.idx_train][sel]; nanm = E.X6_nan[E.idx_train][sel]
    mean_f[k] = np.where(nanm.sum(0) < len(vals), np.nansum(np.where(nanm > 0, np.nan, vals), 0) / np.maximum((nanm == 0).sum(0), 1), 0)
k = E._tid['ct_events']; sel = E.X6_mod[E.idx_train] == k
vals = E.X6_f[E.idx_train][sel]; nanm = E.X6_nan[E.idx_train][sel]
mean_f[k] = np.nansum(np.where(nanm > 0, np.nan, vals), 0) / np.maximum((nanm == 0).sum(0), 1)

def transformer_scores(path, op):
    model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
    model.load_state_dict(torch.load(path, map_location='cpu')); model.eval()
    out = np.zeros((NC, n))
    with torch.no_grad():
        for T in range(NC):
            bits = S_of(T); keep = np.array([(bits >> i) & 1 for i in range(N)], bool)
            kill = (modR >= 0) & ~keep[np.maximum(modR, 0)]
            mod_, f_, n_ = modR.copy(), fR.copy(), nR.copy()
            if op == 'drop':
                mod_[kill] = -1
            elif op == 'nan':
                f_[kill] = 0; n_[kill] = 1
            elif op == 'neg1':
                f_[kill] = -1; n_[kill] = 0
            elif op == 'mean':
                f_[kill] = mean_f[np.maximum(modR, 0)][kill]; n_[kill] = 0
            P = []
            for b in range(0, n, 1024):
                lg = model(E._T6(mod_[b:b + 1024], torch.long), E._T6(tR[b:b + 1024]), E._T6(f_[b:b + 1024]), E._T6(n_[b:b + 1024]))
                P.append(torch.softmax(lg, -1).numpy())
            out[T] = score(np.concatenate(P))
    return out

# ---- tabular operators ---------------------------------------------------------
all_cols = np.arange(Tb.X_tab.shape[1])
_, _, _, xgb_full = Tb.fit_xgb(all_cols, 42)
_, _, _, nm_full = Tb.fit_neumiss(all_cols, 42)
col_mean = np.nanmean(Tb.X_nan[E.idx_train], 0); col_mean = np.where(np.isnan(col_mean), 0, col_mean)
Xte_tab, Xte_nan = Tb.X_tab[rows].copy(), Tb.X_nan[rows].copy()

def tabular_scores(which, op):
    out = np.zeros((NC, n))
    for T in range(NC):
        fams = [g for gi, g in enumerate(GROUPS) if (T >> gi) & 1]
        kill = ~np.isin(Tb.col_fam, fams)
        X = (Xte_tab if which == 'XGBoost' else Xte_nan).copy()
        X[:, kill] = {'neg1': -1.0, 'nan': np.nan, 'mean': col_mean[kill]}[op]
        if which == 'XGBoost':
            P = xgb_full.predict_proba(X)
        else:
            with torch.no_grad():
                nm_full.eval(); P = torch.softmax(nm_full(torch.as_tensor(X, dtype=torch.float32)), -1).numpy()
        out[T] = score(P)
    return out

RUNS = {}   # (family, reader, op) -> (128, n)
for op in ('drop', 'nan', 'neg1', 'mean'):
    RUNS[('transformer', 'coalition dropout', op)] = transformer_scores(E.OUT + 'model_moddrop.pt', op)
    RUNS[('transformer', 'no dropout', op)] = transformer_scores(E.OUT + 'model_baseline.pt', op)
for op in ('neg1', 'nan', 'mean'):
    RUNS[('XGBoost', 'full model', op)] = tabular_scores('XGBoost', op)
    RUNS[('NeuMiss', 'full model', op)] = tabular_scores('NeuMiss', op)

# ---- report -------------------------------------------------------------------
PHI_REF = {f: shap(S) for f, S in REF.items()}
tab = []
for (fam, rd, op), S in RUNS.items():
    v, vr = S.mean(1), REF[fam].mean(1); d = v - vr
    phi, phir = shap(S), PHI_REF[fam]
    tab.append({'family': fam, 'reader': rd, 'operator': op, 'v_full': v[-1], 'v_empty': v[0],
                'MAE': np.abs(d).mean(), 'bias': d.mean(), 'max|d|': np.abs(d).max(), 'spearman_v': spearmanr(v, vr)[0],
                'shapley_L1': np.abs(phi.mean(0) - phir.mean(0)).sum(), 'shapley_rank_rho': spearmanr(phi.mean(0), phir.mean(0))[0],
                'worst_modality': list(GROUPS)[np.abs(phi.mean(0) - phir.mean(0)).argmax()],
                'worst_d': (phi.mean(0) - phir.mean(0))[np.abs(phi.mean(0) - phir.mean(0)).argmax()]})
tab = pd.DataFrame(tab); tab.to_csv(RD + 'operators_agreement.csv', index=False)
say('== removal operator vs remove-and-retrain reference (held-out centres, per-patient ordinal score) ==')
say(f'reference v(full)/v(empty): ' + ', '.join(f'{f}={REF[f].mean(1)[-1]:.3f}/{REF[f].mean(1)[0]:.3f}' for f in REF))
say(tab.round(4).to_string(index=False))
phis = pd.DataFrame({f'{fam} | retrain': PHI_REF[fam].mean(0) for fam in REF} |
                    {f'{fam} | {rd} | {op}': shap(S).mean(0) for (fam, rd, op), S in RUNS.items()}, index=list(GROUPS))
phis.to_csv(RD + 'operators_shapley.csv')
say('\n== Shapley values per operator ==')
say(phis.T.round(4).to_string())
open(RD + 'operators_report.txt', 'w').write('\n'.join(lines))

# ---- figure: Shapley per modality, grouped by operator, one panel per family ----------
INK2, GRID = '#52514e', '#e3e2df'
OPC = {'drop': '#3f6e6e', 'nan': '#7b9acc', 'neg1': '#b5651d', 'mean': '#9b8bb4'}
LAB = {'drop': 'drop token', 'nan': 'NaN + mask', 'neg1': '−1 placeholder', 'mean': 'mean imputation'}
panels = [('transformer', 'coalition dropout'), ('transformer', 'no dropout'), ('XGBoost', 'full model'), ('NeuMiss', 'full model')]
fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=200, sharey=True)
order = np.argsort(-PHI_REF['transformer'].mean(0))
for ax, (fam, rd) in zip(axes, panels):
    ops = [op for (f, r, op) in RUNS if f == fam and r == rd]
    nb = len(ops) + 1; w = 0.8 / nb; x = np.arange(G)
    ax.bar(x - 0.4 + w / 2, PHI_REF[fam].mean(0)[order], w, color='#1f1f1f', label='retrain (reference)')
    for j, op in enumerate(ops):
        ph = shap(RUNS[(fam, rd, op)]).mean(0)[order]
        ax.bar(x - 0.4 + w / 2 + (j + 1) * w, ph, w, color=OPC[op], label=LAB[op])
    ax.set_xticks(x); ax.set_xticklabels([list(GROUPS)[i] for i in order], rotation=35, ha='right', fontsize=7)
    ax.set_title(f'{fam} — {rd}', fontsize=9); ax.tick_params(labelsize=7, colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
    ax.axhline(0, color=INK2, lw=0.5); ax.legend(fontsize=6.5, frameon=False)
axes[0].set_ylabel('Shapley value (per-patient ordinal score)', fontsize=8)
plt.tight_layout()
base = E.FIGURES + f'masking_operators{E.SUFFIX}'
for ext in ('png', 'pdf'): plt.savefig(f'{base}.{ext}', bbox_inches='tight')
say(f'saved {base}.png/.pdf')
