# ============================================================
# Validation 1: does a single frozen masked model reproduce the remove-and-
# retrain value function?  Compares v_mask(S) of three frozen readers
#   A  no dropout          moddrop_results_coalition_cb/model_baseline.pt (p=0)
#   B  token dropout       moddrop_results_cb/model_moddrop.pt (val-selected p)
#   C  coalition dropout   moddrop_results_coalition_cb/model_moddrop.pt (p=0.5)
# against v_retrain(S) from retrain_coalitions.py (128 coalitions x seeds),
# on the held-out centres, with the per-patient ordinal score. Reports
# coalition-level agreement (MAE / Spearman, split by training support),
# Shapley-vector agreement (7 families, all patients + measured subgroups),
# and a patient-bootstrap CI on the Shapley L1 distance.
# OUTPUT: retrain_coalitions<SUFFIX>/compare_*.csv, compare_report.txt,
#         figures/retrain_agreement<SUFFIX>.png/.pdf
# ============================================================
import os, glob, math, json
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

GROUPS = E.GROUPS                      # tokenizer families = players (7 published; 10 under MD_TAG=GN)
EV = E.EV_TYPES; N = len(EV)
GB = [sum(1 << EV.index(m) for m in ms) for ms in GROUPS.values()]; G = len(GB); NC = 1 << G
S_of = lambda T: sum(GB[g] for g in range(G) if (T >> g) & 1)
fact = [math.factorial(k) for k in range(G + 1)]
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
rows = E.idx_test; y = E.y_model[rows]; n = len(y); K = np.arange(E.N_CLASSES)
READERS = {'no dropout': E.OUT + 'model_baseline.pt',
           'token dropout': E.RESULTS + f'moddrop_results{E.SUFFIX.replace("_coalition", "")}/model_moddrop.pt',
           'coalition dropout': E.OUT + 'model_moddrop.pt'}
lines = []
def say(s=''):
    print(s); lines.append(s)

# ---- retrain reference -------------------------------------------------------
files = sorted(glob.glob(RD + 'S*_seed*.npz'))
R = {}   # T -> list of per-patient ordinal score arrays (one per seed)
Rq = {}
for f in files:
    z = np.load(f); T = int(z['T'])
    R.setdefault(T, []).append(z['ordinal']); Rq.setdefault(T, []).append(float(z['qwk']))
assert len(R) == NC, f'{len(R)}/{NC} coalitions retrained'
n_seeds = min(len(v) for v in R.values())
Sret = np.stack([np.mean(R[T][:n_seeds], 0) for T in range(NC)])      # (128, n) per-patient, seed-averaged
Sret_seed = np.stack([np.stack(R[T][:n_seeds]) for T in range(NC)])    # (128, seeds, n)
vret = Sret.mean(1)
say(f'retrain reference: {NC} coalitions x {n_seeds} seeds; v(full)={vret[-1]:.4f} v(empty)={vret[0]:.4f}')

# ---- frozen readers ---------------------------------------------------------
modR, tR, fR, nR = E.X6_mod[rows], E.X6_t[rows], E.X6_f[rows], E.X6_nan[rows]
def scores_masked(path):
    model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
    model.load_state_dict(torch.load(path, map_location='cpu')); model.eval()
    out = np.zeros((NC, n))
    with torch.no_grad():
        for T in range(NC):
            bits = S_of(T); keep = np.array([(bits >> i) & 1 for i in range(N)], bool)
            modc = np.where((modR >= 0) & keep[np.maximum(modR, 0)], modR, -1)
            P = []
            for b in range(0, n, 1024):
                lg = model(E._T6(modc[b:b + 1024], torch.long), E._T6(tR[b:b + 1024]), E._T6(fR[b:b + 1024]), E._T6(nR[b:b + 1024]))
                P.append(torch.softmax(lg, -1).numpy())
            P = np.concatenate(P)
            out[T] = 1 - (P * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)
    return out
Smask = {r: scores_masked(p) for r, p in READERS.items()}

# ---- training support of each coalition -----------------------------------------
fam_present_train = np.zeros((len(E.idx_train), G), bool)
for gi, ms in enumerate(GROUPS.values()):
    fam_present_train[:, gi] = np.any([~E.model_index[f'{m}_missing'].values[E.idx_train] for m in ms], 0)
pattern_train = (fam_present_train * (1 << np.arange(G))).sum(1)
n_exact = np.array([(pattern_train == T).sum() for T in range(NC)])             # natural examples with pattern == S
# under masking a test patient with natural pattern P is evaluated at P & S; the reader sees pattern P&S.
# "support" of coalition S = number of training patients whose natural pattern equals S (what a no-dropout
# model has literally seen). Under dropout every subset of a natural pattern is generated, so support is
# the number of training patients whose natural pattern is a superset of S.
n_super = np.array([(pattern_train & T == T).sum() for T in range(NC)])

# ---- Shapley from a (128, n) per-patient score matrix -------------------------------
def shap(Smat):
    PHI = np.zeros((Smat.shape[1], G))
    for g in range(G):
        for T in range(NC):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (Smat[T | (1 << g)] - Smat[T])
    return PHI
PHI = {'retrain': shap(Sret), **{r: shap(S) for r, S in Smask.items()}}
PHI_seed = [shap(Sret_seed[:, s]) for s in range(n_seeds)]
present = {g: E.family_present(g, rows) for g in GROUPS}

# ---- 1. coalition-level agreement ---------------------------------------------------
say('\n== coalition-level agreement with v_retrain (128 coalitions, mean per-patient ordinal score) ==')
noise = np.abs(Sret_seed[:, 0].mean(1) - Sret_seed[:, 1].mean(1)).mean() if n_seeds >= 2 else np.nan
say(f'retrain seed-to-seed noise floor: MAE(seed42, seed43) = {noise:.4f}')
tab = []
for r, S in Smask.items():
    v = S.mean(1); d = v - vret
    zero = n_exact == 0
    tab.append({'reader': r, 'MAE': np.abs(d).mean(), 'bias': d.mean(), 'max|d|': np.abs(d).max(),
                'spearman': spearmanr(v, vret)[0], 'pearson': pearsonr(v, vret)[0],
                'MAE_supported': np.abs(d[~zero]).mean(), 'MAE_unsupported': np.abs(d[zero]).mean(),
                'bias_unsupported': d[zero].mean(), 'n_unsupported': int(zero.sum()),
                'perpatient_MAE': np.abs(S - Sret).mean()})
tab = pd.DataFrame(tab); tab.to_csv(RD + 'compare_coalitions.csv', index=False)
say(tab.round(4).to_string(index=False))
say(f'(unsupported = coalitions with no training patient whose natural pattern equals S: {int((n_exact == 0).sum())}/{NC})')

# disagreement by coalition size
say('\n-- |v_mask - v_retrain| by coalition size --')
sz = np.array([bin(T).count('1') for T in range(NC)])
bysz = pd.DataFrame({r: [np.abs(S.mean(1) - vret)[sz == k].mean() for k in range(G + 1)] for r, S in Smask.items()},
                    index=[f'|S|={k}' for k in range(G + 1)])
bysz['n_coal'] = [int((sz == k).sum()) for k in range(G + 1)]
say(bysz.round(4).to_string())

# worst coalitions per reader
say('\n-- 6 worst coalitions per reader (v_mask - v_retrain) --')
names = lambda T: '+'.join(g for gi, g in enumerate(GROUPS) if (T >> gi) & 1) or 'EMPTY'
for r, S in Smask.items():
    d = S.mean(1) - vret
    worst = np.argsort(-np.abs(d))[:6]
    say(f'  {r}:')
    for T in worst:
        say(f'    {names(T):55s} d={d[T]:+.4f}  n_exact={n_exact[T]:5d}  n_super={n_super[T]:5d}')

# ---- 2. Shapley-vector agreement ---------------------------------------------------
say(f'\n== Shapley values ({G} families, per-patient ordinal score, mean over held-out patients) ==')
phi_tab = pd.DataFrame({k: v.mean(0) for k, v in PHI.items()}, index=list(GROUPS))
phi_tab['retrain_seed_sd'] = np.std([p.mean(0) for p in PHI_seed], 0)
phi_tab.to_csv(RD + 'compare_shapley.csv')
say(phi_tab.round(4).to_string())
say('\n-- distance to retrain Shapley vector (all patients) --')
rng = np.random.default_rng(0); B = 2000
boot = rng.integers(0, n, (B, n))
dist = []
for r in READERS:
    d = PHI[r].mean(0) - PHI['retrain'].mean(0)
    l1b = np.array([np.abs(PHI[r][b].mean(0) - PHI['retrain'][b].mean(0)).sum() for b in boot])
    dist.append({'reader': r, 'L1': np.abs(d).sum(), 'L1_ci_lo': np.percentile(l1b, 2.5), 'L1_ci_hi': np.percentile(l1b, 97.5),
                 'max|d|': np.abs(d).max(), 'argmax': list(GROUPS)[np.abs(d).argmax()],
                 'spearman_rank': spearmanr(PHI[r].mean(0), PHI['retrain'].mean(0))[0],
                 'perpatient_L1': np.abs(PHI[r] - PHI['retrain']).sum(1).mean()})
if n_seeds >= 2:
    d = PHI_seed[0].mean(0) - PHI_seed[1].mean(0)
    dist.append({'reader': 'retrain seed42 vs seed43 (noise floor)', 'L1': np.abs(d).sum(), 'L1_ci_lo': np.nan, 'L1_ci_hi': np.nan,
                 'max|d|': np.abs(d).max(), 'argmax': list(GROUPS)[np.abs(d).argmax()],
                 'spearman_rank': spearmanr(PHI_seed[0].mean(0), PHI_seed[1].mean(0))[0],
                 'perpatient_L1': np.abs(PHI_seed[0] - PHI_seed[1]).sum(1).mean()})
dist = pd.DataFrame(dist); dist.to_csv(RD + 'compare_shapley_distance.csv', index=False)
say(dist.round(4).to_string(index=False))

say('\n-- Shapley value on the patients in whom the modality was measured (n) --')
sub = []
for gi, g in enumerate(GROUPS):
    pm = present[g]
    if pm.all(): continue
    row = {'modality': g, 'n': int(pm.sum()), 'retrain': PHI['retrain'][pm, gi].mean(),
           'retrain_se': PHI['retrain'][pm, gi].std(ddof=1) / np.sqrt(pm.sum())}
    for r in READERS: row[r] = PHI[r][pm, gi].mean()
    sub.append(row)
sub = pd.DataFrame(sub); sub.to_csv(RD + 'compare_shapley_present.csv', index=False)
say(sub.round(4).to_string(index=False))

# ---- 3. 13b-style conditional check: value of CT reading where GCS-48h missing vs complete ----
say('\n-- Shapley of EVERY family by GCS-48h scorability (retrain vs readers; share = phi / stratum headroom) --')
m48 = E.gcs48_unscorable(rows)
for lab, mk in (('GCS-48h unscorable', m48), ('GCS-48h scored', ~m48)):
    say(f'  {lab} n={mk.sum()}: headroom retrain={(Sret[-1][mk] - Sret[0][mk]).mean():.3f}  '
        + '  '.join(f'{r}={(S[-1][mk] - S[0][mk]).mean():.3f}' for r, S in Smask.items()))
    t = pd.DataFrame({'retrain': PHI['retrain'][mk].mean(0), **{r: PHI[r][mk].mean(0) for r in READERS}}, index=list(GROUPS))
    room = {'retrain': (Sret[-1][mk] - Sret[0][mk]).mean(), **{r: (S[-1][mk] - S[0][mk]).mean() for r, S in Smask.items()}}
    for c in list(t.columns): t[c + ' share'] = t[c] / room[c]
    say(t.round(3).to_string())
gi = list(GROUPS).index('ct_read_adm')

# ---- figure ------------------------------------------------------------------------
INK2, GRID = '#52514e', '#e3e2df'
COL = {'no dropout': '#b5651d', 'token dropout': '#7b9acc', 'coalition dropout': '#3f6e6e'}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), dpi=200, gridspec_kw={'width_ratios': [1, 1, 1, 1.5]})
lo, hi = vret.min() - 0.01, vret.max() + 0.01
for ax, (r, S) in zip(axes[:3], Smask.items()):
    v = S.mean(1); zero = n_exact == 0
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls='--', zorder=1)
    ax.scatter(vret[~zero], v[~zero], s=14, color=COL[r], alpha=0.85, zorder=2, label='coalition seen in training')
    ax.scatter(vret[zero], v[zero], s=22, facecolor='none', edgecolor=COL[r], lw=1.0, zorder=3, label='no training patient with this pattern')
    d = v - vret
    ax.set_title(f'{r}\nMAE {np.abs(d).mean():.4f}   ρ {spearmanr(v, vret)[0]:.3f}', fontsize=9)
    ax.set_xlabel('v(S): retrained model', fontsize=8); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.tick_params(labelsize=7, colors=INK2); ax.grid(True, color=GRID, lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('v(S): frozen model, masked', fontsize=8); axes[0].legend(fontsize=6.5, frameon=False, loc='upper left')
ax = axes[3]; order = np.argsort(-PHI['retrain'].mean(0)); x = np.arange(G); w = 0.2
ax.bar(x - 1.5 * w, PHI['retrain'].mean(0)[order], w, color='#1f1f1f', label=f'retrain ({n_seeds} seeds)')
for k, r in enumerate(READERS):
    ax.bar(x + (k - 0.5) * w, PHI[r].mean(0)[order], w, color=COL[r], label=r)
ax.set_xticks(x); ax.set_xticklabels([list(GROUPS)[i] for i in order], rotation=30, ha='right', fontsize=7)
ax.set_ylabel('Shapley value (per-patient ordinal score)', fontsize=8); ax.tick_params(labelsize=7, colors=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
ax.legend(fontsize=6.5, frameon=False); ax.set_title('Shapley vectors', fontsize=9)
plt.tight_layout()
base = E.FIGURES + f'retrain_agreement{E.SUFFIX}'
for ext in ('png', 'pdf'): plt.savefig(f'{base}.{ext}', bbox_inches='tight')
say(f'\nsaved {base}.png/.pdf')
open(RD + 'compare_report.txt', 'w').write('\n'.join(lines))
