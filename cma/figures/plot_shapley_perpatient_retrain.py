# ============================================================
# Fig. 3 (per-patient, REMOVE-AND-RETRAIN version). Same chart and same
# per-patient ordinal score as plot_shapley_perpatient.py, but the value of
# every family coalition S comes from a model retrained on S only
# (retrain_coalitions.py: 2^7 coalitions x seeds, seed-averaged per-patient
# scores on the held-out centres) instead of masking one frozen reader.
# Solid bar: mean phi over all held-out patients. Dashed light-blue bar:
# mean phi over the patients in whom the modality was measured. +-1 SE.
# OUTPUT: figures/fig3_shapley_perpatient_retrain<SUFFIX>.png/.pdf,
#         <OUT>/perpatient_shapley_retrain.csv, <OUT>/perpatient_phi_matrix_retrain.npz,
#         <OUT>/perpatient_shapley_retrain_vs_moddrop.csv (side-by-side table)
# ============================================================
import os, glob, math
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

OUT = E.OUT; EV = E.EV_TYPES
GROUPS = E.GROUPS; LABEL = E.FAMILY_LABEL
G = len(GROUPS); NC = 1 << G; fact = [math.factorial(k) for k in range(G + 1)]
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
rows = E.idx_test; y = E.y_model[rows]
MODEL = os.environ.get('RC_MODEL', 'bert')          # bert | xgb | neumiss  (which retrained family)
PAT = {'bert': 'S*_seed*.npz', 'xgb': 'tab_xgb_S*_seed*.npz', 'neumiss': 'tab_neumiss_S*_seed*.npz'}[MODEL]
TAG = '' if MODEL == 'bert' else f'_{MODEL}'
NAME = {'bert': 'event transformer', 'xgb': 'XGBoost', 'neumiss': 'NeuMiss'}[MODEL]

R = {}
for f in sorted(glob.glob(RD + PAT)):
    z = np.load(f); R.setdefault(int(z['T']), []).append(z['ordinal'])
assert len(R) == NC, f'{len(R)}/{NC} coalitions retrained'
n_seeds = min(len(v) for v in R.values())
S = {T: np.mean(R[T][:n_seeds], 0) for T in range(NC)}
PHI = np.zeros((len(y), G))
for g in range(G):
    for T in range(NC):
        if (T >> g) & 1: continue
        k = bin(T).count('1')
        PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (S[T | (1 << g)] - S[T])
FULL = NC - 1
assert np.allclose(PHI.sum(1), S[FULL] - S[0]), 'efficiency'

present = {g: E.family_present(g, rows) for g in GROUPS}
res = []
for gi, g in enumerate(GROUPS):
    pm = present[g]; a = PHI[:, gi]
    res.append({'modality': g, 'phi_all': a.mean(), 'se_all': a.std(ddof=1) / np.sqrt(len(a)),
                'n_present': int(pm.sum()), 'phi_present': a[pm].mean(),
                'se_present': a[pm].std(ddof=1) / np.sqrt(pm.sum()) if pm.sum() > 1 else np.nan,
                'v_full_present': S[FULL][pm].mean()})
df = pd.DataFrame(res).sort_values('phi_all', ascending=False).reset_index(drop=True)
df.to_csv(OUT + f'perpatient_shapley_retrain{TAG}.csv', index=False)
np.savez(OUT + f'perpatient_phi_matrix_retrain{TAG}.npz', phi=PHI, y=y, idx_test=rows, groups=list(GROUPS),
         **{f'present_{g}': present[g] for g in GROUPS})
E.log(f'retrain {NAME} ({n_seeds} seeds): v(full)={S[FULL].mean():.3f}  v(empty)={S[0].mean():.3f}')
E.log(df.round(4).to_string(index=False))

# side-by-side with the frozen coalition-dropout reader
md = pd.read_csv(OUT + 'perpatient_shapley_ordinal.csv').set_index('modality')
cmp_ = df.set_index('modality')[['n_present', 'phi_all', 'se_all', 'phi_present', 'se_present']].rename(
    columns=lambda c: f'retrain_{c}' if c != 'n_present' else c)
for c in ('phi_all', 'se_all', 'phi_present', 'se_present'):
    cmp_[f'moddrop_{c}'] = md[c]
cmp_['d_all'] = cmp_['moddrop_phi_all'] - cmp_['retrain_phi_all']
cmp_['d_present'] = cmp_['moddrop_phi_present'] - cmp_['retrain_phi_present']
cmp_.to_csv(OUT + f'perpatient_shapley_retrain{TAG}_vs_moddrop.csv')
E.log('\nretrain vs frozen coalition-dropout reader:\n' + cmp_.round(4).to_string())

# ---- plot (identical style to plot_shapley_perpatient.py) ----------------------
INK, INK2, GRID = '#1f1f1f', '#52514e', '#e3e2df'
TEAL, BLUE, BLUE_EDGE = '#3f6e6e', '#9ecae1', '#2b6a9a'
fmt = lambda v: f'{v:+.3f}'
W, GAP = 0.36, 0.04
fig, ax = plt.subplots(figsize=(8.4 + 0.9 * max(0, G - 7), 4.6), dpi=200)
x = np.arange(len(df), dtype=float)
va, vp = df.phi_all.values, df.phi_present.values
ax.bar(x - W / 2 - GAP / 2, np.maximum(va, 0), W, color=TEAL, linewidth=0, zorder=2,
       label=f'all held-out patients (n = {len(y)})')
ax.errorbar(x - W / 2 - GAP / 2, va, yerr=df.se_all.values, fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2, zorder=3)
ax.bar(x + W / 2 + GAP / 2, np.maximum(vp, 0), W, facecolor=BLUE, edgecolor=BLUE_EDGE, linewidth=1.1,
       linestyle=(0, (3, 2)), zorder=2, label='held-out patients in whom the modality was measured')
ax.errorbar(x + W / 2 + GAP / 2, vp, yerr=df.se_present.values, fmt='none', ecolor=BLUE_EDGE, elinewidth=0.9, capsize=2, zorder=3)
ymax = (np.maximum(va, vp) + np.nan_to_num(np.maximum(df.se_all.values, df.se_present.values))).max()
for xi, r in zip(x, df.itertuples()):
    same = abs(r.phi_all - r.phi_present) < 5e-4
    top_a = max(r.phi_all, 0) + r.se_all
    if same:
        ax.text(xi, top_a + ymax * 0.02, fmt(r.phi_all), ha='center', va='bottom', fontsize=7.5, color=INK2)
    else:
        ax.text(xi - W / 2 - GAP / 2, top_a + ymax * 0.02, fmt(r.phi_all), ha='center', va='bottom', fontsize=7.5, color=INK2)
        ax.text(xi + W / 2 + GAP / 2, max(r.phi_present, 0) + (r.se_present if np.isfinite(r.se_present) else 0) + ymax * 0.02,
                fmt(r.phi_present), ha='center', va='bottom', fontsize=7.5, color=BLUE_EDGE, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([LABEL[r.modality] + ('' if abs(r.phi_all - r.phi_present) < 5e-4 else f'\nn = {r.n_present}') for r in df.itertuples()],
                   fontsize=8, color=INK)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_ylim(min(0, (vp - np.nan_to_num(df.se_present.values)).min() * 1.3), ymax * 1.22)
ax.set_ylabel(f'Shapley value (per-patient ordinal score), retrained {NAME}', fontsize=9, color=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(GRID)
ax.tick_params(axis='both', length=0, labelsize=8, colors=INK2)
ax.legend(fontsize=7.5, frameon=False, loc='upper right')
plt.tight_layout()
base = E.FIGURES + f'fig3_shapley_perpatient_retrain{TAG}{E.SUFFIX}'
for ext in ('png', 'pdf'):
    plt.savefig(f'{base}.{ext}', dpi=200, bbox_inches='tight')
E.log(f'saved {base}.png/.pdf')
