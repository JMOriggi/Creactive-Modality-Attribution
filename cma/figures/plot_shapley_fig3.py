# ============================================================
# Fig. 3 -- exact Shapley value of each modality on held-out centres
# (vertical grouped bars; 7-player game: modality = tokenizer family). Every modality has
# two bars: solid teal = full test set; light-blue dashed, directly below
# = the same modality's Shapley value recomputed on the test subset where
# that modality was measured (identical for always-present modalities).
#   model/split follow moddrop_experiment env vars (MD_MODE, MD_SPLIT,
#   MD_TEST_RATIO); attribution reader = <OUT>/model_moddrop.pt
#   per-modality subset values come from <OUT>/shapley_present_subset.csv
#   (moddrop_plot_present_subset.py); pooled biomarkers use the
#   biom_adm-drawn subset (fig3_shapley.csv, computed here if absent).
# OUTPUT: figures/fig3_shapley<SUFFIX>.png / .pdf
# ============================================================
import os, json, math
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cma.core import moddrop_experiment as E

OUT = E.OUT
EV = E.EV_TYPES
# ---- 7-player game: modality = tokenizer family ------------------------------
GROUPS = E.GROUPS; G = len(GROUPS)
_fact = [math.factorial(k) for k in range(G + 1)]
def shap7(V):
    """Exact Shapley over the 2^G family coalitions (V indexed by family bits)."""
    phi = np.zeros(G)
    for g in range(G):
        for T in range(1 << G):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            phi[g] += _fact[k] * _fact[G - k - 1] / _fact[G] * (V[T | (1 << g)] - V[T])
    return phi

cache = OUT + 'fig3_coalition_values.npz'
if os.path.exists(cache) and not os.environ.get('MD_RECOMPUTE'):
    Z = np.load(cache); Vs = {k: Z[k] for k in Z.files if k.startswith('V_')}; meta = json.loads(str(Z['meta']))
else:
    model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
    model.load_state_dict(torch.load(OUT + 'model_moddrop.pt', map_location='cpu')); model.eval()
    subsets = {'all': np.ones(len(E.idx_test), bool)}
    for g in GROUPS:
        pres = E.family_present(g, E.idx_test)
        if not pres.all(): subsets[g] = pres
    Vs, meta = {}, {}
    for g, pres in subsets.items():
        E.log(f'{g}: n={int(pres.sum())}')
        Vg, _, _ = E.exact_shapley(model, E.idx_test[pres], players='families')
        Vs[f'V_{g}'] = Vg; meta[f'n_{g}'] = int(pres.sum()); meta[f'v_full_{g}'] = float(Vg[-1])
    np.savez(cache, meta=json.dumps(meta), **Vs)
phi_all = shap7(Vs['V_all'])
rows = []
for gi, g in enumerate(GROUPS):
    if f'V_{g}' in Vs:
        rows.append((g, float(phi_all[gi]), float(shap7(Vs[f'V_{g}'])[gi]), meta[f'n_{g}']))
    else:
        rows.append((g, float(phi_all[gi]), float(phi_all[gi]), meta['n_all']))
rows.sort(key=lambda r: -r[1])
N_ALL = meta['n_all']
LABEL = E.FAMILY_LABEL

# ---- plot (vertical grouped bars) ----------------------------------------
INK, INK2, GRID = '#1f1f1f', '#52514e', '#e3e2df'
TEAL, BLUE, BLUE_EDGE = '#3f6e6e', '#9ecae1', '#2b6a9a'
fmt = lambda v: f'+{v:.2f}' if v >= 0.005 else ('≤ 0.01' if v > -0.005 else f'{v:.2f}')
W, GAP = 0.36, 0.04
fig, ax = plt.subplots(figsize=(8.4 + 0.9 * max(0, G - 7), 4.6), dpi=200)
x = np.arange(len(rows), dtype=float)
va = np.array([r[1] for r in rows]); vp = np.array([r[2] for r in rows])
ax.bar(x - W / 2 - GAP / 2, np.maximum(va, 0), W, color=TEAL, linewidth=0, zorder=2,
       label=f'all held-out patients (n = {N_ALL})')
ax.bar(x + W / 2 + GAP / 2, np.maximum(vp, 0), W, facecolor=BLUE, edgecolor=BLUE_EDGE,
       linewidth=1.1, linestyle=(0, (3, 2)), zorder=2,
       label='held-out patients in whom the modality was measured')
ymax = max(va.max(), vp.max())
for xi, (m, a, p, n) in zip(x, rows):
    same = abs(a - p) < 5e-4
    if same:
        ax.text(xi, max(a, 0) + ymax * 0.02, fmt(a), ha='center', va='bottom', fontsize=7.5, color=INK2)
    else:
        ax.text(xi - W / 2 - GAP / 2, max(a, 0) + ymax * 0.02, fmt(a), ha='center', va='bottom',
                fontsize=7.5, color=INK2)
        ax.text(xi + W / 2 + GAP / 2, max(p, 0) + ymax * 0.02, fmt(p), ha='center', va='bottom',
                fontsize=7.5, color=BLUE_EDGE, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([LABEL[r[0]] + ('' if abs(r[1] - r[2]) < 5e-4 else f'\nn = {r[3]}') for r in rows],
                   fontsize=8, color=INK)
ax.set_ylim(0, ymax * 1.18)
ax.set_ylabel('Shapley value (test QWK)', fontsize=9, color=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(GRID)
ax.tick_params(axis='both', length=0, labelsize=8, colors=INK2)
ax.legend(fontsize=7.5, frameon=False, loc='upper right')
plt.tight_layout()
base = E.FIGURES + f'fig3_shapley{E.SUFFIX}'
for ext in ('png', 'pdf'):
    plt.savefig(f'{base}.{ext}', dpi=200, bbox_inches='tight')
E.log('\n'.join(f'{LABEL[m]:28s} all={a:+.3f}  present={p:+.3f} (n={n})' for m, a, p, n in rows))
E.log(f'sum phi={phi_all.sum():.3f}  v(full)={meta["v_full_all"]:.3f}; saved {base}.png/.pdf')
