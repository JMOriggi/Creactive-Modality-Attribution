# ============================================================
# Attribution per modality (modality-dropout event-BERT, p=0.3) --
# full test set vs. the test subset where that modality is PRESENT.
# Exact Shapley over all 2^11 coalitions in both cases (Section 9a logic).
# OUTPUT: figures/shapley_moddrop_present_subset.png (+ csv in moddrop_results/)
# ============================================================
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cma.core import moddrop_experiment as E

OUT = E.OUT
model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
model.load_state_dict(torch.load(OUT + 'model_moddrop.pt', map_location='cpu'))
model.eval()
summary = json.load(open(OUT + 'summary.json'))
p_drop = summary['models']['moddrop']['p_drop']

import os
if os.path.exists(OUT + 'shapley_present_subset.csv') and not os.environ.get('MD_RECOMPUTE'):
    df = pd.read_csv(OUT + 'shapley_present_subset.csv')
    E.EV_TYPES_RUN = []
else:
    E.EV_TYPES_RUN = E.EV_TYPES
    E.log('full test set:')
    V_all, phi_all, _ = E.exact_shapley(model, E.idx_test)
rows = []
for k, m in enumerate(E.EV_TYPES_RUN):
    present = ~E.model_index[f'{m}_missing'].values[E.idx_test]
    sub = E.idx_test[present]
    if present.all():
        phi_sub, v_sub = phi_all[k], V_all[-1]
    else:
        E.log(f'{m}: present subset n={len(sub)}')
        V_s, phi_s, _ = E.exact_shapley(model, sub)
        phi_sub, v_sub = phi_s[k], V_s[-1]
    rows.append({'modality': m, 'n_test': int(len(E.idx_test)), 'n_present': int(len(sub)),
                 'present_frac': float(present.mean()),
                 'shapley_all': float(phi_all[k]), 'shapley_present': float(phi_sub),
                 'v_full_all': float(V_all[-1]), 'v_full_present': float(v_sub)})
if rows:
    df = pd.DataFrame(rows).sort_values('shapley_all', ascending=False).reset_index(drop=True)
    df.to_csv(OUT + 'shapley_present_subset.csv', index=False)
E.log(df.round(3).to_string(index=False))

# ---------------------------------------------------------------- plot
INK, INK2, MUTED, GRID = '#1f1f1f', '#52514e', '#8a8984', '#e3e2df'
HUE = '#0d366b'                                   # one hue: fill = all, dashed outline = present subset
fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
xs = np.arange(len(df)); w = 0.34; gap = 0.04
ax.bar(xs - w / 2 - gap / 2, df['shapley_all'], w, color=HUE, linewidth=0,
       label='all test patients (n = %d)' % df['n_test'][0])
ax.bar(xs + w / 2 + gap / 2, df['shapley_present'], w, facecolor='none', edgecolor=HUE,
       linewidth=1.4, linestyle=(0, (3, 2)), label='test patients where the modality is present')
ymax = max(df['shapley_all'].max(), df['shapley_present'].max())
for x, r in zip(xs, df.itertuples()):
    if abs(r.shapley_present - r.shapley_all) < 5e-4:          # identical pair: one label, centred
        ax.text(x, max(r.shapley_all, 0) + ymax * 0.02, f'{r.shapley_all:+.3f}',
                ha='center', va='bottom', fontsize=7, color=INK2)
    else:
        ax.text(x - w / 2 - gap / 2, max(r.shapley_all, 0) + ymax * 0.02, f'{r.shapley_all:+.3f}',
                ha='center', va='bottom', fontsize=7, color=INK2)
        ax.text(x + w / 2 + gap / 2, max(r.shapley_present, 0) + ymax * 0.02, f'{r.shapley_present:+.3f}',
                ha='center', va='bottom', fontsize=7, color=HUE, fontweight='bold')
ax.set_xticks(xs)
ax.set_xticklabels([f'{m}\nn={n}' if f < 1 else f'{m}\nall'
                    for m, n, f in zip(df['modality'], df['n_present'], df['present_frac'])],
                   rotation=0, ha='center', fontsize=7.5, color=INK)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_ylabel('exact Shapley value (test QWK credit)', fontsize=9, color=INK2)
ax.set_ylim(0, ymax * 1.22)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.spines['bottom'].set_color(GRID)
ax.tick_params(axis='y', length=0, labelsize=8, colors=INK2)
ax.tick_params(axis='x', length=0)
fig.suptitle(f'Modality attribution, event-BERT d=64 with modality dropout [{E.MODE}] (p={p_drop}), split: {E.SPLIT}',
             fontsize=11, x=0.01, ha='left', color=INK, y=0.985)
ax.set_title('Solid: exact Shapley over all 2$^{11}$ coalitions on the full test set.  '
             'Dashed: the same on the test subset where that modality was measured.',
             fontsize=8, loc='left', color=INK2, pad=8)
ax.legend(fontsize=8, frameon=False, loc='upper right')
plt.tight_layout()
for path in (E.FIGURES + 'shapley_moddrop_present_subset' + E.SUFFIX + '.png',
             OUT + 'shapley_present_subset.png'):
    plt.savefig(path, dpi=150)
E.log('saved figure')
