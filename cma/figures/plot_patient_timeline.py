# ============================================================
# Patient event-sequence timeline (3 example patients, first 72 h).
# One marker per present event at its validated time; absent modality = no
# marker. Co-timed events are spread as adjacent tokens. Events after 72 h
# are not drawn. Outcome label at the right of each row.
# OUTPUT: figures/patient_timeline_macro.png/.pdf
# ============================================================
import matplotlib; matplotlib.use('Agg')
import json, io, contextlib, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import os
from cma.paths import DATA, NOTEBOOKS, FIGURES
os.environ.setdefault('CMA_DATA_DIR', DATA)   # the notebook cells read root from this variable
nb = json.load(open(NOTEBOOKS + 'modelling.ipynb'))
G = {'display': lambda *a, **k: None}
def run(frag):
    h = [c for c in nb['cells'] if c['cell_type'] == 'code' and frag in ''.join(c['source'])]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(''.join(h[0]['source']), frag, 'exec'), G)
run('Load preprocessed data'); run('LABEL_GROUPS = None')
mi = G['model_index']; md = G['modality_data']
ev = md['ct_events']
row_of = {a: i for i, a in enumerate(mi['account_id'].values)}
tb = {}
for m, nom in (('biom_adm', 0.0), ('biom_5day', 120.0)):
    dm = mi[['account_id']].merge(md[m], on='account_id', how='left')
    t = dm['t_hours'].values.astype(float)
    bad = np.isfinite(t) & ((t < -48) | (t > 168))
    tb[m] = np.where(np.isnan(t) | bad, nom, t)

pats = ['A-IT100-1704', 'A-IT064-2294', 'A-IT099-1688']
STY = {'demo':  ('o', '#1f77b4', True, 95),
       'info':  ('o', '#17becf', True, 95),
       'trauma':('s', '#2ca02c', True, 90),
       'neuro': ('^', '#ff7f0e', True, 110),
       'biom':  ('s', '#9467bd', True, 90),
       'read':  ('*', '#d62728', True, 200),
       'ct1':   ('D', '#d62728', True, 95),
       'ct0':   ('D', '#d62728', False, 95)}
ORDER = ['demo', 'info', 'trauma', 'neuro', 'read', 'ct1', 'ct0', 'biom']
T_MAX = 72

fig, ax = plt.subplots(figsize=(13.5, 4.6))
for k, p in enumerate(pats):
    i = row_of[p]; y = len(pats) - 1 - k
    evts = []
    if not mi['demographic_missing'].values[i]: evts.append((0.0, 'demo'))
    if not mi['info_adm_missing'].values[i]:    evts.append((0.0, 'info'))
    if not mi['trauma_event_missing'].values[i]:evts.append((0.0, 'trauma'))
    for m, t in (('neuro_preH', 0.0), ('neuro_adm', 0.0),
                 ('neuro_24h', 24.0), ('neuro_48h', 48.0)):
        if not mi[f'{m}_missing'].values[i]: evts.append((t, 'neuro'))
    if not mi['ct_read_adm_missing'].values[i]: evts.append((0.0, 'read'))
    for _, r in ev[ev['account_id'] == p].iterrows():
        evts.append((max(float(r['t_hours']), 0.0), 'ct1' if r['segmented'] else 'ct0'))
    for m in ('biom_adm', 'biom_5day'):
        if not mi[f'{m}_missing'].values[i]:
            evts.append((max(float(tb[m][i]), 0.0), 'biom'))
    evts = [e for e in evts if e[0] <= T_MAX]
    evts.sort(key=lambda e: (e[0], ORDER.index(e[1])))
    # spread co-timed events as adjacent tokens
    xs, last_t, last_x = [], None, -99
    for t, g in evts:
        x = t if (last_t is None or t != last_t) else last_x + 1.6
        xs.append(x); last_t, last_x = t, x
    ax.plot([min(xs) - 1, T_MAX + 2], [y, y], color='gray', lw=1.0, alpha=0.5, zorder=1)
    for (t, g), x in zip(evts, xs):
        mk, c, filled, s = STY[g]
        ax.scatter([x], [y], marker=mk, s=s, facecolor=c if filled else 'white',
                   edgecolor='black' if filled else c, linewidth=0.8 if filled else 1.5, zorder=3)
    lab = str(mi['label'].values[i])
    ax.text(T_MAX + 5, y, lab, va='center', fontsize=11, fontweight='bold')
ax.set_yticks(range(len(pats)))
ax.set_yticklabels(['Patient 3', 'Patient 2', 'Patient 1'], fontsize=10)
ax.set_xticks(np.arange(0, T_MAX + 1, 12))
ax.set_xlabel('hours from ICU admission (validated event times; first 72 h shown)')
for x in np.arange(0, T_MAX + 1, 12):
    ax.axvline(x, color='gray', alpha=0.15, lw=0.8, zorder=0)
ax.set_xlim(-3, 101); ax.set_ylim(-0.7, len(pats) - 0.3)
leg = [Line2D([], [], marker='o', color='w', markerfacecolor='#1f77b4', markeredgecolor='k', markersize=9, label='demographic'),
       Line2D([], [], marker='o', color='w', markerfacecolor='#17becf', markeredgecolor='k', markersize=9, label='info adm'),
       Line2D([], [], marker='s', color='w', markerfacecolor='#2ca02c', markeredgecolor='k', markersize=9, label='trauma'),
       Line2D([], [], marker='^', color='w', markerfacecolor='#ff7f0e', markeredgecolor='k', markersize=9, label='neuro (GCS)'),
       Line2D([], [], marker='s', color='w', markerfacecolor='#9467bd', markeredgecolor='k', markersize=9, label='biom (drawn time)'),
       Line2D([], [], marker='*', color='w', markerfacecolor='#d62728', markeredgecolor='k', markersize=13, label='CT read (adm)'),
       Line2D([], [], marker='D', color='w', markerfacecolor='#d62728', markeredgecolor='k', markersize=9, label='CT scan (segmented)'),
       Line2D([], [], marker='D', color='w', markerfacecolor='white', markeredgecolor='#d62728', markersize=9, label='CT scan (unsegmented)')]
ax.legend(handles=leg, loc='upper center', bbox_to_anchor=(0.5, -0.17), fontsize=9.5, ncol=4, framealpha=0.95)
plt.tight_layout()
out = FIGURES + 'patient_timeline_macro'
for ext in ('png', 'pdf'):
    plt.savefig(f'{out}.{ext}', dpi=150, bbox_inches='tight')
print('saved', out + '.png/.pdf')
