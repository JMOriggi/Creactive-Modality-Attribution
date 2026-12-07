# ============================================================
# Redundancy: pairwise Shapley interaction index between families and the
# "hidden signal" phi_{-s} (Shapley value in the game without the strongest
# substitute s), for the masked coalition-dropout reader (per-patient ordinal
# score) and for the remove-and-retrain reference. Also the same table in
# test-QWK units from the cached family coalition values of plot_shapley_fig3.py.
# OUTPUT: <OUT>/check_redundancy_report.txt, interaction_matrix_*.csv, hidden_signal_*.csv
# ============================================================
import os, json, math
import numpy as np, pandas as pd
from cma.core import game_utils as U
from cma.core.game_utils import E, GROUPS, fams, G, NC, rows

lines = []
def say(s=''):
    print(s); lines.append(s)

def table(S, tag):
    PHI = U.shap(S).mean(0)
    I = np.zeros((G, G))
    for i in range(G):
        for j in range(i + 1, G):
            I[i, j] = I[j, i] = U.interaction(S, i, j).mean()
    Idf = pd.DataFrame(I, index=fams, columns=fams); Idf.to_csv(E.OUT + f'interaction_matrix_{tag}.csv')
    say(f'\n-- {tag}: pairwise interaction index (negative = substitutes) --'); say(Idf.round(3).to_string())
    rowsT = []
    for g in range(G):
        s = int(np.argmin(I[g])); phi_s = U.shap_without(S, s).mean(0)[g]
        rowsT.append({'family': fams[g], 'phi': PHI[g], 'substitute': fams[s], 'I': I[g, s], 'phi_minus_s': phi_s,
                      'gain': phi_s - PHI[g], 'gain_pct': 100 * (phi_s - PHI[g]) / PHI[g] if abs(PHI[g]) > 1e-9 else np.nan})
    H = pd.DataFrame(rowsT).sort_values('phi', ascending=False); H.to_csv(E.OUT + f'hidden_signal_{tag}.csv', index=False)
    say(f'-- {tag}: hidden signal (phi in the game without the strongest substitute) --'); say(H.round(3).to_string(index=False))

model = U.load_model(E.OUT + 'model_moddrop.pt')
table(U.masked_scores(model), 'masked_ordinal')
if os.path.exists(U.RD) and len(os.listdir(U.RD)) >= NC:
    try: table(U.load_retrain(), 'retrain_ordinal')
    except AssertionError as e: say(f'(retrain reference incomplete: {e})')
cache = E.OUT + 'fig3_coalition_values.npz'
if os.path.exists(cache):
    V = np.load(cache)['V_all']                      # test-QWK value of every family coalition (not per patient)
    table(V[:, None], 'masked_qwk')
open(E.OUT + 'check_redundancy_report.txt', 'w').write('\n'.join(lines))
say('done')
