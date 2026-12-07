# ============================================================
# Reviewer checks on the partially-available modalities (held-out centres,
# per-patient ordinal score, frozen coalition-dropout transformer; families
# and split from moddrop_experiment, MD_TAG / MD_MODE / MD_SPLIT).
#  (1) availability identity  phi_all = pi * phi_present  (absent patients have
#      phi == 0 exactly) for every family that is not always present, and the
#      phi of EVERY family on that same subgroup (common-subgroup comparison).
#  (4) landmark / immortal time: biomarker phi split by admission-only vs
#      admission + day-5 draw; the whole game re-run with every day-5 token
#      deleted (the biomarker families then = admission draw only).
#  (3) presence game: Shapley over the families of a presence-only logistic
#      regression (indicators + unscored-field counts, no clinical value)
#      = per-family value of EXISTENCE as opposed to value of content.
# INPUT : <OUT>/perpatient_phi_matrix_ordinal.npz (plot_shapley_perpatient.py)
# OUTPUT: <OUT>/check_biomarkers_report.txt, presence_game_shapley.csv,
#         presence_game_scores.npz, perpatient_shapley_no5day.csv
# ============================================================
import numpy as np, pandas as pd
from cma.core import game_utils as U
from cma.core.game_utils import E, GROUPS, fams, G, rows, y, n, mi

lines = []
def say(s=''):
    print(s); lines.append(s)
z = np.load(E.OUT + 'perpatient_phi_matrix_ordinal.npz')
PHI = z['phi']; assert list(z['groups']) == fams
present = {g: E.family_present(g, rows) for g in GROUPS}

# ---------------- (1) availability identity + common-subgroup phi ----------------
say('== (1) availability identity: phi_all = pi * phi_present (families not always present) ==')
for g, pm in present.items():
    if pm.all(): continue
    gi = fams.index(g)
    say(f'  {g:20s} pi={pm.mean():.3f}  phi_all={PHI[:, gi].mean():+.4f}  phi_present(n={pm.sum()})={PHI[pm, gi].mean():+.4f} '
        f'+- {U.se(PHI[pm, gi]):.4f}  pi*phi_present={pm.mean() * PHI[pm, gi].mean():+.4f}  max|phi| on absent={np.abs(PHI[~pm, gi]).max():.1e}')
    t = pd.DataFrame({'phi_all': PHI.mean(0), f'phi_on_{g}_present': PHI[pm].mean(0),
                      'se_on_present': PHI[pm].std(0, ddof=1) / np.sqrt(pm.sum()), f'phi_on_{g}_absent': PHI[~pm].mean(0)},
                     index=fams).sort_values(f'phi_on_{g}_present', ascending=False)
    say(t.round(4).to_string())
    say(f'  sum phi (= v(full)-v(empty)) on present={PHI[pm].sum(1).mean():.4f} vs absent={PHI[~pm].sum(1).mean():.4f}\n')

# ---------------- (4) landmark: adm-only vs adm+day5; delete all day-5 tokens ----------------
say('== (4) landmark / immortal time (day-5 draws) ==')
day5 = [m for m in E.EV_TYPES if m.endswith('_5day')]
adm_ev = [m[:-5] + '_adm' for m in day5]
any_adm = np.any([~mi[f'{m}_missing'].values[rows] for m in adm_ev], 0)
any_d5 = np.any([~mi[f'{m}_missing'].values[rows] for m in day5], 0)
biom_fams = [g for g in fams if g.startswith('biom')]
for name, sel in (('adm+day5', any_adm & any_d5), ('adm only', any_adm & ~any_d5), ('day5 only', ~any_adm & any_d5)):
    if sel.sum():
        say(f'  {name:10s} n={sel.sum():4d}  class dist={np.round(np.bincount(y[sel], minlength=4) / sel.sum(), 3)}  '
            + '  '.join(f'phi_{g}={PHI[sel, fams.index(g)].mean():+.4f}+-{U.se(PHI[sel, fams.index(g)]):.4f}' for g in biom_fams))
modR = E.X6_mod[rows].copy(); n_del = 0
for m in day5:
    k5 = E._tid[m]; n_del += int((modR == k5).sum()); modR[modR == k5] = -1
say(f'  deleted {n_del} day-5 tokens ({", ".join(day5)}); biomarker families are now the admission draw only')
model = U.load_model(E.OUT + 'model_moddrop.pt')
S5 = U.masked_scores(model, modR); PHI5 = U.shap(S5)
say(f'  v(full) without day-5 tokens = {S5[-1].mean():.4f}  (with: {PHI.sum(1).mean() + S5[0].mean():.4f});  v(empty)={S5[0].mean():.4f}')
tab4 = pd.DataFrame({'phi_all_with_day5': PHI.mean(0), 'phi_all_no_day5': PHI5.mean(0),
                     'phi_drawn_with_day5': PHI[any_adm].mean(0), 'phi_drawn_no_day5': PHI5[any_adm].mean(0),
                     'se_drawn_no_day5': PHI5[any_adm].std(0, ddof=1) / np.sqrt(any_adm.sum())}, index=fams)
say(f'\n  Shapley with vs without the day-5 draw (drawn = admission draw present, n={any_adm.sum()}):')
say(tab4.round(4).to_string()); tab4.to_csv(E.OUT + 'perpatient_shapley_no5day.csv')
say(f'  ranking on the {any_adm.sum()} drawn patients without day-5 tokens: ' + ' > '.join(tab4['phi_drawn_no_day5'].sort_values(ascending=False).index))

# ---------------- (3) presence game ----------------
say('\n== (3) presence game: presence-only logistic regression, Shapley over the families ==')
Sp, cols = U.presence_game(); PHIp = U.shap(Sp)
np.savez(E.OUT + 'presence_game_scores.npz', S=Sp, groups=fams)
say(f'  presence-only: v(full)={Sp[-1].mean():.4f}  v(empty)={Sp[0].mean():.4f}  total={Sp[-1].mean() - Sp[0].mean():.4f}  '
    f'(value game total: {PHI.sum(1).mean():.4f})')
tabp = pd.DataFrame({'phi_presence': PHIp.mean(0), 'se': PHIp.std(0, ddof=1) / np.sqrt(n), 'phi_value_game': PHI.mean(0),
                     'n_indicators': [len(cols[g]) for g in fams]}, index=fams)
tabp['content_lower_bound'] = tabp['phi_value_game'] - tabp['phi_presence']
say(tabp.sort_values('phi_presence', ascending=False).round(4).to_string())
tabp.to_csv(E.OUT + 'presence_game_shapley.csv')
open(E.OUT + 'check_biomarkers_report.txt', 'w').write('\n'.join(lines))
say('done')
