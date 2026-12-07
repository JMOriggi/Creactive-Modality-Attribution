# ============================================================
# Conditional value by patient state (held-out centres split by whether the
# 48-h GCS could be scored), masked coalition-dropout reader AND the
# remove-and-retrain reference (every seed), per-patient ordinal score.
#   * headroom v(F)-v(empty), outcome mix, phi and share of headroom of EVERY
#     family in each stratum (the cross-modality control for severity)
#   * CT reading | GCS in / out of the coalition (and GCS | CT reading) per
#     stratum = does the substitution depend on the state?
#   * within-stratum noise: retrain seed-vs-seed vs masked-vs-retrain
#   * presence-game GCS value per stratum (existence vs content)
# INPUT : <OUT>/model_moddrop.pt, retrain_coalitions<SUFFIX>/S*_seed*.npz,
#         <OUT>/presence_game_scores.npz (check_biomarkers.py; recomputed if absent)
# OUTPUT: <OUT>/check_strata_report.txt, <OUT>/strata_shares.csv
# ============================================================
import os
import numpy as np, pandas as pd
from cma.core import game_utils as U
from cma.core.game_utils import E, GROUPS, fams, G, rows, y, n

lines = []
def say(s=''):
    print(s); lines.append(s)
m48 = E.gcs48_unscorable(rows)
strata = {'GCS-48h unscorable': m48, 'GCS-48h scored': ~m48}
for lab, mk in strata.items():
    say(f'{lab}: n={mk.sum()}  outcome dist (good..dead/veg)={np.round(np.bincount(y[mk], minlength=4) / mk.sum(), 3)}')

model = U.load_model(E.OUT + 'model_moddrop.pt')
S = U.masked_scores(model)
seeds = U.load_retrain(per_seed=True); Sret = np.mean(seeds, 0)
games = {'masked': S, 'retrain': Sret, **{f'retrain s{i}': s for i, s in enumerate(seeds)}}
PHI = {k: U.shap(v) for k, v in games.items()}

say('\n== per-stratum headroom ==')
for k, v in games.items():
    say(f'  {k:12s} ' + '  '.join(f'{lab}: v0={v[0][mk].mean():.3f} vF={v[-1][mk].mean():.3f} room={(v[-1][mk] - v[0][mk]).mean():.3f}' for lab, mk in strata.items()))

say('\n== Shapley value and share of headroom per family, per stratum ==')
out = []
for k in ('masked', 'retrain') + tuple(f'retrain s{i}' for i in range(len(seeds))):
    d = {}
    for lab, mk in strata.items():
        room = (games[k][-1][mk] - games[k][0][mk]).mean()
        d[f'{lab} phi'] = PHI[k][mk].mean(0); d[f'{lab} share'] = PHI[k][mk].mean(0) / room
        d[f'{lab} se'] = PHI[k][mk].std(0, ddof=1) / np.sqrt(mk.sum())
    t = pd.DataFrame(d, index=fams)
    t['share ratio unscorable/scored'] = t['GCS-48h unscorable share'] / t['GCS-48h scored share']
    say(f'\n-- {k} --'); say(t.round(3).to_string())
    t['game'] = k; out.append(t.reset_index().rename(columns={'index': 'family'}))
pd.concat(out).to_csv(E.OUT + 'strata_shares.csv', index=False)

say('\n== conditional marginals per stratum (Shapley-weighted) ==')
gi_ct, gi_gcs = fams.index('ct_read_adm'), fams.index('gcs')
for k in ('masked', 'retrain') + tuple(f'retrain s{i}' for i in range(len(seeds))):
    v = games[k]
    say(f'  {k:12s} ' + '  '.join(f'{lab}: CT|GCS in={U.cond_marginal(v, gi_ct, gi_gcs, True)[mk].mean():.4f} '
                                  f'out={U.cond_marginal(v, gi_ct, gi_gcs, False)[mk].mean():.4f}  '
                                  f'GCS|CT in={U.cond_marginal(v, gi_gcs, gi_ct, True)[mk].mean():.4f} '
                                  f'out={U.cond_marginal(v, gi_gcs, gi_ct, False)[mk].mean():.4f}' for lab, mk in strata.items()))
say('  pairwise interaction I(ct_read_adm, gcs) per stratum: ' + '  '.join(
    f'{lab}: masked={U.interaction(S, gi_ct, gi_gcs)[mk].mean():+.4f} retrain={U.interaction(Sret, gi_ct, gi_gcs)[mk].mean():+.4f}' for lab, mk in strata.items()))

say('\n== within-stratum noise: retrain seed-vs-seed vs masked-vs-retrain ==')
for lab, mk in strata.items():
    d_seed = PHI['retrain s0'][mk].mean(0) - PHI['retrain s1'][mk].mean(0) if len(seeds) >= 2 else np.full(G, np.nan)
    d_mask = PHI['masked'][mk].mean(0) - PHI['retrain'][mk].mean(0)
    vm, vr = S[:, mk].mean(1), Sret[:, mk].mean(1)
    mae_seed = np.abs(seeds[0][:, mk].mean(1) - seeds[1][:, mk].mean(1)).mean() if len(seeds) >= 2 else np.nan
    say(f'  {lab:20s} Shapley L1: seed-seed={np.nansum(np.abs(d_seed)):.4f}  masked-retrain={np.abs(d_mask).sum():.4f} '
        f'(max |d| {np.abs(d_mask).max():.4f} on {fams[np.abs(d_mask).argmax()]});  coalition MAE: seed-seed={mae_seed:.4f}  '
        f'masked-retrain={np.abs(vm - vr).mean():.4f} bias={np.mean(vm - vr):+.4f}')

say('\n== presence game vs value game, GCS per stratum ==')
pf = E.OUT + 'presence_game_scores.npz'
Sp = np.load(pf)['S'] if os.path.exists(pf) else U.presence_game()[0]
PHIp = U.shap(Sp)
for lab, mk in strata.items():
    say(f'  {lab:20s} GCS: presence={PHIp[mk, gi_gcs].mean():+.4f}  value masked={PHI["masked"][mk, gi_gcs].mean():+.4f}  '
        f'value retrain={PHI["retrain"][mk, gi_gcs].mean():+.4f}   | CT reading: presence={PHIp[mk, gi_ct].mean():+.4f}  '
        f'value masked={PHI["masked"][mk, gi_ct].mean():+.4f}  retrain={PHI["retrain"][mk, gi_ct].mean():+.4f}')
say(f'  cohort-wide GCS: presence={PHIp[:, gi_gcs].mean():+.4f}  value masked={PHI["masked"][:, gi_gcs].mean():+.4f}  retrain={PHI["retrain"][:, gi_gcs].mean():+.4f}')
open(E.OUT + 'check_strata_report.txt', 'w').write('\n'.join(lines))
say('done')
