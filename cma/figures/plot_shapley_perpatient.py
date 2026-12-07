# ============================================================
# Fig. 3 (per-patient version) -- exact Shapley value of each modality on
# held-out centres with a PER-PATIENT proper scoring rule, so that the
# value of a coalition is an average over patients, every patient gets a
# Shapley vector, and any subgroup value is a mean with a standard error.
#   score_i(S) = 1 - E_p[|class - y_i|] / 3   (bounded ordinal score, in [0,1])
#   (MD_SCORE=loglik switches to log p(y_i | S))
# 7-player game over tokenizer families (2^7 coalitions), one frozen reader
# (<OUT>/model_moddrop.pt; MD_MODE / MD_SPLIT / MD_TEST_RATIO as usual).
# Solid bar: mean phi over all held-out patients. Dashed light-blue bar:
# mean phi over the held-out patients in whom the modality was measured.
# Error bars: +-1 SE over patients.
# OUTPUT: figures/fig3_shapley_perpatient<SUFFIX>.png/.pdf, <OUT>/perpatient_shapley.csv,
#         <OUT>/perpatient_phi_matrix.npz (per-patient Shapley matrix + subgroup masks)
# ============================================================
import os, json, math
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cma.core import moddrop_experiment as E

OUT = E.OUT; EV = E.EV_TYPES; N = len(EV)
SCORE = os.environ.get('MD_SCORE', 'ordinal')
TWIN = os.environ.get('MD_FIG3_TWIN', 'partial')     # 'partial': dashed bar only where phi_present != phi_all | 'all': every family
REPLOT = os.environ.get('MD_FIG3_REPLOT', '0') == '1' # 1: skip the 2^G coalition pass, plot from <OUT>/perpatient_shapley_<SCORE>.csv
GROUPS = E.GROUPS
LABEL = dict(E.FAMILY_LABEL, **{k: v for k, v in {'gcs': 'GCS\n(pre-hosp\nto 48 h)', 'biom_neuro': 'Neuro\nbiomarkers\n(adm + day 5)',
                                               'biom_infl': 'Inflammatory\nbiomarkers\n(adm + day 5)', 'pre_ICU': 'Pre-ICU\ncourse',
                                               'administr_info_adm': 'Administrative\nrecord', 'clin_info_adm': 'Clinical\nadmission\nrecord',
                                               'ct_read_adm': 'Structured\nCT reading', 'ct_events': 'CT scans\n(archived)'}.items() if k in GROUPS})
GB = [sum(1 << EV.index(m) for m in ms) for ms in GROUPS.values()]; G = len(GB)
fact = [math.factorial(k) for k in range(G + 1)]
S_of = lambda T: sum(GB[g] for g in range(G) if (T >> g) & 1)

if REPLOT:
    df = pd.read_csv(OUT + f'perpatient_shapley_{SCORE}.csv'); y = E.y_model[E.idx_test]
    E.log(f'replot from {OUT}perpatient_shapley_{SCORE}.csv (TWIN={TWIN})')
else:
  model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
  model.load_state_dict(torch.load(OUT + 'model_moddrop.pt', map_location='cpu')); model.eval()
  rows = E.idx_test
  modR, tR, fR, nR, y = E.X6_mod[rows], E.X6_t[rows], E.X6_f[rows], E.X6_nan[rows], E.y_model[rows]
  K = np.arange(E.N_CLASSES)

  @torch.no_grad()
  def proba(bits):
      keep = np.array([(bits >> i) & 1 for i in range(N)], bool)
      modc = np.where((modR >= 0) & keep[np.maximum(modR, 0)], modR, -1)
      out = []
      for b in range(0, len(modc), 1024):
          lg = model(E._T6(modc[b:b + 1024], torch.long), E._T6(tR[b:b + 1024]),
                     E._T6(fR[b:b + 1024]), E._T6(nR[b:b + 1024]))
          out.append(torch.softmax(lg, -1).numpy())
      return np.concatenate(out)

  def score(p):
      if SCORE == 'loglik':
          return np.log(p[np.arange(len(y)), y] + 1e-9)
      return 1 - (p * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)

  E.log(f'per-patient coalition scores ({SCORE}), 2^{G} family coalitions on n={len(y)} ...')
  S = {T: score(proba(S_of(T))) for T in range(1 << G)}
  PHI = np.zeros((len(y), G))
  for g in range(G):
      for T in range(1 << G):
          if (T >> g) & 1:
              continue
          k = bin(T).count('1')
          PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (S[T | (1 << g)] - S[T])
  FULL = (1 << G) - 1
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
  df.to_csv(OUT + f'perpatient_shapley_{SCORE}.csv', index=False)
  np.savez(OUT + f'perpatient_phi_matrix_{SCORE}.npz', phi=PHI, y=y, idx_test=rows, groups=list(GROUPS),
           **{f'present_{g}': present[g] for g in GROUPS})
  E.log(f'v(full)={S[FULL].mean():.3f}  v(empty)={S[0].mean():.3f}')
  E.log(df.round(3).to_string(index=False))

# ---- plot ------------------------------------------------------------------
INK, INK2, GRID = '#1f1f1f', '#52514e', '#e3e2df'
TEAL, BLUE, BLUE_EDGE = '#3f6e6e', '#9ecae1', '#2b6a9a'
fmt = lambda v: f'{v:+.3f}'
W, GAP = 0.36, 0.04
fig, ax = plt.subplots(figsize=(8.4 + 1.1 * max(0, G - 7), 4.9), dpi=200)
x = np.arange(len(df), dtype=float)
va, vp = df.phi_all.values, df.phi_present.values
same = (np.abs(va - vp) < 5e-4) if TWIN == 'partial' else np.zeros(len(df), bool)   # 'partial': one bar for always-present families
xa = np.where(same, x, x - W / 2 - GAP / 2); xp = x + W / 2 + GAP / 2
ax.bar(xa, np.maximum(va, 0), W, color=TEAL, linewidth=0, zorder=2, label=f'all held-out patients (n = {len(y)})')
ax.errorbar(xa, va, yerr=df.se_all.values, fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2, zorder=3)
ax.bar(xp[~same], np.maximum(vp[~same], 0), W, facecolor=BLUE, edgecolor=BLUE_EDGE, linewidth=1.1,
       linestyle=(0, (3, 2)), zorder=2, label='held-out patients in whom the modality was measured')
ax.errorbar(xp[~same], vp[~same], yerr=df.se_present.values[~same], fmt='none', ecolor=BLUE_EDGE, elinewidth=0.9, capsize=2, zorder=3)
ymax = (np.maximum(va, vp) + np.nan_to_num(np.maximum(df.se_all.values, df.se_present.values))).max()
for xi, xai, sm, r in zip(x, xa, same, df.itertuples()):
    top_a = max(r.phi_all, 0) + r.se_all
    ax.text(xai, top_a + ymax * 0.02, fmt(r.phi_all), ha='center', va='bottom', fontsize=7.5, color=INK2)
    if not sm:
        ax.text(xi + W / 2 + GAP / 2, max(r.phi_present, 0) + (r.se_present if np.isfinite(r.se_present) else 0) + ymax * 0.02,
                fmt(r.phi_present), ha='center', va='bottom', fontsize=7.5, color=BLUE_EDGE, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([LABEL[r.modality] + ('' if sm else f'\nn = {r.n_present}') for r, sm in zip(df.itertuples(), same)],
                   fontsize=7.5, color=INK, linespacing=1.15)
ax.set_xlim(-0.6, len(df) - 0.4)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_ylim(min(0, (vp - np.nan_to_num(df.se_present.values)).min() * 1.3), ymax * 1.22)
ax.set_ylabel('Shapley value (per-patient ordinal score)' if SCORE == 'ordinal' else 'Shapley value (per-patient log-likelihood)',
              fontsize=9, color=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.spines['bottom'].set_color(GRID)
ax.tick_params(axis='both', length=0, labelsize=8, colors=INK2)
ax.legend(fontsize=7.5, frameon=False, loc='upper right')
plt.tight_layout()
base = E.FIGURES + f'fig3_shapley_perpatient{"" if SCORE == "ordinal" else "_" + SCORE}{"_twin" if TWIN == "all" else ""}{E.SUFFIX}'
for ext in ('png', 'pdf'):
    plt.savefig(f'{base}.{ext}', dpi=200, bbox_inches='tight')
E.log(f'saved {base}.png/.pdf')
