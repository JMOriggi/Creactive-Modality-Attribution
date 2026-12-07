# ============================================================
# Shared helpers for the family-level modality game (used by the check_*.py
# scripts): exact Shapley / conditional marginals from a (2^G, n) per-patient
# score matrix, masked scores of a frozen transformer, the remove-and-retrain
# reference, and the presence-only game. Families, split and score follow
# moddrop_experiment (MD_TAG / MD_MODE / MD_SPLIT).
# ============================================================
import os, glob, math
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

GROUPS = E.GROUPS; fams = list(GROUPS); G = len(GROUPS); NC = 1 << G
EV = E.EV_TYPES; N = len(EV)
GB = [sum(1 << EV.index(m) for m in ms) for ms in GROUPS.values()]
S_of = lambda T: sum(GB[g] for g in range(G) if (T >> g) & 1)
fact = [math.factorial(k) for k in range(G + 1)]
rows = E.idx_test; y = E.y_model[rows]; n = len(y); K = np.arange(E.N_CLASSES); mi = E.model_index
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
score = lambda P: 1 - (P * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)
names = lambda T: '+'.join(g for gi, g in enumerate(GROUPS) if (T >> gi) & 1) or 'EMPTY'

def shap(S):
    """(NC, n) per-patient coalition scores -> (n, G) per-patient Shapley values."""
    PHI = np.zeros((S.shape[1], G))
    for g in range(G):
        for T in range(NC):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (S[T | (1 << g)] - S[T])
    return PHI

def cond_marginal(S, g, h, h_in):
    """Shapley-weighted marginal value of family g over coalitions with h in (h_in=True) / out; weights renormalised."""
    out = np.zeros(S.shape[1]); ws = 0.0
    for T in range(NC):
        if (T >> g) & 1 or bool((T >> h) & 1) != h_in: continue
        k = bin(T).count('1'); w = fact[k] * fact[G - k - 1] / fact[G]
        out += w * (S[T | (1 << g)] - S[T]); ws += w
    return out / ws

def interaction(S, i, j):
    """Pairwise Shapley interaction index I_ij, per patient."""
    out = np.zeros(S.shape[1])
    for T in range(NC):
        if (T >> i) & 1 or (T >> j) & 1: continue
        k = bin(T).count('1'); w = fact[k] * fact[G - k - 2] / fact[G - 1]
        out += w * (S[T | (1 << i) | (1 << j)] - S[T | (1 << i)] - S[T | (1 << j)] + S[T])
    return out

def shap_without(S, s):
    """Shapley values (n, G) in the (G-1)-player game from which family s is removed (column s = NaN)."""
    PHI = np.full((S.shape[1], G), np.nan); Gm = G - 1; f = [math.factorial(k) for k in range(G)]
    for g in range(G):
        if g == s: continue
        PHI[:, g] = 0.0
        for T in range(NC):
            if (T >> g) & 1 or (T >> s) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += f[k] * f[Gm - k - 1] / f[Gm] * (S[T | (1 << g)] - S[T])
    return PHI

def load_model(path):
    model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
    model.load_state_dict(torch.load(path, map_location='cpu')); model.eval()
    return model

def masked_scores(model, mod=None, batch=1024):
    """(NC, n) per-patient ordinal score of every family coalition by token deletion on held-out centres.
    mod: optional pre-edited (n, L) event-type matrix (e.g. with day-5 tokens deleted)."""
    modR = E.X6_mod[rows] if mod is None else mod
    tR, fR, nR = E.X6_t[rows], E.X6_f[rows], E.X6_nan[rows]
    S = np.zeros((NC, n))
    with torch.no_grad():
        for T in range(NC):
            bits = S_of(T); keep = np.array([(bits >> i) & 1 for i in range(N)], bool)
            mod_ = np.where((modR >= 0) & keep[np.maximum(modR, 0)], modR, -1); P = []
            for b in range(0, n, batch):
                lg = model(E._T6(mod_[b:b + batch], torch.long), E._T6(tR[b:b + batch]), E._T6(fR[b:b + batch]), E._T6(nR[b:b + batch]))
                P.append(torch.softmax(lg, -1).numpy())
            S[T] = score(np.concatenate(P))
    return S

def load_retrain(pattern='S*_seed*.npz', per_seed=False):
    """Remove-and-retrain reference: (NC, n) seed-averaged, or list of (NC, n) per seed."""
    R = {}
    for f in sorted(glob.glob(RD + pattern)):
        z = np.load(f); R.setdefault(int(z['T']), []).append(z['ordinal'])
    assert len(R) == NC, f'{len(R)}/{NC} coalitions in {RD}{pattern}'
    ns = min(len(v) for v in R.values())
    if per_seed:
        return [np.stack([R[T][s] for T in range(NC)]) for s in range(ns)]
    return np.stack([np.mean(R[T][:ns], 0) for T in range(NC)])

def presence_columns():
    """Presence-only indicators per family: event present, #unscored fields per event (+ CT counts)."""
    cols = {}
    for g, ms in GROUPS.items():
        c = []
        for m in ms: c += [f'{m}_missing', f'{m}_n_missing_fields']
        if g == 'ct_events': c += ['ct_events_n_cts', 'ct_events_n_cts_segmented']
        cols[g] = [x for x in c if x in mi.columns]
    return cols

def presence_game(C=1.0):
    """(NC, n) per-patient scores of a class-balanced multinomial logistic regression that sees only
    presence indicators, refitted on the training centres for every family coalition.
    The empty coalition is the class-weighted prior (uniform)."""
    cols = presence_columns()
    Xp = mi[sum(cols.values(), [])].astype(float).fillna(0).values
    colfam = np.array(sum([[g] * len(c) for g, c in cols.items()], []))
    mu, sd = Xp[E.idx_train].mean(0), Xp[E.idx_train].std(0) + 1e-9; Xp = (Xp - mu) / sd
    Sp = np.zeros((NC, n)); prior = np.ones(E.N_CLASSES) / E.N_CLASSES
    for T in range(NC):
        fs = [g for gi, g in enumerate(GROUPS) if (T >> gi) & 1]; cc = np.where(np.isin(colfam, fs))[0]
        if len(cc) == 0 or Xp[E.idx_train][:, cc].std(0).max() < 1e-6:
            P = np.tile(prior, (n, 1))
        else:
            clf = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xp[E.idx_train][:, cc], E.y_model[E.idx_train])
            P = clf.predict_proba(Xp[rows][:, cc])
        Sp[T] = score(P)
    return Sp, cols

def se(a):
    return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.nan
