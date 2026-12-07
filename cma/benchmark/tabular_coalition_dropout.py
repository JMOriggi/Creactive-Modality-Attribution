# ============================================================
# Non-circular test of the removal-operator argument: give the tabular
# baselines the SAME coalition-dropout training the transformer gets, in their
# own missing code, and ask whether masking then matches their own
# remove-and-retrain reference (tab_xgb_S*/tab_neumiss_S*).
#   XGBoost : training set augmented with K dropout copies per patient
#             (Shapley-kernel coalition over the families present; dropped
#             families' columns set to -1), 500 rounds as in the benchmark.
#   NeuMiss : coalition dropout drawn fresh every epoch (NaN columns), p=0.5.
# Masked game on held-out centres with the native code; same metrics as
# masking_operators.py. OUTPUT: retrain_coalitions<SUFFIX>/tabular_coalition_dropout.{csv,txt}
# ============================================================
import os, glob, math
import numpy as np, pandas as pd, torch, torch.nn as nn
from xgboost import XGBClassifier
from scipy.stats import spearmanr
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E
from cma.retrain import retrain_coalitions_tabular as Tb

GROUPS = Tb.GROUPS; G = len(GROUPS); NC = 1 << G; fact = [math.factorial(k) for k in range(G + 1)]
fams = list(GROUPS); col_fam = Tb.col_fam
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
rows = E.idx_test; y = E.y_model[rows]; n = len(y); K = np.arange(E.N_CLASSES)
score = lambda P: 1 - (P * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)
mi = E.model_index
P_DROP = float(os.environ.get('TD_P', '0.5')); K_AUG = int(os.environ.get('TD_K', '8')); SEED = 42
lines = []
def say(s=''):
    print(s); lines.append(s)

def shap(Smat):
    PHI = np.zeros((Smat.shape[1], G))
    for g in range(G):
        for T in range(NC):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (Smat[T | (1 << g)] - Smat[T])
    return PHI

def load_ref(pat):
    R = {}
    for f in sorted(glob.glob(RD + pat)):
        z = np.load(f); R.setdefault(int(z['T']), []).append(z['ordinal'])
    assert len(R) == NC
    return np.stack([np.mean(R[T], 0) for T in range(NC)])
REF = {'XGBoost': load_ref('tab_xgb_S*_seed*.npz'), 'NeuMiss': load_ref('tab_neumiss_S*_seed*.npz')}

# family presence per patient (a family is "present" if any of its events is)
present = np.stack([np.any([~mi[f'{m}_missing'].values for m in ms], 0) for ms in GROUPS.values()], 1)  # (N, G)

def coalition_mask(idx, rng, p):
    """Boolean (len(idx), n_cols) mask of columns to REMOVE under Shapley-kernel coalition dropout."""
    kill = np.zeros((len(idx), Tb.X_tab.shape[1]), bool)
    for r, i in enumerate(idx):
        if rng.random() >= p: continue
        pres = np.where(present[i])[0]
        if len(pres) == 0 or (len(pres) <= 1 and not E.EMPTY_COALITION): continue
        k = int(rng.integers(0 if E.EMPTY_COALITION else 1, len(pres) + 1))   # same kernel as the transformer's coalition dropout
        keep = rng.choice(pres, size=k, replace=False)
        drop_f = [fams[g] for g in pres if g not in keep]
        kill[r] = np.isin(col_fam, drop_f)
    return kill

# ---------------- XGBoost with augmented coalition training ----------------
rng = np.random.default_rng(SEED)
Xa, ya, wa = [], [], []
for rep in range(K_AUG):
    X = Tb.X_tab[E.idx_train].copy()
    X[coalition_mask(E.idx_train, rng, P_DROP if rep > 0 else 0.0)] = -1.0   # copy 0 = clean data
    Xa.append(X); ya.append(E.y_model[E.idx_train]); wa.append(Tb.sw)
Xa, ya, wa = np.concatenate(Xa), np.concatenate(ya), np.concatenate(wa)
xgb = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    tree_method='hist', n_jobs=8, random_state=SEED)
xgb.fit(Xa, ya, sample_weight=wa)
qwk_full = E._qwk9(y, xgb.predict_proba(Tb.X_tab[rows]).argmax(1))
say(f'XGBoost + coalition dropout (K={K_AUG}, p={P_DROP}): test QWK full input = {qwk_full:.3f}')
SPLITS = {'train': E.idx_train, 'val': E.idx_val, 'test': E.idx_test}
def full_metrics(name, pfun):
    say(f'  {name} full-input metrics (QWK / macro AUC): ' + '  '.join(
        f"{sp}={E._qwk9(E.y_model[ii], pfun(ii).argmax(1)):.3f} / {E._mauc(E.y_model[ii], pfun(ii)):.3f}" for sp, ii in SPLITS.items()))
full_metrics('XGBoost + coalition dropout', lambda ii: xgb.predict_proba(Tb.X_tab[ii]))

# ---------------- NeuMiss with on-the-fly coalition dropout ----------------
torch.manual_seed(SEED); np.random.seed(SEED); rng = np.random.default_rng(SEED)
nf = Tb.X_nan.shape[1]
net = Tb.NeuMissNet(nf, n_classes=E.N_CLASSES)
Xt_all = torch.as_tensor(Tb.X_nan); Yt = torch.as_tensor(E.y_model, dtype=torch.long)
w = torch.as_tensor(Tb.cw, dtype=torch.float32); lossf = nn.CrossEntropyLoss(weight=w / w.mean())
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
@torch.no_grad()
def proba(ii, X=None):
    net.eval(); return torch.softmax(net((Xt_all if X is None else X)[ii]), -1).numpy()
best, badn, sd = -9, 0, None
for ep in range(100):
    net.train(); perm = np.random.permutation(E.idx_train)
    Xep = Tb.X_nan[E.idx_train].copy(); Xep[coalition_mask(E.idx_train, rng, P_DROP)] = np.nan
    Xep = torch.as_tensor(Xep); pos = {i: r for r, i in enumerate(E.idx_train)}
    for b0 in range(0, len(perm), 128):
        ii = perm[b0:b0 + 128]; rr = [pos[i] for i in ii]
        loss = lossf(net(Xep[rr]), Yt[ii]); opt.zero_grad(); loss.backward(); opt.step()
    q = E._cks(E.y_model[E.idx_val], proba(E.idx_val).argmax(1), weights='quadratic', labels=list(range(E.N_CLASSES)))
    if q > best + 1e-4: best, badn, sd = q, 0, {k: v_.detach().clone() for k, v_ in net.state_dict().items()}
    else: badn += 1
    if badn >= 15: break
net.load_state_dict(sd)
say(f'NeuMiss + coalition dropout (p={P_DROP}): val QWK {best:.3f}, test QWK full input = {E._qwk9(y, proba(rows).argmax(1)):.3f}')
full_metrics('NeuMiss + coalition dropout', lambda ii: proba(ii))

# ---------------- masked games with the native code ----------------
def game(which):
    out = np.zeros((NC, n))
    for T in range(NC):
        fs = [g for gi, g in enumerate(GROUPS) if (T >> gi) & 1]
        kill = ~np.isin(col_fam, fs)
        if which == 'XGBoost':
            X = Tb.X_tab[rows].copy(); X[:, kill] = -1.0; P = xgb.predict_proba(X)
        else:
            X = Tb.X_nan[rows].copy(); X[:, kill] = np.nan
            with torch.no_grad():
                net.eval(); P = torch.softmax(net(torch.as_tensor(X, dtype=torch.float32)), -1).numpy()
        out[T] = score(P)
    return out

res = []
for which in ('XGBoost', 'NeuMiss'):
    S = game(which); v, vr = S.mean(1), REF[which].mean(1); d = v - vr
    phi, phir = shap(S).mean(0), shap(REF[which]).mean(0)
    res.append({'model': which, 'training': 'coalition dropout', 'operator': 'native code', 'v_full': v[-1], 'v_empty': v[0],
                'MAE': np.abs(d).mean(), 'bias': d.mean(), 'spearman_v': spearmanr(v, vr)[0], 'shapley_L1': np.abs(phi - phir).sum(),
                'rank_rho': spearmanr(phi, phir)[0], 'worst': fams[int(np.abs(phi - phir).argmax())], 'worst_d': float((phi - phir)[np.abs(phi - phir).argmax()])})
    say(f'\n{which} + coalition dropout, masked with native code vs its retrain reference:')
    say(pd.DataFrame({'retrain': phir, 'masked (coal. dropout)': phi}, index=fams).round(4).to_string())
res = pd.DataFrame(res); res.to_csv(RD + 'tabular_coalition_dropout.csv', index=False)
say('\n' + res.round(4).to_string(index=False))
say('(for reference, no dropout from operators_agreement.csv: XGBoost -1  L1=0.135 rho=0.64 MAE=0.027; NeuMiss NaN  L1=0.112 rho=0.64 MAE=0.068)')
open(RD + 'tabular_coalition_dropout.txt', 'w').write('\n'.join(lines))
