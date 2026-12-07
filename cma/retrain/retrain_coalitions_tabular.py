# ============================================================
# Remove-and-retrain modality game for the tabular baselines (XGBoost, NeuMiss).
# Same 2^7 family coalitions, same split, same per-patient ordinal score as
# retrain_coalitions.py. X_tab is rebuilt exactly as notebook Section 2
# (every field of every modality, min-max on train, missing = -1 / NaN for
# NeuMiss); "remove family" = drop its columns and retrain. The empty
# coalition is the class-weighted prior (uniform under balanced weights).
#   RC_MODELS  comma list of xgb,neumiss (default both)
#   RC_SEEDS   default "42,43";  RC_CHUNK "k/K"
# OUTPUT: retrain_coalitions<SUFFIX>/tab_<model>_S{S:03d}_seed{sd}.npz
# ============================================================
import os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from xgboost import XGBClassifier
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

MODELS = os.environ.get('RC_MODELS', 'xgb,neumiss').split(',')
SEEDS = [int(x) for x in os.environ.get('RC_SEEDS', '42,43').split(',')]
k_chunk, K_chunk = [int(x) for x in os.environ.get('RC_CHUNK', '0/1').split('/')]
GROUPS = E.GROUPS                      # tokenizer families = players (7 published; 10 under MD_TAG=GN)
fam_of = E.FAMILY_OF
G = len(GROUPS); OUTD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'; os.makedirs(OUTD, exist_ok=True)
mi, md, MOD = E.model_index, E.modality_data, E.MODALITIES
idx_train, idx_val, idx_test, y = E.idx_train, E.idx_val, E.idx_test, E.y_model
NCL = E.N_CLASSES; K = np.arange(NCL); yt = y[idx_test]

# ---- X_tab exactly as notebook Section 2 ---------------------------------------
_acct = mi[['account_id']]; blocks, names = [], []
for m in E.MODALITY_ORDER:
    if MOD[m].get('long_format'):
        blk = _acct.merge(mi[['account_id', f'{m}_n_cts', f'{m}_n_cts_segmented']], on='account_id', how='left')
        mc = [f for f in MOD[m]['fields'] if f not in ('t_hours', 'segmented', 't_known')]
        if mc:
            segf = md[m][md[m]['segmented'] == 1].sort_values('t_hours').groupby('account_id')[mc].first().reset_index()
            blk = blk.merge(segf, on='account_id', how='left')
        blk = blk.drop(columns='account_id')
    else:
        blk = _acct.merge(md[m][['account_id'] + MOD[m]['fields']], on='account_id', how='left').drop(columns='account_id')
    blk.columns = [f'{m}::{c}' for c in blk.columns]; blocks.append(blk); names += list(blk.columns)
v = pd.concat(blocks, axis=1).astype(float).values
lo = np.nanmin(np.where(np.isnan(v[idx_train]), np.inf, v[idx_train]), 0)
hi = np.nanmax(np.where(np.isnan(v[idx_train]), -np.inf, v[idx_train]), 0)
bad = ~np.isfinite(lo); lo, hi = np.where(bad, 0.0, lo), np.where(bad, 1.0, hi)
Xn = np.clip((v - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
X_tab = np.where(np.isnan(v), -1.0, Xn); X_nan = np.where(np.isnan(v), np.nan, Xn).astype(np.float32)
col_fam = np.array([fam_of[c.split('::')[0]] for c in names])
assert set(col_fam) == set(GROUPS), set(col_fam) ^ set(GROUPS)
E.log(f'X_tab {X_tab.shape}; columns per family: ' + ', '.join(f'{g}={int((col_fam == g).sum())}' for g in GROUPS))
cnt = np.bincount(y[idx_train], minlength=NCL).astype(float)
cw = len(idx_train) / (NCL * np.maximum(cnt, 1)); sw = cw[y[idx_train]]
prior = cw * cnt / (cw * cnt).sum()          # class-weighted prior (empty coalition)

def fit_xgb(cols, seed):
    clf = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        tree_method='hist', n_jobs=4, random_state=seed)
    clf.fit(X_tab[idx_train][:, cols], y[idx_train], sample_weight=sw)
    return clf.predict_proba(X_tab[idx_test][:, cols]), np.nan, -1, clf

class NeuMissBlock(nn.Module):
    def __init__(s, nf, depth):
        super().__init__(); s.depth = depth; s.mu = nn.Parameter(torch.zeros(nf)); s.lin = nn.Linear(nf, nf, bias=False)
    def forward(s, x):
        m = torch.isnan(x); h = torch.nan_to_num(x) - (~m) * s.mu; skip = h
        for _ in range(s.depth): h = s.lin(h) * (~m) + skip
        return h
class NeuMissNet(nn.Module):
    def __init__(s, nf, depth=10, width=128, n_classes=4):
        super().__init__(); s.block = NeuMissBlock(nf, depth)
        s.mlp = nn.Sequential(nn.Linear(nf, width), nn.ReLU(), nn.Linear(width, n_classes))
    def forward(s, x): return s.mlp(s.block(x))

def fit_neumiss(cols, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = NeuMissNet(len(cols), n_classes=NCL)
    Xt = torch.as_tensor(X_nan[:, cols]); Yt = torch.as_tensor(y, dtype=torch.long)
    w = torch.as_tensor(cw, dtype=torch.float32); lossf = nn.CrossEntropyLoss(weight=w / w.mean())
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    @torch.no_grad()
    def proba(ii): net.eval(); return torch.softmax(net(Xt[ii]), -1).numpy()
    best, badn, sd, bep = -9, 0, None, -1
    for ep in range(100):
        net.train(); perm = np.random.permutation(idx_train)
        for b0 in range(0, len(perm), 128):
            ii = perm[b0:b0 + 128]; loss = lossf(net(Xt[ii]), Yt[ii]); opt.zero_grad(); loss.backward(); opt.step()
        q = E._cks(y[idx_val], proba(idx_val).argmax(1), weights='quadratic', labels=list(range(NCL)))
        if q > best + 1e-4: best, badn, bep = q, 0, ep; sd = {k: v_.detach().clone() for k, v_ in net.state_dict().items()}
        else: badn += 1
        if badn >= 15: break
    net.load_state_dict(sd)
    return proba(idx_test), best, bep, net

FIT = {'xgb': fit_xgb, 'neumiss': fit_neumiss}

if __name__ == '__main__':
  todo = [T for T in range(1 << G) if T % K_chunk == k_chunk]
  E.log(f'tabular retrain chunk {k_chunk}/{K_chunk}: {len(todo)} coalitions x {len(SEEDS)} seeds x {MODELS}')
  for T in todo:
      fams = [g for gi, g in enumerate(GROUPS) if (T >> gi) & 1]
      cols = np.where(np.isin(col_fam, fams))[0]
      for mname in MODELS:
          for sd_ in SEEDS:
              f = OUTD + f'tab_{mname}_S{T:03d}_seed{sd_}.npz'
              if os.path.exists(f): continue
              t0 = time.time()
              if len(cols) == 0:
                  P, vq, bep = np.tile(prior, (len(idx_test), 1)), np.nan, -1
              else:
                  P, vq, bep, _ = FIT[mname](cols, sd_)
              ordinal = 1 - (P * np.abs(K[None, :] - yt[:, None])).sum(1) / (NCL - 1)
              loglik = np.log(P[np.arange(len(yt)), yt] + 1e-9); qwk = E._qwk9(yt, P.argmax(1))
              np.savez(f, T=T, seed=sd_, model=mname, n_cols=len(cols), proba=P.astype(np.float32), ordinal=ordinal,
                       loglik=loglik, qwk=qwk, val_qwk=vq, best_ep=bep)
              E.log(f'  {mname:8s} S={T:3d} {"+".join(fams) or "EMPTY":55s} seed={sd_} cols={len(cols):3d} '
                    f'test QWK={qwk:.3f} ordinal={ordinal.mean():.4f} ({time.time() - t0:.0f}s)')
  E.log('chunk done')
