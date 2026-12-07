# ============================================================
# GRU-D rows for the removal-operator table (tab:removal-operators).
#  stage 'retrain': remove-and-retrain reference for GRU-D over the 2^G family
#    coalitions x seeds -- "remove family" = drop its features from the grid and
#    retrain (same recipe as grud_coalition_dropout.run with p=0); the empty
#    coalition is the class-weighted prior, as for XGBoost / NeuMiss.
#    Env: RC_SEEDS (default 42,43), RC_CHUNK k/K, MD_THREADS.
#    OUTPUT: retrain_coalitions<SUFFIX>/grud_S{S:04d}_seed{sd}.npz
#  stage 'operators': frozen full GRU-D (p=0, seed 42) and coalition-dropout
#    GRU-D (p=1.0, seed 42, the Table-2 model) scored on every coalition with
#      native : features of absent families unobserved (mask 0, value 0, delta
#               recomputed -> GRU-D decays them to the train mean)
#      neg1   : features set to -1, mask 1 (placeholder passed as observed)
#      mean   : features set to the train mean, mask 1
#    and compared with the GRU-D retrain reference (MAE / bias / Shapley L1 /
#    Spearman), plus the GRU-D seed-to-seed noise floor.
#    OUTPUT: retrain_coalitions<SUFFIX>/grud_operators_report.txt, grud_operators_agreement.csv
# ============================================================
import os, sys, glob, math, time
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E
from cma.benchmark import grud_coalition_dropout as Gd

STAGE = sys.argv[1] if len(sys.argv) > 1 else 'retrain'
SEEDS = [int(x) for x in os.environ.get('RC_SEEDS', '42,43').split(',')]
k_chunk, K_chunk = [int(x) for x in os.environ.get('RC_CHUNK', '0/1').split('/')]
fams, G = Gd.fams, Gd.G; NC = 1 << G
RD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'; os.makedirs(RD, exist_ok=True)
tr, va, te = E.idx_train, E.idx_val, E.idx_test; y = E.y_model; yt = y[te]
NCL = E.N_CLASSES; K = np.arange(NCL)
score = lambda P: 1 - (P * np.abs(K[None, :] - yt[:, None])).sum(1) / (NCL - 1)
cnt = np.bincount(y[tr], minlength=NCL).astype(float)
cw = len(tr) / (NCL * np.maximum(cnt, 1)); prior = cw * cnt / (cw * cnt).sum()
fact = [math.factorial(k) for k in range(G + 1)]

def fit(cols, seed, p=0.0):
    """GRU-D on the feature subset `cols` (Gd.run recipe); returns test proba, val QWK, best epoch, net."""
    Xv, Xm = Gd.Xv[:, :, cols], Gd.Xm[:, :, cols]; Xd = Gd.deltas(Xm)
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    net = Gd.GRUD(len(cols), Gd.HID, NCL); net.x_mean = torch.as_tensor(Gd.Xmean[cols])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    col_fam = Gd.col_fam[cols]
    @torch.no_grad()
    def proba(ii, v=None, m=None, d=None):
        net.eval(); out = []
        for b in range(0, len(ii), 512):
            jj = ii[b:b + 512]
            vv, mm, dd = (Xv[jj], Xm[jj], Xd[jj]) if v is None else (v[b:b + 512], m[b:b + 512], d[b:b + 512])
            out.append(torch.softmax(net(E._T6(vv), E._T6(mm), E._T6(dd)), -1).numpy())
        return np.concatenate(out)
    best, bad, sd = -9, 0, None
    for ep in range(Gd.EPOCHS):
        net.train(); perm = np.random.permutation(tr)
        for b0 in range(0, len(perm), Gd.BATCH):
            ii = perm[b0:b0 + Gd.BATCH]; v, m = Xv[ii].copy(), Xm[ii].copy()
            if p > 0:
                kill = np.zeros((len(ii), len(cols)), bool)
                for r, i in enumerate(ii):
                    if rng.random() >= p: continue
                    pres = np.where(Gd.present[i])[0]
                    if len(pres) == 0 or (len(pres) <= 1 and not E.EMPTY_COALITION): continue
                    k = int(rng.integers(0 if E.EMPTY_COALITION else 1, len(pres) + 1))
                    keep = rng.choice(pres, size=k, replace=False)
                    kill[r] = np.isin(col_fam, [g for g in pres if g not in keep])
                kb = np.broadcast_to(kill[:, None, :], m.shape); v[kb] = 0.0; m[kb] = 0.0
            d = Xd[ii] if p == 0 else Gd.deltas(m)
            loss = E._loss6(net(E._T6(v), E._T6(m), E._T6(d)), E._T6(y[ii], torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
        q = E._cks(y[va], proba(va).argmax(1), weights='quadratic', labels=list(range(NCL)))
        if q > best + 1e-4: best, bad, sd = q, 0, {k_: v_.detach().clone() for k_, v_ in net.state_dict().items()}
        else: bad += 1
        if bad >= Gd.PATIENCE: break
    net.load_state_dict(sd)
    return proba(te), best, ep - bad, net, proba

def shap(Smat):
    PHI = np.zeros((Smat.shape[1], G))
    for g in range(G):
        for T in range(NC):
            if (T >> g) & 1: continue
            k = bin(T).count('1')
            PHI[:, g] += fact[k] * fact[G - k - 1] / fact[G] * (Smat[T | (1 << g)] - Smat[T])
    return PHI

if STAGE == 'retrain':
    todo = [T for T in range(NC) if T % K_chunk == k_chunk]
    E.log(f'GRU-D retrain chunk {k_chunk}/{K_chunk}: {len(todo)} coalitions x {len(SEEDS)} seeds')
    for T in todo:
        fam_in = [gi for gi in range(G) if (T >> gi) & 1]
        cols = np.where(np.isin(Gd.col_fam, fam_in))[0]
        for sd_ in SEEDS:
            f = RD + f'grud_S{T:04d}_seed{sd_}.npz'
            if os.path.exists(f): continue
            t0 = time.time()
            if len(cols) == 0:
                P, vq, bep = np.tile(prior, (len(te), 1)), np.nan, -1
            else:
                P, vq, bep, _, _ = fit(cols, sd_)
            ordinal = score(P); qwk = E._qwk9(yt, P.argmax(1))
            np.savez(f, T=T, seed=sd_, model='grud', n_cols=len(cols), proba=P.astype(np.float32), ordinal=ordinal,
                     qwk=qwk, val_qwk=vq, best_ep=bep)
            E.log(f'  grud S={T:4d} {"+".join(fams[g] for g in fam_in) or "EMPTY":60s} seed={sd_} cols={len(cols):3d} '
                  f'test QWK={qwk:.3f} ordinal={ordinal.mean():.4f} ({time.time() - t0:.0f}s)')
    E.log('chunk done')

elif STAGE == 'operators':
    lines = []
    def say(s=''):
        print(s, flush=True); lines.append(s)
    R = {}
    for f in sorted(glob.glob(RD + 'grud_S*_seed*.npz')):
        z = np.load(f); R.setdefault(int(z['T']), {})[int(z['seed'])] = z['ordinal']
    assert len(R) == NC, f'{len(R)} of {NC} coalitions retrained'
    REF = np.stack([np.mean(list(R[T].values()), 0) for T in range(NC)])
    seeds_ok = [s for s in SEEDS if all(s in R[T] for T in range(NC))]
    if len(seeds_ok) >= 2:
        A = np.stack([R[T][seeds_ok[0]] for T in range(NC)]); B = np.stack([R[T][seeds_ok[1]] for T in range(NC)])
        say(f'GRU-D retrain seed-to-seed noise floor: MAE={np.abs(A.mean(1) - B.mean(1)).mean():.4f}  '
            f'Shapley L1={np.abs(shap(A).mean(0) - shap(B).mean(0)).sum():.4f}')
    say(f'GRU-D retrain reference: v(full)={REF.mean(1)[-1]:.3f}  v(empty)={REF.mean(1)[0]:.3f}')
    all_cols = np.arange(Gd.F)
    models = {}
    for name, p in (('full model', 0.0), ('coalition-dropout training', 1.0)):
        t0 = time.time(); P, vq, bep, net, proba = fit(all_cols, 42, p)
        say(f'{name}: val QWK {vq:.3f} @ep {bep}, test QWK {E._qwk9(yt, P.argmax(1)):.3f} ({time.time() - t0:.0f}s)')
        models[name] = proba
    Xv_te, Xm_te = Gd.Xv[te], Gd.Xm[te]
    RUNS = {}
    for name, proba in models.items():
        for op in ('native', 'neg1', 'mean'):
            S = np.zeros((NC, len(te)))
            for T in range(NC):
                fam_in = [gi for gi in range(G) if (T >> gi) & 1]
                kill = ~np.isin(Gd.col_fam, fam_in)
                v, m = Xv_te.copy(), Xm_te.copy()
                kb = np.broadcast_to(kill[None, None, :], m.shape)
                if op == 'native':
                    v[kb] = 0.0; m[kb] = 0.0
                elif op == 'neg1':
                    v[kb] = -1.0; m[kb] = 1.0
                else:
                    v[kb] = np.broadcast_to(Gd.Xmean[None, None, :], v.shape)[kb]; m[kb] = 1.0
                S[T] = score(proba(te, v, m, Gd.deltas(m)))
            RUNS[(name, op)] = S
            say(f'  scored {name} / {op}')
    PHI_REF = shap(REF).mean(0); tab = []
    for (name, op), S in RUNS.items():
        v, vr = S.mean(1), REF.mean(1); d = v - vr; phi = shap(S).mean(0)
        tab.append({'reader': name, 'operator': op, 'v_full': v[-1], 'v_empty': v[0], 'MAE': np.abs(d).mean(), 'bias': d.mean(),
                    'max|d|': np.abs(d).max(), 'spearman_v': spearmanr(v, vr)[0], 'shapley_L1': np.abs(phi - PHI_REF).sum(),
                    'shapley_rank_rho': spearmanr(phi, PHI_REF)[0], 'worst_modality': fams[np.abs(phi - PHI_REF).argmax()]})
    tab = pd.DataFrame(tab); tab.to_csv(RD + 'grud_operators_agreement.csv', index=False)
    say('\n== GRU-D removal operators vs GRU-D remove-and-retrain reference ==')
    say(tab.round(4).to_string(index=False))
    phis = pd.DataFrame({'retrain': PHI_REF} | {f'{n} | {op}': shap(S).mean(0) for (n, op), S in RUNS.items()}, index=fams)
    phis.to_csv(RD + 'grud_operators_shapley.csv')
    say('\n== Shapley values ==\n' + phis.T.round(4).to_string())
    open(RD + 'grud_operators_report.txt', 'w').write('\n'.join(lines))
