# ============================================================
# GRU-D (Che et al. 2018) trained WITH coalition dropout, for the benchmark
# table. Grid = the Section-7 recipe (9 daily steps, days -2..+6; values /
# mask / days-since-last-observed; per-feature decay to the train mean),
# built here from moddrop_experiment's event tensors (same split, same
# train-min-max fields, same ct_events features). Coalition dropout: for each
# training patient, with prob p, a family coalition is drawn from the Shapley
# kernel (size uniform on 0..n present families, then a uniform subset) and
# every feature of the dropped families is set to unobserved on every day
# (mask 0, value 0, delta recomputed) -- the GRU-D analogue of deleting the
# tokens. Env: MD_TAG, MD_SPLIT, MD_THREADS, GD_PDROPS (default 0.0,0.5),
# GD_SEEDS (default 42).
# OUTPUT: <E.OUT>/grud_coalition_dropout.json, log on stdout
# ============================================================
import os, json, time
import numpy as np, torch, torch.nn as nn
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

PDROPS = [float(x) for x in os.environ.get('GD_PDROPS', '0.0,0.5').split(',')]
SEEDS = [int(x) for x in os.environ.get('GD_SEEDS', '42').split(',')]
HID, EPOCHS, BATCH, PATIENCE = 64, 100, 128, 15
ND, day_of = 9, lambda t: int(np.clip(np.floor(t / 24.0) + 2, 0, 8))
fams = list(E.GROUPS); G = len(fams)

# ---------------- grid from the event tensors ----------------
off, o = {}, 0
for m in E.EV_TYPES:
    off[m] = o; o += E.EV_NF[m]
F = o; N = E.X6_mod.shape[0]
Xv = np.zeros((N, ND, F), np.float32); Xm = np.zeros((N, ND, F), np.float32)
col_fam = np.zeros(F, int)
for m in E.EV_TYPES:
    col_fam[off[m]:off[m] + E.EV_NF[m]] = fams.index(E.FAMILY_OF[m])
for i in range(N):
    for j in np.where(E.X6_mod[i] >= 0)[0]:
        m = E.EV_TYPES[E.X6_mod[i, j]]; d = day_of(E.X6_t[i, j]); nf = E.EV_NF[m]
        obs = E.X6_nan[i, j, :nf] == 0
        Xv[i, d, off[m]:off[m] + nf][obs] = E.X6_f[i, j, :nf][obs]
        Xm[i, d, off[m]:off[m] + nf][obs] = 1.0
def deltas(M):
    D = np.zeros_like(M)
    for d in range(1, ND):
        D[:, d] = np.where(M[:, d - 1] == 1, 1.0, D[:, d - 1] + 1.0)
    return D
Xd = deltas(Xm)
tr = E.idx_train
Xmean = ((Xv[tr] * Xm[tr]).sum((0, 1)) / np.maximum(Xm[tr].sum((0, 1)), 1)).astype(np.float32)
present = np.stack([E.family_present(g) for g in fams], 1)          # (N, G)
print(f'GRU-D grid: {ND} days x {F} features ({G} families); observed cell rate {Xm.mean():.3f}', flush=True)

class GRUD(nn.Module):
    def __init__(s, nf, nh, n_classes=4):
        super().__init__()
        s.register_buffer('x_mean', torch.as_tensor(Xmean))
        s.gx_w = nn.Parameter(torch.zeros(nf)); s.gx_b = nn.Parameter(torch.zeros(nf))
        s.gh = nn.Linear(nf, nh); s.zrh_x = nn.Linear(nf, 3 * nh)
        s.zrh_m = nn.Linear(nf, 3 * nh, bias=False); s.zrh_h = nn.Linear(nh, 3 * nh, bias=False)
        s.nh = nh; s.head = nn.Sequential(nn.LayerNorm(nh), nn.Linear(nh, n_classes))
    def forward(s, v, m, dlt):
        B = v.shape[0]; h = v.new_zeros(B, s.nh); x_last = s.x_mean.expand(B, -1)
        for t in range(v.shape[1]):
            vt, mt, dt = v[:, t], m[:, t], dlt[:, t]
            gx = torch.exp(-torch.relu(s.gx_w * dt + s.gx_b))
            xh = mt * vt + (1 - mt) * (gx * x_last + (1 - gx) * s.x_mean)
            h = torch.exp(-torch.relu(s.gh(dt))) * h
            gz = s.zrh_x(xh) + s.zrh_m(mt); gh_ = s.zrh_h(h)
            z = torch.sigmoid(gz[:, :s.nh] + gh_[:, :s.nh]); r = torch.sigmoid(gz[:, s.nh:2 * s.nh] + gh_[:, s.nh:2 * s.nh])
            hc = torch.tanh(gz[:, 2 * s.nh:] + r * gh_[:, 2 * s.nh:])
            h = (1 - z) * h + z * hc; x_last = mt * vt + (1 - mt) * x_last
        return s.head(h)

def coalition_kill(ii, rng, p):
    """(len(ii), F) bool: features to set unobserved (families dropped from the Shapley kernel)."""
    kill = np.zeros((len(ii), F), bool)
    for r, i in enumerate(ii):
        if rng.random() >= p: continue
        pres = np.where(present[i])[0]
        if len(pres) == 0 or (len(pres) <= 1 and not E.EMPTY_COALITION): continue
        k = int(rng.integers(0 if E.EMPTY_COALITION else 1, len(pres) + 1))
        keep = rng.choice(pres, size=k, replace=False)
        kill[r] = np.isin(col_fam, [g for g in pres if g not in keep])
    return kill

def run(p, seed):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    net = GRUD(F, HID, E.N_CLASSES); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    @torch.no_grad()
    def proba(ii):
        net.eval(); out = []
        for b in range(0, len(ii), 512):
            jj = ii[b:b + 512]; out.append(torch.softmax(net(E._T6(Xv[jj]), E._T6(Xm[jj]), E._T6(Xd[jj])), -1).numpy())
        return np.concatenate(out)
    best, bad, sd, t0 = -9, 0, None, time.time()
    for ep in range(EPOCHS):
        net.train(); perm = np.random.permutation(tr)
        for b0 in range(0, len(perm), BATCH):
            ii = perm[b0:b0 + BATCH]; v, m = Xv[ii].copy(), Xm[ii].copy()
            if p > 0:
                kill = coalition_kill(ii, rng, p); kb = np.broadcast_to(kill[:, None, :], m.shape)
                v[kb] = 0.0; m[kb] = 0.0
            d = Xd[ii] if p == 0 else deltas(m)
            loss = E._loss6(net(E._T6(v), E._T6(m), E._T6(d)), E._T6(E.y_model[ii], torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
        q = E._cks(E.y_model[E.idx_val], proba(E.idx_val).argmax(1), weights='quadratic', labels=list(range(E.N_CLASSES)))
        if q > best + 1e-4: best, bad, sd = q, 0, {k: v_.detach().clone() for k, v_ in net.state_dict().items()}
        else: bad += 1
        if bad >= PATIENCE: break
    net.load_state_dict(sd)
    res = {}
    for tag, ii in (('train', E.idx_train), ('val', E.idx_val), ('test', E.idx_test)):
        P = proba(ii); res[tag] = {'qwk': float(E._qwk9(E.y_model[ii], P.argmax(1))), 'auc': float(E._mauc(E.y_model[ii], P))}
    print(f'  p_drop={p:.2f} seed={seed}  best val QWK {best:.3f} @ep {ep - bad} ({time.time() - t0:.0f}s)  '
          + '  '.join(f"{t}={r['qwk']:.3f}/{r['auc']:.3f}" for t, r in res.items()), flush=True)
    np.savez(E.OUT + f'grud_cd_p{p:.2f}_seed{seed}_test_proba.npz', P=proba(E.idx_test), idx=E.idx_test)
    return res

if __name__ == '__main__':
    out = {}
    for p in PDROPS:
        for sd_ in SEEDS:
            out[f'p{p}_seed{sd_}'] = run(p, sd_)
    json.dump(out, open(E.OUT + 'grud_coalition_dropout.json', 'w'), indent=1)
    print('done')
