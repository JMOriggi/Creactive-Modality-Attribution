# ============================================================
# Remove-and-retrain reference for the modality Shapley game.
# For every coalition S of the 7 tokenizer families (2^7 = 128), train the
# event-BERT from scratch on the training set with all tokens outside S
# removed (val set masked identically for early stopping), then score the
# held-out centres (masked to S) with per-patient scores. This v_retrain(S) is
# the reference value function against which the single frozen masked models
# (no dropout / token dropout / coalition dropout) are judged.
#   MD_SPLIT / MD_TEST_RATIO as usual; MD_MODE irrelevant (p_drop = 0 here).
#   RC_SEEDS   seeds per coalition (default "42,43")
#   RC_CHUNK   "k/K" -> this process handles coalitions with index % K == k
# OUTPUT: <root>Creactive/retrain_coalitions<SUFFIX>/S{S:03d}_seed{sd}.npz
#         (ordinal per-patient score, loglik, argmax preds, qwk, val qwk, epochs)
# ============================================================
import os, sys, time, math
import numpy as np, torch
os.environ.setdefault('MD_MODE', 'coalition')
from cma.core import moddrop_experiment as E

SEEDS = [int(x) for x in os.environ.get('RC_SEEDS', '42,43').split(',')]
k_chunk, K_chunk = [int(x) for x in os.environ.get('RC_CHUNK', '0/1').split('/')]
GROUPS = E.GROUPS                      # tokenizer families = players (7 published; 10 under MD_TAG=GN)
EV = E.EV_TYPES; N = len(EV)
GB = [sum(1 << EV.index(m) for m in ms) for ms in GROUPS.values()]; G = len(GB)
S_of = lambda T: sum(GB[g] for g in range(G) if (T >> g) & 1)
OUTD = E.RESULTS + f'retrain_coalitions{E.SUFFIX}/'
os.makedirs(OUTD, exist_ok=True)
K = np.arange(E.N_CLASSES)

def mask_bits(mod, bits):
    keep = np.array([(bits >> i) & 1 for i in range(N)], bool)
    return np.where((mod >= 0) & keep[np.maximum(mod, 0)], mod, -1)

def train_masked(bits, seed):
    """E.train_event_bert with X6_mod replaced by its masked version and p_drop=0."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = E.EventBert(E.B6_D, n_classes=E.N_CLASSES)
    opt = torch.optim.AdamW(model.parameters(), lr=E.B6_LR, weight_decay=1e-4)
    modM = mask_bits(E.X6_mod, bits)
    @torch.no_grad()
    def proba(ii):
        model.eval(); out = []
        for b in range(0, len(ii), 512):
            jj = ii[b:b + 512]
            lg = model(E._T6(modM[jj], torch.long), E._T6(E.X6_t[jj]), E._T6(E.X6_f[jj]), E._T6(E.X6_nan[jj]))
            out.append(torch.softmax(lg, -1).numpy())
        return np.concatenate(out)
    best, bad, best_sd, best_ep = -9, 0, None, -1
    for ep in range(E.B6_EPOCHS):
        model.train()
        perm = np.random.permutation(E.idx_train)
        for b0 in range(0, len(perm), E.B6_BATCH):
            ii = perm[b0:b0 + E.B6_BATCH]
            lg = model(E._T6(modM[ii], torch.long), E._T6(E.X6_t[ii]), E._T6(E.X6_f[ii]), E._T6(E.X6_nan[ii]))
            loss = E._loss6(lg, E._T6(E.y_model[ii], torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
        q = E._cks(E.y_model[E.idx_val], proba(E.idx_val).argmax(1), weights='quadratic', labels=list(range(E.N_CLASSES)))
        if q > best + 1e-4:
            best, bad, best_ep = q, 0, ep
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= E.B6_PATIENCE:
            break
    model.load_state_dict(best_sd)
    return proba(E.idx_test), best, best_ep, ep

y = E.y_model[E.idx_test]
todo = [T for T in range(1 << G) if T % K_chunk == k_chunk]
E.log(f'retrain sweep chunk {k_chunk}/{K_chunk}: {len(todo)} coalitions x {len(SEEDS)} seeds -> {OUTD}')
for T in todo:
    for sd in SEEDS:
        f = OUTD + f'S{T:03d}_seed{sd}.npz'
        if os.path.exists(f):
            continue
        t0 = time.time()
        P, vq, bep, ep = train_masked(S_of(T), sd)
        ordinal = 1 - (P * np.abs(K[None, :] - y[:, None])).sum(1) / (E.N_CLASSES - 1)
        loglik = np.log(P[np.arange(len(y)), y] + 1e-9)
        qwk = E._qwk9(y, P.argmax(1))
        np.savez(f, T=T, bits=S_of(T), seed=sd, proba=P.astype(np.float32), ordinal=ordinal, loglik=loglik,
                 qwk=qwk, val_qwk=vq, best_ep=bep, stop_ep=ep)
        fams = [g for gi, g in enumerate(GROUPS) if (T >> gi) & 1]
        E.log(f'  S={T:3d} {"+".join(fams) or "EMPTY":60s} seed={sd} val={vq:.3f} test QWK={qwk:.3f} '
              f'ordinal={ordinal.mean():.4f} ({time.time() - t0:.0f}s)')
E.log('chunk done')
