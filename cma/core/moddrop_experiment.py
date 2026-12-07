# ============================================================
# Modality-dropout experiment for the CHOSEN event-BERT (d=64, shared biom
# encoder, no ALiBi, demographics as token) -- standalone re-run of
# modelling.ipynb Sections 1/Setup/6/9a/9c/8 with ONE change in training:
#   modality dropout: during training every present token is removed
#   (set to pad, exactly the Shapley masking operator) independently with
#   probability P_DROP; at least one token is always kept per patient.
# Everything else (split, features, model, loss, early stopping) is
# identical to the notebook.  CPU run.
# OUTPUTS -> Creactive/moddrop_results/
# ============================================================
import json, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (cohen_kappa_score as _cks, confusion_matrix,
                             ConfusionMatrixDisplay, recall_score,
                             roc_auc_score, precision_score, f1_score)

torch.set_num_threads(int(os.environ.get('MD_THREADS', '16')))
from cma.paths import DATA, RESULTS, FIGURES
root = DATA                       # data root (processed_data/, preprocessed_data*/); see cma/paths.py
# MD_TAG: '' = the original export (preprocessed_data/, result dirs as published);
#         'GN' = the re-grouped export preprocessed_data_GN/ (preprocess_regroup.py);
#         every result dir then gets the suffix _GN.
TAG = os.environ.get('MD_TAG', '')
PREP_DIR = DATA + ('preprocessed_data/' if not TAG else f'preprocessed_data_{TAG}/')
# MD_EMPTY=1: coalition dropout may keep ZERO modality types (the empty
# coalition is then inside the training support). Default on for tagged runs.
EMPTY_COALITION = os.environ.get('MD_EMPTY', '1' if TAG else '0') == '1'
CD_PLAYERS = os.environ.get('MD_CD_PLAYERS', 'events')          # 'events' (published) | 'families': dropout coalitions over the game's players
# MD_MODE: 'token'     = v1, each present token dropped independently with prob p
#          'coalition' = v2, per patient with prob p: sample a Shapley-style
#                        coalition over the PRESENT modality types (size uniform
#                        in 1..n_present, subset uniform given size) and keep
#                        only its tokens -- whole modality types drop together,
#                        exactly the player definition of the 2^11 enumeration
MODE = os.environ.get('MD_MODE', 'token')
assert MODE in ('token', 'coalition')
# MD_SPLIT: 'country'  -> center hold-out balanced on outcome, missingness, size AND
#                         per-country held-out share (default; results dir suffix _cb)
#           'legacy'   -> the notebook's original search (outcome, missingness, size only)
SPLIT = os.environ.get('MD_SPLIT', 'country')
assert SPLIT in ('country', 'legacy')
TEST_RATIO = float(os.environ.get('MD_TEST_RATIO', '0.20'))   # share of patients held out as whole centers
SUFFIX = (('' if MODE == 'token' else '_coalition') + ('' if SPLIT == 'legacy' else '_cb')
          + ('' if abs(TEST_RATIO - 0.20) < 1e-9 else f'_t{int(round(TEST_RATIO * 100))}')
          + ('' if not TAG else f'_{TAG}'))
OUT = RESULTS + f'moddrop_results{SUFFIX}/'
os.makedirs(OUT, exist_ok=True)

P_DROPS = [float(x) for x in os.environ.get('MD_PDROPS', '0.0,0.1,0.2,0.3').split(',')]
SEEDS = [int(x) for x in os.environ.get('MD_SEEDS', '42,43,44').split(',')]
BOOT_B, BOOT_SEED = 4000, 42

def log(*a):
    print(*a, flush=True)

# ---------------------------------------------------------------- load
_meta_all = json.load(open(PREP_DIR + 'modalities_meta.json'))
MODALITIES = _meta_all['modalities']
LABEL_NAMES4 = [_meta_all['label_map'][str(i)] for i in range(4)]
index_df = pd.read_csv(PREP_DIR + 'index_account.csv')
modality_data = {m: pd.read_csv(PREP_DIR + MODALITIES[m]['file']) for m in MODALITIES}
MODALITY_ORDER = sorted(MODALITIES, key=lambda m: (MODALITIES[m]['nominal_hours'], m))

# ---------------------------------------------------------------- split (Setup cell, verbatim logic)
VAL_RATIO, SPLIT_SEED = 0.20, 42
N_CENTER_TRIALS = 20000 if SPLIT == 'legacy' else 200000
W_COUNTRY = 0.0 if SPLIT == 'legacy' else 1.0     # weight of the country-share term in the center search
STRATIFY_MISSINGNESS = ['biom_adm', 'biom_5day', 'ct_events', 'ct_events_segmented']
_keep = index_df['y'].values >= 0
y_model = index_df['y'].values.copy()[_keep].astype(int)
CLASS_NAMES = list(LABEL_NAMES4)
model_index = index_df.loc[_keep].reset_index(drop=True)
N_CLASSES = 4
center_of = model_index['account_id'].str.split('-').str[1].values
# country = ISO-2 prefix of the center code (A-IT001-..., M3-IT... are all Italian)
country_of = pd.Series(center_of).str.extract(r'^([A-Z]{2})')[0].values
_centers = pd.unique(center_of)
_countries = pd.unique(country_of)
_N = len(model_index)
_ymat = np.stack([(y_model == c) for c in range(N_CLASSES)], 1).astype(float)
_mmat = np.stack([model_index[f'{m}_missing'].values for m in STRATIFY_MISSINGNESS], 1).astype(float)
_glob_y, _glob_m = _ymat.mean(0), _mmat.mean(0)
_by_center = {c: np.where(center_of == c)[0] for c in _centers}
_sizes = np.array([len(_by_center[c]) for c in _centers])
# country term: countries with >=2 centers should each have ~TEST_RATIO of their
# patients held out (whole centers); a single-center country (CY, IL) cannot be
# split, so holding it out would make it a leave-country-out test -> penalised.
_center_country = np.array([country_of[_by_center[c][0]] for c in _centers])
_multi = [c for c in _countries if pd.Series(center_of[country_of == c]).nunique() >= 2]
_single = [c for c in _countries if c not in _multi]
_country_n = {c: float((country_of == c).sum()) for c in _countries}
_rng = np.random.default_rng(SPLIT_SEED)
_best = None
for _ in range(N_CENTER_TRIALS):
    order = _rng.permutation(len(_centers))
    pick, tot = [], 0
    for ci in order:
        if tot >= TEST_RATIO * _N:
            break
        pick.append(ci); tot += _sizes[ci]
    frac = tot / _N
    if not (TEST_RATIO - 0.02 <= frac <= TEST_RATIO + 0.02):
        continue
    idx = np.concatenate([_by_center[_centers[ci]] for ci in pick])
    score = (np.abs(_ymat[idx].mean(0) - _glob_y).sum()
             + np.abs(_mmat[idx].mean(0) - _glob_m).sum()
             + 2.0 * abs(frac - TEST_RATIO))
    if W_COUNTRY > 0:
        pc = _center_country[pick]
        share = np.array([_sizes[pick][pc == c].sum() / _country_n[c] for c in _multi])
        single_out = sum((pc == c).any() for c in _single)
        score += W_COUNTRY * (np.abs(share - TEST_RATIO).sum() + single_out)
    if _best is None or score < _best[0]:
        _best = (score, [_centers[ci] for ci in pick], idx)
_score, test_centers, idx_test = _best
idx_test = np.sort(idx_test)
_trval = np.setdiff1d(np.arange(_N), idx_test)
assert set(center_of[idx_test]).isdisjoint(center_of[_trval])
_st = (pd.Series(y_model[_trval].astype(str)) + '|' + pd.Series(center_of[_trval]))
for m in STRATIFY_MISSINGNESS:
    _st = _st + '|' + model_index[f'{m}_missing'].values[_trval].astype(int).astype(str)
strata = _st.values.astype(object)
def _merge_rare(strata, fallback):
    vc = pd.Series(strata).value_counts(); out = strata.copy()
    for s in vc[vc < 2].index:
        out[strata == s] = fallback(s)
    return out
strata = _merge_rare(strata, lambda s: '|'.join(s.split('|')[:2]))
strata = _merge_rare(strata, lambda s: s.split('|')[0])
_vc = pd.Series(strata).value_counts()
strata = np.where(pd.Series(strata).isin(_vc[_vc < 2].index), 'rest', strata)
_tr_rel, _va_rel = train_test_split(np.arange(len(_trval)), test_size=VAL_RATIO,
                                    stratify=strata, random_state=SPLIT_SEED)
idx_train = np.sort(_trval[_tr_rel]); idx_val = np.sort(_trval[_va_rel])
log(f'split [{SPLIT}]: train {len(idx_train)} / val {len(idx_val)} / test {len(idx_test)} '
    f'({len(test_centers)} test centers, search score {_score:.3f})')
_ct = pd.DataFrame({'country': country_of, 'center': center_of,
                    'split': np.where(np.isin(np.arange(_N), idx_test), 'test', 'trainval')})
_cs = _ct.groupby('country').agg(n=('center', 'size'), centers=('center', 'nunique'))
_cs['n_test'] = _ct[_ct.split == 'test'].groupby('country').size().reindex(_cs.index).fillna(0).astype(int)
_cs['centers_test'] = _ct[_ct.split == 'test'].groupby('country').center.nunique().reindex(_cs.index).fillna(0).astype(int)
_cs['share_test'] = (_cs['n_test'] / _cs['n']).round(3)
log('test composition by country:\n' + _cs.sort_values('n', ascending=False).to_string())

# ---------------------------------------------------------------- Section 6 features / sequences (verbatim)
B6_HEADS, B6_LAYERS = 2, 2
B6_EPOCHS, B6_BATCH, B6_LR = int(os.environ.get('MD_EPOCHS', '60')), 64, 1e-3
B6_PATIENCE = 12
B6_CW_POWER = 1.0
B6_T_VALID = (-48.0, 168.0)
B6_D = 64
_dev6 = torch.device('cpu')
_acct6 = model_index[['account_id']]
_N6 = len(model_index)
def _merge6(m):
    return _acct6.merge(modality_data[m], on='account_id', how='left')
_t_biom = {}        # every timed field modality (biom_adm / biom_5day, or biom_neuro_adm ... under the GN grouping)
for m in MODALITY_ORDER:
    if MODALITIES[m].get('long_format') or not MODALITIES[m].get('has_t_hours'):
        continue
    nom = float(MODALITIES[m]['nominal_hours'])
    t = _merge6(m)['t_hours'].values.astype(float)
    bad = np.isfinite(t) & ((t < B6_T_VALID[0]) | (t > B6_T_VALID[1]))
    _t_biom[m] = np.where(np.isnan(t) | bad, nom, t)
_ev6 = modality_data['ct_events']
def _norm_keepnan(V):
    V = np.asarray(V, float)
    lo = np.nanmin(np.where(np.isnan(V[idx_train]), np.inf, V[idx_train]), axis=0)
    hi = np.nanmax(np.where(np.isnan(V[idx_train]), -np.inf, V[idx_train]), axis=0)
    bad = ~np.isfinite(lo); lo, hi = np.where(bad, 0, lo), np.where(bad, 1, hi)
    out = np.clip((V - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
    return np.where(np.isnan(V), np.nan, out)
_field_mods6 = [m for m in MODALITY_ORDER if not MODALITIES[m].get('long_format')]
EV_TYPES = _field_mods6 + ['ct_events']
_tid = {m: k for k, m in enumerate(EV_TYPES)}
_feat6, _time6 = {}, {}
for m in _field_mods6:
    dm = _merge6(m)
    _feat6[m] = _norm_keepnan(dm[MODALITIES[m]['fields']].values)
    _time6[m] = (_t_biom[m] if m in _t_biom else np.full(_N6, MODALITIES[m]['nominal_hours']))
_MOR6 = [c for c in MODALITIES['ct_events']['fields'] if c not in ('t_hours', 'segmented', 't_known')]
_tr_set6 = set(_acct6['account_id'].values[idx_train])
_evM = _ev6[_MOR6].values.astype(float)
_fitrows = _ev6['account_id'].isin(_tr_set6).values
lo6 = np.nanmin(np.where(np.isnan(_evM[_fitrows]), np.inf, _evM[_fitrows]), axis=0)
hi6 = np.nanmax(np.where(np.isnan(_evM[_fitrows]), -np.inf, _evM[_fitrows]), axis=0)
_evMn = np.clip((_evM - lo6) / np.where(hi6 > lo6, hi6 - lo6, 1.0), 0, 1)
_evMn = np.where(np.isnan(_evM), np.nan, _evMn)
EV_NF = {m: _feat6[m].shape[1] for m in _field_mods6}
EV_NF['ct_events'] = 1 + len(_MOR6)
F_MAX6 = max(EV_NF.values())
_rof6 = {a: i for i, a in enumerate(_acct6['account_id'].values)}
seqs = [[] for _ in range(_N6)]
for m in _field_mods6:
    present = ~model_index[f'{m}_missing'].values
    for i in np.where(present)[0]:
        seqs[i].append((float(_time6[m][i]), _tid[m], _feat6[m][i]))
for j, (_, r) in enumerate(_ev6.iterrows()):
    i = _rof6.get(str(r['account_id']))
    if i is None:
        continue
    f = np.concatenate([[float(r['segmented'])], _evMn[j]])
    seqs[i].append((float(r['t_hours']), _tid['ct_events'], f))
for s in seqs:
    s.sort(key=lambda e: (e[0], e[1]))
L6 = np.array([len(s) for s in seqs]); LMAX6 = int(L6.max())
X6_mod = np.full((_N6, LMAX6), -1, np.int64)
X6_t = np.zeros((_N6, LMAX6), np.float32)
X6_f = np.zeros((_N6, LMAX6, F_MAX6), np.float32)
X6_nan = np.zeros((_N6, LMAX6, F_MAX6), np.float32)
for i, s in enumerate(seqs):
    for j, (t, mid, f) in enumerate(s):
        X6_mod[i, j] = mid; X6_t[i, j] = t
        X6_f[i, j, :len(f)] = np.nan_to_num(f)
        X6_nan[i, j, :len(f)] = np.isnan(f).astype(np.float32)
log(f'sequences: len min/med/max = {L6.min()}/{int(np.median(L6))}/{LMAX6}; {len(EV_TYPES)} event types')
pres_rate = {m: float((~model_index[f'{m}_missing'].values[idx_train]).mean()) for m in EV_TYPES}

# ---------------------------------------------------------------- tokenizer families = players of the modality game
def _family_of(m):
    if m.startswith('neuro_'):
        return 'gcs'
    if m.startswith('biom_'):
        p = m.split('_')                       # biom_adm -> biom ; biom_neuro_adm -> biom_neuro
        return 'biom' if len(p) == 2 else '_'.join(p[:2])
    return m
if TAG:
    GROUPS = {}
    for _m in EV_TYPES:
        GROUPS.setdefault(_family_of(_m), []).append(_m)
else:   # the published 7-family order (bit layout of every stored S{T}_seed*.npz)
    GROUPS = {'gcs': ['neuro_preH', 'neuro_adm', 'neuro_24h', 'neuro_48h'], 'biom': ['biom_adm', 'biom_5day'],
              'info_adm': ['info_adm'], 'demographic': ['demographic'], 'ct_read_adm': ['ct_read_adm'],
              'trauma_event': ['trauma_event'], 'ct_events': ['ct_events']}
FAMILY_OF = {m: g for g, ms in GROUPS.items() for m in ms}
_FAM_ID = np.array([list(GROUPS).index(FAMILY_OF[m]) for m in EV_TYPES])   # event type id -> family id (coalition_dropout)
FAMILY_LABEL = {'gcs': 'GCS\n(pre-hosp → 48 h)', 'biom': 'Biomarkers\n(adm + day 5)',
                'biom_neuro': 'Neuro biomarkers\n(adm + day 5)', 'biom_infl': 'Inflammatory\nbiomarkers (adm + day 5)',
                'info_adm': 'Clinical\nadmission record', 'clin_info_adm': 'Clinical\nadmission record',
                'administr_info_adm': 'Administrative\nadmission record', 'pre_ICU': 'Pre-ICU\n(hypoxia, hypotension,\nglucose, Hb)',
                'demographic': 'Demographics', 'ct_read_adm': 'Structured\nCT reading', 'trauma_event': 'Trauma event',
                'ct_events': 'CT scans\n(archived)'}
def family_present(g, rows=None):
    """A family is present in a patient when ANY of its events is present."""
    rows = np.arange(_N6) if rows is None else rows
    return np.any([~model_index[f'{m}_missing'].values[rows] for m in GROUPS[g]], 0)
def gcs48_unscorable(rows=None):
    """Held-out stratum 'the 48-h GCS could not be scored'. Under the GN export notEvaluable
    is NaN, so the total is NaN; under the original export the total was coded 0 and only
    the components were NaN (the published definition: any component unscored)."""
    rows = np.arange(_N6) if rows is None else rows
    F = _feat6['neuro_48h'][rows]
    return np.isnan(F[:, 0]) if TAG else np.isnan(F).any(1)
BIOM_FLAG = next((f'{m}_missing' for m in ('biom_adm', 'biom_neuro_adm') if f'{m}_missing' in model_index.columns), None)

# ---------------------------------------------------------------- model (verbatim, ALiBi 'none')
class EventBert(nn.Module):
    def __init__(s, d, n_classes=4):
        super().__init__()
        s.d = d
        s.proj = nn.ModuleDict({m: nn.Linear(2 * EV_NF[m], d) for m in EV_TYPES})
        for m in EV_TYPES:                     # the day-5 draw shares the encoder of the admission draw of the same panel
            if m.endswith('_5day') and m[:-5] + '_adm' in EV_TYPES and EV_NF[m] == EV_NF[m[:-5] + '_adm']:
                s.proj[m] = s.proj[m[:-5] + '_adm']
        s.type_emb = nn.Embedding(len(EV_TYPES), d)
        s.register_buffer('periods', torch.tensor([6., 24., 72., 168., 720.]))
        s.time_proj = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        s.cls = nn.Parameter(torch.randn(d) * 0.02)
        _init = [2.0 ** (-8.0 * (h + 1) / B6_HEADS) for h in range(B6_HEADS)]
        s.alibi_logslope = nn.Parameter(torch.log(torch.tensor(_init)))   # unused (ALiBi none), kept for param parity
        layer = nn.TransformerEncoderLayer(d, B6_HEADS, 2 * d, dropout=0.1, batch_first=True,
                                           norm_first=True, activation='gelu')
        s.enc = nn.TransformerEncoder(layer, B6_LAYERS)
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))
    def forward(s, mod, t, f, nanm):
        B, L = mod.shape
        x = torch.zeros(B, L, s.d, device=mod.device)
        for m, mid in _tid.items():
            sel = mod == mid
            if sel.any():
                nf = EV_NF[m]
                x[sel] = s.proj[m](torch.cat([f[sel][:, :nf], nanm[sel][:, :nf]], -1))
        ph = t.unsqueeze(-1) * (2 * math.pi / s.periods)
        x = x + s.type_emb(mod.clamp(min=0)) + s.time_proj(torch.cat([ph.sin(), ph.cos()], -1))
        x = torch.cat([s.cls.expand(B, 1, -1), x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mod.device), mod < 0], 1)
        return s.head(s.enc(x, src_key_padding_mask=pad)[:, 0])

_T6 = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=_dev6)
_c6 = np.bincount(y_model[idx_train], minlength=N_CLASSES).astype(float)
_w6 = _T6((len(idx_train) / (N_CLASSES * np.maximum(_c6, 1))) ** B6_CW_POWER)
_loss6 = nn.CrossEntropyLoss(weight=_w6 / _w6.mean())

def _make_proba(model):
    @torch.no_grad()
    def proba(ii):
        model.eval(); out = []
        for b in range(0, len(ii), 256):
            jj = ii[b:b + 256]
            lg = model(_T6(X6_mod[jj], torch.long), _T6(X6_t[jj]), _T6(X6_f[jj]), _T6(X6_nan[jj]))
            out.append(torch.softmax(lg, -1).cpu().numpy())
        return np.concatenate(out)
    return proba

# ---------------------------------------------------------------- modality dropout (THE change)
def modality_dropout(mod_np, p, rng):
    """Remove each present token independently with prob p (-> pad id -1),
    keeping >= 1 token per patient. Same operator as the Shapley masking."""
    if p <= 0:
        return mod_np
    mod = mod_np.copy()
    present = mod >= 0
    drop = (rng.random(mod.shape) < p) & present
    # rows where everything would be dropped: keep one random present token
    kill_all = (present.sum(1) > 0) & ((present & ~drop).sum(1) == 0)
    for r in np.where(kill_all)[0]:
        cand = np.where(present[r])[0]
        drop[r, rng.choice(cand)] = False
    mod[drop] = -1
    return mod

def coalition_dropout(mod_np, p_apply, rng):
    """v2 -- Shapley-coalition dropout. For each patient, with prob p_apply:
    let T = set of modality TYPES present (n = |T|); draw size k ~ U{1..n},
    then a uniformly random subset K of T with |K| = k; pad out every token
    whose type is not in K (all CT scans go together, as in the enumeration).
    Size-uniform-then-subset-uniform is the distribution of a random prefix of
    a random player ordering, i.e. the Shapley kernel (each size gets equal
    total weight). Absent modalities are never touched."""
    if p_apply <= 0:
        return mod_np
    mod = mod_np.copy()
    for r in range(mod.shape[0]):
        if rng.random() >= p_apply:
            continue
        types = np.unique(mod[r][mod[r] >= 0])
        if CD_PLAYERS == 'families':                                  # MD_CD_PLAYERS=families: coalitions over tokenizer families
            types = np.unique(_FAM_ID[types])                        #   (the players of the Shapley game), all types of a family together
        n = len(types)
        if n == 0 or (n <= 1 and not EMPTY_COALITION):
            continue
        k = int(rng.integers(0 if EMPTY_COALITION else 1, n + 1))   # 0..n (MD_EMPTY=1) or 1..n inclusive
        keep = rng.choice(types, size=k, replace=False)
        tok_fam = _FAM_ID[np.maximum(mod[r], 0)] if CD_PLAYERS == 'families' else mod[r]
        kill = (mod[r] >= 0) & ~np.isin(tok_fam, keep)
        mod[r, kill] = -1
    return mod

def apply_dropout(mod_np, p, rng):
    return (modality_dropout(mod_np, p, rng) if MODE == 'token'
            else coalition_dropout(mod_np, p, rng))

def coalition_size_histogram(p, seed=0, n_rows=3000):
    """Diagnostic: distribution of #modality types kept per training patient
    under the chosen scheme vs the Shapley target (uniform over sizes)."""
    rng = np.random.default_rng(seed)
    rows = idx_train[:n_rows]
    md = apply_dropout(X6_mod[rows], p, rng)
    kept = np.array([len(np.unique(r[r >= 0])) for r in md])
    pres = np.array([len(np.unique(r[r >= 0])) for r in X6_mod[rows]])
    return pd.Series(kept).value_counts(normalize=True).sort_index(), pd.Series(pres).value_counts(normalize=True).sort_index()

def train_event_bert(d, p_drop, seed, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model = EventBert(d, n_classes=N_CLASSES).to(_dev6)
    proba = _make_proba(model)
    opt = torch.optim.AdamW(model.parameters(), lr=B6_LR, weight_decay=1e-4)
    best, bad, best_sd, best_ep = -9, 0, None, -1
    t0 = time.time()
    for ep in range(B6_EPOCHS):
        model.train()
        perm = np.random.permutation(idx_train)
        for b0 in range(0, len(perm), B6_BATCH):
            ii = perm[b0:b0 + B6_BATCH]
            mod_b = apply_dropout(X6_mod[ii], p_drop, rng)
            lg = model(_T6(mod_b, torch.long), _T6(X6_t[ii]), _T6(X6_f[ii]), _T6(X6_nan[ii]))
            loss = _loss6(lg, _T6(y_model[ii], torch.long))
            opt.zero_grad(); loss.backward(); opt.step()
        q = _cks(y_model[idx_val], proba(idx_val).argmax(1), weights='quadratic',
                 labels=list(range(N_CLASSES)))
        if q > best + 1e-4:
            best, bad, best_ep = q, 0, ep
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= B6_PATIENCE:
            break
    model.load_state_dict(best_sd)
    if verbose:
        log(f'  p_drop={p_drop:.2f} seed={seed}  params={sum(p.numel() for p in model.parameters()):,}  '
            f'best val QWK {best:.3f} @ep {best_ep} (stopped @ {ep}, {time.time() - t0:.0f}s)')
    return model, proba, best

def _mauc(yt, P):
    try:
        return roc_auc_score(yt, P, multi_class='ovr', average='macro', labels=list(range(N_CLASSES)))
    except ValueError:
        return float('nan')

def full_metrics(proba):
    res = {}
    for tag, ii in (('train', idx_train), ('val', idx_val), ('test', idx_test)):
        P = proba(ii); yp = P.argmax(1); yt = y_model[ii]
        res[tag] = {
            'acc': float((yp == yt).mean()),
            'rec': float(recall_score(yt, yp, average='macro', zero_division=0)),
            'prec': float(precision_score(yt, yp, average='macro', zero_division=0)),
            'f1': float(f1_score(yt, yp, average='macro', zero_division=0)),
            'qwk': float(_cks(yt, yp, weights='quadratic', labels=list(range(N_CLASSES)))),
            'auc': float(_mauc(yt, P)),
            'cm': confusion_matrix(yt, yp, labels=list(range(N_CLASSES))).tolist()}
    return res

# ---------------------------------------------------------------- exact Shapley (Section 9a) + LOO
_W9 = (np.arange(N_CLASSES)[:, None] - np.arange(N_CLASSES)[None, :]) ** 2
def _qwk9(yt, yp):
    O = np.zeros((N_CLASSES, N_CLASSES)); np.add.at(O, (yt, yp), 1)
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (_W9 * E).sum()
    return 1.0 - (_W9 * O).sum() / den if den > 0 else 0.0

SHAP_PLAYERS = 'events' if len(EV_TYPES) <= 11 else 'families'     # 2^15 event-type coalitions would be too slow
SHAP_NAMES = EV_TYPES if SHAP_PLAYERS == 'events' else list(GROUPS)
def exact_shapley(model, rows, players=None):
    """Exact Shapley of the test-QWK game. players='events' (one per event type) or
    'families' (tokenizer families, E.GROUPS); default E.SHAP_PLAYERS. Returns V indexed
    by player bits, phi per player, LOO per player (names = EV_TYPES or list(GROUPS))."""
    players = players or SHAP_PLAYERS
    names = EV_TYPES if players == 'events' else list(GROUPS)
    PB = ([1 << i for i in range(len(EV_TYPES))] if players == 'events'
          else [sum(1 << _tid[m] for m in ms) for ms in GROUPS.values()])
    N9 = len(names); NE = len(EV_TYPES)
    modR, tR, fR, nR, ytR = X6_mod[rows], X6_t[rows], X6_f[rows], X6_nan[rows], y_model[rows]
    @torch.no_grad()
    def v(T):
        bits = sum(PB[g] for g in range(N9) if (T >> g) & 1)
        keep = np.array([(bits >> i) & 1 for i in range(NE)], bool)
        modc = np.where((modR >= 0) & keep[np.maximum(modR, 0)], modR, -1)
        model.eval(); yp = []
        for b0 in range(0, len(modc), 1024):
            lg = model(_T6(modc[b0:b0 + 1024], torch.long), _T6(tR[b0:b0 + 1024]),
                       _T6(fR[b0:b0 + 1024]), _T6(nR[b0:b0 + 1024]))
            yp.append(lg.argmax(1).cpu().numpy())
        return _qwk9(ytR, np.concatenate(yp))
    t0 = time.time()
    V = np.array([v(S) for S in range(1 << N9)])
    fact = [math.factorial(k) for k in range(N9 + 1)]
    phi = np.zeros(N9)
    for i in range(N9):
        bi = 1 << i
        for S in range(1 << N9):
            if S & bi:
                continue
            s = bin(S).count('1')
            phi[i] += fact[s] * fact[N9 - s - 1] / fact[N9] * (V[S | bi] - V[S])
    full = (1 << N9) - 1
    loo = {names[i]: float(V[full] - V[full & ~(1 << i)]) for i in range(N9)}
    log(f'    2^{N9} coalitions in {time.time() - t0:.0f}s  v(full)={V[full]:.3f} v(empty)={V[0]:.3f}')
    return V, phi, loo

# ---------------------------------------------------------------- paired center bootstrap (Section 8)
def center_bootstrap(preds, names):
    _ct8 = center_of[idx_test]; _cs8 = pd.unique(_ct8)
    _rows8 = {c: np.where(_ct8 == c)[0] for c in _cs8}
    yt = y_model[idx_test]
    rng = np.random.default_rng(BOOT_SEED)
    Q = np.zeros((BOOT_B, len(names)))
    for b in range(BOOT_B):
        rows = np.concatenate([_rows8[c] for c in rng.choice(_cs8, size=len(_cs8), replace=True)])
        for k, n in enumerate(names):
            Q[b, k] = _qwk9(yt[rows], preds[n][rows])
    out = {}
    for k, n in enumerate(names):
        lo, hi = np.percentile(Q[:, k], [2.5, 97.5])
        out[n] = {'qwk': float(_qwk9(yt, preds[n])), 'ci': [float(lo), float(hi)],
                  'p_win': float((Q.argmax(1) == k).mean())}
    d = Q[:, 1] - Q[:, 0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    out['delta_' + names[1] + '_minus_' + names[0]] = {
        'point': out[names[1]]['qwk'] - out[names[0]]['qwk'], 'ci': [float(lo), float(hi)],
        'p_two_sided': float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
    return out

# ================================================================ RUN
def main():
    log(f'\n== training grid: mode={MODE}, p in {P_DROPS}, seeds {SEEDS} ==')
    for p in P_DROPS:
        if p > 0:
            k, pr = coalition_size_histogram(p)
            log(f'  kept-types histogram (p={p}): ' + ' '.join(f'{int(i)}:{v:.2f}' for i, v in k.items())
                + '   | present-types: ' + ' '.join(f'{int(i)}:{v:.2f}' for i, v in pr.items()))
    runs = {}
    for p in P_DROPS:
        for sd in SEEDS:
            m, pr, q = train_event_bert(B6_D, p, sd)
            met = full_metrics(pr)
            runs[(p, sd)] = {'model': m, 'proba': pr, 'val_qwk': q, 'metrics': met}
            log(f'      -> train {met["train"]["qwk"]:.3f} / val {met["val"]["qwk"]:.3f} / '
                f'test {met["test"]["qwk"]:.3f} QWK   test AUC {met["test"]["auc"]:.3f}')

    # grid summary (mean +- sd over seeds)
    grid = []
    for p in P_DROPS:
        for tag in ('train', 'val', 'test'):
            qs = [runs[(p, sd)]['metrics'][tag]['qwk'] for sd in SEEDS]
            aucs = [runs[(p, sd)]['metrics'][tag]['auc'] for sd in SEEDS]
            grid.append({'p_drop': p, 'split': tag, 'qwk_mean': np.mean(qs), 'qwk_sd': np.std(qs),
                         'auc_mean': np.mean(aucs), 'auc_sd': np.std(aucs),
                         **{f'qwk_seed{sd}': runs[(p, sd)]['metrics'][tag]['qwk'] for sd in SEEDS}})
    grid_df = pd.DataFrame(grid)
    grid_df.to_csv(OUT + 'grid_summary.csv', index=False)
    log('\n== grid summary (QWK mean +- sd over seeds) ==')
    log(grid_df.pivot(index='p_drop', columns='split', values='qwk_mean').round(3).to_string())

    # selection: baseline = p=0 seed 42; moddrop = best val QWK among p>0 at seed 42
    # (honest val-based selection as in the notebook; seed fixed to 42)
    SEL_SEED = SEEDS[0]
    base_key = (0.0, SEL_SEED) if 0.0 in P_DROPS else None
    cand = [(p, SEL_SEED) for p in P_DROPS if p > 0]
    md_key = max(cand, key=lambda k: runs[k]['val_qwk'])
    log(f'\nselected on val (seed {SEL_SEED}): modality dropout p={md_key[0]} '
        f'(val QWK {runs[md_key]["val_qwk"]:.3f})')

    SN = SHAP_NAMES
    pres_shap = (pres_rate if SHAP_PLAYERS == 'events'
                 else {g: float(family_present(g, idx_train).mean()) for g in GROUPS})
    summary = {'mode': MODE, 'p_drops': P_DROPS, 'seeds': SEEDS, 'selected_p_drop': md_key[0],
               'empty_coalition_in_dropout': EMPTY_COALITION, 'shapley_players': SHAP_PLAYERS,
               'train_presence_rate': pres_rate, 'models': {}}
    pairs = [('moddrop', md_key)] + ([('baseline', base_key)] if base_key else [])
    for name, key in pairs:
        r = runs[key]
        log(f'\n== {name} (p_drop={key[0]}, seed={key[1]}) ==')
        for tag in ('train', 'val', 'test'):
            mt = r['metrics'][tag]
            log(f'  {tag:5s} acc={mt["acc"]:.3f} QWK={mt["qwk"]:.3f} AUC={mt["auc"]:.3f} '
                f'F1={mt["f1"]:.3f} prec={mt["prec"]:.3f} rec={mt["rec"]:.3f}')
        log(f'  exact Shapley ({SHAP_PLAYERS}), TEST:')
        V, phi, loo = exact_shapley(r['model'], idx_test)
        for i in np.argsort(-phi):
            log(f'    {SN[i]:18s} phi={phi[i]:+.3f}   LOO drop={loo[SN[i]]:+.3f}   '
                f'train presence={pres_shap[SN[i]]:.2f}')
        log(f'  exact Shapley, TEST biomarker-drawn subgroup ({BIOM_FLAG}):')
        rows1 = idx_test[~model_index[BIOM_FLAG].values[idx_test]]
        V1, phi1, loo1 = exact_shapley(r['model'], rows1)
        for i in np.argsort(-phi1):
            log(f'    {SN[i]:18s} phi={phi1[i]:+.3f}   LOO drop={loo1[SN[i]]:+.3f}')
        summary['models'][name] = {
            'p_drop': key[0], 'seed': key[1], 'metrics': r['metrics'],
            'shapley_test': dict(zip(SN, phi.round(4).tolist())),
            'loo_test': loo,
            'shapley_test_biom_present': dict(zip(SN, phi1.round(4).tolist())),
            'loo_test_biom_present': loo1,
            'n_biom_present_test': int(len(rows1)),
            'v_full_test': float(V[-1]), 'v_empty_test': float(V[0])}
        np.save(OUT + f'coalition_values_{name}.npy', V)
        torch.save(r['model'].state_dict(), OUT + f'model_{name}.pt')
        # confusion matrices
        fig, axes = plt.subplots(1, 3, figsize=(4.6 * 3, 3.9))
        for ax, tag in zip(axes, ('train', 'val', 'test')):
            mt = r['metrics'][tag]
            ConfusionMatrixDisplay(np.array(mt['cm']), display_labels=CLASS_NAMES).plot(
                ax=ax, colorbar=False, cmap='Blues', values_format='d')
            ax.set_title(f'event-BERT d=64 {name} (p_drop={key[0]}) -- {tag}\n'
                         f'acc={mt["acc"]:.3f} QWK={mt["qwk"]:.3f} AUC={mt["auc"]:.3f}', fontsize=9)
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right', fontsize=7)
            plt.setp(ax.get_yticklabels(), fontsize=7)
        plt.tight_layout(); plt.savefig(OUT + f'cm_{name}.png', dpi=130); plt.close()

    # Shapley comparison table + figure
    if base_key:
        sh = pd.DataFrame({
            'modality': SN,
            'train_presence': [pres_shap[m] for m in SN],
            'shapley_baseline': [summary['models']['baseline']['shapley_test'][m] for m in SN],
            'shapley_moddrop': [summary['models']['moddrop']['shapley_test'][m] for m in SN],
            'loo_baseline': [summary['models']['baseline']['loo_test'][m] for m in SN],
            'loo_moddrop': [summary['models']['moddrop']['loo_test'][m] for m in SN],
            'shapley_baseline_biomsub': [summary['models']['baseline']['shapley_test_biom_present'][m] for m in SN],
            'shapley_moddrop_biomsub': [summary['models']['moddrop']['shapley_test_biom_present'][m] for m in SN],
        })
        sh['delta_shapley'] = sh['shapley_moddrop'] - sh['shapley_baseline']
        sh = sh.sort_values('shapley_baseline', ascending=False)
        sh.to_csv(OUT + 'shapley_comparison.csv', index=False)
        log('\n== Shapley comparison (test QWK credit) ==')
        log(sh.round(3).to_string(index=False))

        fig, ax = plt.subplots(figsize=(9, 4.2))
        xs = np.arange(len(sh)); w = 0.38
        ax.bar(xs - w / 2, sh['shapley_baseline'], w, label='baseline (no modality dropout)', color='#9ec5f4')
        ax.bar(xs + w / 2, sh['shapley_moddrop'], w, label=f'modality dropout [{MODE}] p={md_key[0]}', color='#0d366b')
        ax.set_xticks(xs); ax.set_xticklabels(sh['modality'], rotation=35, ha='right', fontsize=8)
        ax.axhline(0, color='k', lw=0.6); ax.set_ylabel('exact Shapley (test QWK)')
        ax.set_title('Modality attribution: chosen model with vs without modality dropout', fontsize=10, loc='left')
        for x, pr_ in zip(xs, sh['train_presence']):
            ax.text(x, ax.get_ylim()[1] * 0.95, f'{pr_:.0%}', ha='center', fontsize=7, color='#52514e')
        ax.legend(fontsize=8, frameon=False); ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout(); plt.savefig(OUT + 'shapley_comparison.png', dpi=130); plt.close()

        # paired center bootstrap baseline vs moddrop
        preds = {'baseline': runs[base_key]['proba'](idx_test).argmax(1),
                 'moddrop': runs[md_key]['proba'](idx_test).argmax(1)}
        bs = center_bootstrap(preds, ['baseline', 'moddrop'])
        summary['center_bootstrap'] = bs
        log('\n== paired center bootstrap (B=4000), test QWK ==')
        for k, v in bs.items():
            log(f'  {k}: {v}')

    json.dump(summary, open(OUT + 'summary.json', 'w'), indent=2)
    log(f'\nDONE -> {OUT}')

if __name__ == '__main__':
    main()
