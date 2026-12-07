# ============================================================
# Re-group the preprocessed modalities according to a variables-per-modality
# JSON (GN grouping) WITHOUT re-running preprocess.ipynb.
#   * every field that already exists in preprocessed_data/modality_*.csv is
#     copied as encoded there (same values, same accounts);
#   * the neuro events are REBUILT from the raw clinical RDS so that
#       - 'notEvaluable' GCS totals/components become NaN (the old export
#         encoded them as the value 0, below the GCS minimum of 3);
#       - the pupil-reactivity fields (PupilsEmRoom / PupilsOnAdmission /
#         Pupils24h) are added as an ordinal (3 both reactive .. 1 none,
#         notEvaluable = NaN); Pupils48h does not exist in the data and is
#         exported as an all-NaN column so the four neuro events share one
#         5-field schema;
#   * biom_*_adm / biom_*_5day inherit t_hours from the old biom_adm / biom_5day;
#   * ct_events is copied verbatim;
#   * index_account.csv gets per-modality _missing (> 90% NaN fields),
#     _n_missing_fields, _n_fields for the NEW modalities, the ct_events_*
#     columns, and the OLD biom_adm_missing / biom_5day_missing flags copied
#     verbatim (they are only used to stratify the centre split, so the split
#     stays identical to the published one).
# USAGE: python preprocess_regroup.py  [GN]   -> preprocessed_data_GN/
# ============================================================
import os, re, sys, json
import numpy as np, pandas as pd

from cma.paths import DATA, CONFIG
TAG = sys.argv[1] if len(sys.argv) > 1 else 'GN'
OLD = DATA + 'preprocessed_data/'
NEW = DATA + f'preprocessed_data_{TAG}/'
JSON = CONFIG + f'variables_per_modality_{TAG}.json'
RAW = DATA + 'processed_data/data_CREACTIVE_clinicalInfo.rds'
MISSING_FRAC_THRESHOLD = 0.90
NOMINAL_H = {'neuro_preH': -1.0, 'neuro_adm': 0.0, 'neuro_24h': 24.0, 'neuro_48h': 48.0, 'ct_events': 0.0}
def nominal_hours(m):
    if m in NOMINAL_H: return NOMINAL_H[m]
    if m.endswith('_5day'): return 120.0
    return 0.0
os.makedirs(NEW, exist_ok=True)

# ---- grouping file (tolerate trailing commas) ---------------------------------
groups = json.loads(re.sub(r',(\s*[\]\}])', r'\1', open(JSON).read()))
print(f'{len(groups)} modalities in {os.path.basename(JSON)}: ' + ', '.join(f'{k}({len(v)})' for k, v in groups.items()))

# ---- old export ----------------------------------------------------------------
old_meta = json.load(open(OLD + 'modalities_meta.json'))
old_index = pd.read_csv(OLD + 'index_account.csv')
acct = old_index[['account_id']].copy()
old_cols = {}                      # field -> Series aligned to acct
old_t = {}
for m, mm in old_meta['modalities'].items():
    if mm.get('long_format'): continue
    d = acct.merge(pd.read_csv(OLD + mm['file']), on='account_id', how='left')
    for c in mm['fields']:
        old_cols[c] = d[c].astype(float).values
    if mm['has_t_hours']:
        old_t[m] = d['t_hours'].astype(float).values

# ---- raw neuro fields --------------------------------------------------------------
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
with localconverter(ro.default_converter + pandas2ri.converter):
    raw = ro.conversion.rpy2py(ro.r['readRDS'](RAW))
raw['account_id'] = raw['admissionKey'].astype(str)
raw = raw.drop_duplicates('account_id').set_index('account_id')
NAN_STR = {'NA_character_', 'nan', 'None', '', 'NotAvailable', 'Unknw', 'unknw', 'unknown', 'notEvaluable'}
def raw_numeric(col):
    s = raw[col].astype(str).str.strip()
    s = s.where(~s.isin(NAN_STR), np.nan)
    return pd.to_numeric(s, errors='coerce').reindex(acct['account_id']).values
PUPIL_MAP = {'bilalPupil': 3.0, 'UniDiallPupil': 2.0, 'BiDiallPupil': 1.0}   # notEvaluable -> NaN
def raw_pupils(col):
    s = raw[col].astype(str).str.strip().map(PUPIL_MAP)
    return s.reindex(acct['account_id']).values.astype(float)
def minmax(v):
    lo, hi = np.nanmin(v), np.nanmax(v)
    return (v - lo) / (hi - lo) if hi > lo else v * 0.0

rebuilt = {}
neuro_fields = [c for m, cs in groups.items() if m.startswith('neuro_') for c in cs]
for c in neuro_fields:
    if c.startswith('Pupils'):
        rebuilt[c] = np.full(len(acct), np.nan) if c not in raw.columns else minmax(raw_pupils(c))
        src = 'all-NaN (not in raw data)' if c not in raw.columns else 'raw, ordinal 1..3, notEvaluable=NaN'
    else:
        v = raw_numeric(c)
        rebuilt[c] = minmax(v)
        # consistency with the old export: wherever the old value was not the
        # notEvaluable code (0 after min-max of 0..max) both must agree in rank
        if c in old_cols:
            o = old_cols[c]; ok = np.isfinite(o) & (o > 0) & np.isfinite(v)
            r = np.corrcoef(o[ok], v[ok])[0, 1] if ok.sum() > 10 else np.nan
            n_ne = int((np.isfinite(o) & (o == 0)).sum()); n_nan_new = int(np.isnan(v).sum())
            src = f'raw numeric, notEvaluable=NaN  (old==0 in {n_ne}, new NaN {n_nan_new}, corr on scored {r:.4f})'
            assert r > 0.999, c
        else:
            src = 'raw numeric'
    print(f'  rebuilt {c:22s} {src}')

# ---- write new modalities ---------------------------------------------------------------
index_df = old_index[['account_id', 'label', 'y']].copy()
meta = {}
summary = []
for m, fields in groups.items():
    if m == 'ct_events':
        continue
    out = acct.copy()
    for c in fields:
        if c in rebuilt: out[c] = rebuilt[c]
        elif c in old_cols: out[c] = old_cols[c]
        else: raise KeyError(f'{m}: field {c} neither rebuilt nor in the old export')
    has_t = False
    for src_m in old_t:                                   # biom_neuro_adm <- biom_adm, biom_infl_5day <- biom_5day ...
        suf = src_m.split('_', 1)[1]                      # 'adm' / '5day'
        if m.endswith('_' + suf) and m.split('_')[0] == src_m.split('_')[0]:
            out['t_hours'] = old_t[src_m]; has_t = True
    out.to_csv(NEW + f'modality_{m}.csv', index=False)
    n_missing = out[fields].isna().sum(axis=1)
    if m.startswith('neuro_'):
        # a neuro event is PRESENT whenever the exam form was filled, including
        # 'notEvaluable' (sedated / intubated / comatose): that token then
        # carries an all-NaN field mask. Absent = the raw total is NA.
        tot = raw[fields[0]].astype(str).str.strip().reindex(acct['account_id'])
        index_df[f'{m}_missing'] = tot.isin(NAN_STR - {'notEvaluable'}).values | tot.isna().values
    else:
        index_df[f'{m}_missing'] = (n_missing > MISSING_FRAC_THRESHOLD * len(fields)).values
    index_df[f'{m}_n_missing_fields'] = n_missing.astype(int).values
    index_df[f'{m}_n_fields'] = len(fields)
    meta[m] = {'file': f'modality_{m}.csv', 'n_fields': len(fields), 'nominal_hours': nominal_hours(m),
               'has_t_hours': has_t, 'fields': list(fields)}
    summary.append({'modality': m, 'n_fields': len(fields), 'nominal_h': nominal_hours(m), 't_hours': has_t,
                    'present': 1 - index_df[f'{m}_missing'].mean(),
                    'mean_missing_fields': n_missing.mean()})
# ct_events verbatim
ev = pd.read_csv(OLD + old_meta['modalities']['ct_events']['file']); ev.to_csv(NEW + 'modality_ct_events.csv', index=False)
meta['ct_events'] = dict(old_meta['modalities']['ct_events'])
for c in [c for c in old_index.columns if c.startswith('ct_events_')]:
    index_df[c] = old_index[c].values
# legacy split-stratification flags (verbatim)
for c in ('biom_adm_missing', 'biom_5day_missing'):
    index_df[c] = old_index[c].values
summary.append({'modality': 'ct_events', 'n_fields': meta['ct_events']['n_fields'], 'nominal_h': 0.0, 't_hours': True,
                'present': 1 - index_df['ct_events_missing'].mean(), 'mean_missing_fields': np.nan})
index_df.to_csv(NEW + 'index_account.csv', index=False)
json.dump({'missing_frac_threshold': MISSING_FRAC_THRESHOLD, 'label_map': old_meta['label_map'],
           'source_grouping': os.path.basename(JSON), 'modalities': meta}, open(NEW + 'modalities_meta.json', 'w'), indent=2)
print(f'\nexported {len(index_df)} accounts -> {NEW}')
print(pd.DataFrame(summary).round(3).to_string(index=False))

# ---- checks ----------------------------------------------------------------------------
print('\n== checks ==')
for new_m, old_m in (('biom_neuro_adm', 'biom_adm'), ('biom_infl_adm', 'biom_adm'), ('biom_neuro_5day', 'biom_5day'), ('biom_infl_5day', 'biom_5day')):
    if new_m in meta:
        a, b = index_df[f'{new_m}_missing'].values, old_index[f'{old_m}_missing'].values
        print(f'  {new_m}_missing vs old {old_m}_missing: disagree in {int((a != b).sum())} accounts')
for m in ('neuro_preH', 'neuro_adm', 'neuro_24h', 'neuro_48h'):
    d = pd.read_csv(NEW + f'modality_{m}.csv'); tot = groups[m][0]
    print(f'  {m:11s} total NaN (notEvaluable or absent) {d[tot].isna().mean():.3f}   '
          f'components all NaN {d[groups[m][1:4]].isna().all(axis=1).mean():.3f}   modality missing {index_df[f"{m}_missing"].mean():.3f}')
