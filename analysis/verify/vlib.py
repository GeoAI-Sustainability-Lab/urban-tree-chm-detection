# -*- coding: utf-8 -*-
"""Shared library of the verification chain (verify/).

Frozen definitions (2026-10-20). Changing any constant here changes a definition and must be logged in
audit/superseded_values.md.
  analysis population : trees in the street-canyon tables (cities/<city>_canyon.csv; Taipei trees_canyon.csv joined on TreeID
                        to cities/taipei_trees_chm.csv for the CHM values and acquisition dates) with
                        inventory height 1-40 m and both CHM samples present; cities with < 5,000 such trees are excluded
  omission            : CHM maximum within the 5 x 5 m window centred on the registered tree (radius 2 px) < 2.0 m
  height classes      : (1,4], (4,8], (8,12], (12,16], (16,20], (20,40] m on inventory height
  leaf-off block      : acquisition month in Nov-Mar with median tree latitude > 28 N, or May-Sep with latitude < 28 S
  sunward flag        : building (footprint >= 20 m2, centroid within 30 m) whose centroid azimuth is within +-35 deg of the
                        solar azimuth at 10:30 local mean solar time on the mid-month day of acquisition, with H / tan(elevation)
                        >= centroid distance; anti-solar flag = the same rule with azimuth + 180 deg
  H/W                 : mean building height within 30 m / (2 x distance to nearest footprint, clipped to 1-60 m), clipped 0-10
  leaf habit          : leafhabit.classify (classes D, E, S, U)
Definition change 2026-11-11 (v21, logged in audit/superseded_values.md):
  non-tree records    : inventory rows whose species field labels a vacant planting site, a stump or a dead tree (NONTREE_LABELS)
                        are not trees and are excluded from the analysis population; they are kept as known non-tree positions
                        for the specificity checks of stage 19 (load(c, keep_nontree=True) returns the pre-v21 frame)
"""
import os, json, time, hashlib, re
import numpy as np, pandas as pd

DATA = os.environ.get('DATA_ROOT', 'data_root')
MS = os.environ.get('MS_ROOT', os.path.join(DATA, 'ms6'))
import sys as _sys
_STAGE = os.path.splitext(os.path.basename(_sys.argv[0]))[0] or 'interactive'
REGISTER = os.path.join(MS, 'outputs', 'facts', f'{_STAGE}.json')   # one file per stage; merged by make_register.py
T0 = time.time(); LOG = []

META = {  # display name, region, inventory height type, inventory scope
 'taipei': ('Taipei', 'East Asia', 'm', 'street'), 'tokyo': ('Tokyo', 'East Asia', 'm', 'street'),
 'hongkong': ('Hong Kong', 'East Asia', 'm', 'all'), 'taichung': ('Taichung', 'East Asia', 'm', 'street'),
 'paris': ('Paris', 'Europe', 'm', 'street'), 'wien': ('Vienna', 'Europe', 'class', 'street'), 'berlin': ('Berlin', 'Europe', 'm', 'street'),
 'amsterdam': ('Amsterdam', 'Europe', 'class', 'street'), 'lyon': ('Lyon', 'Europe', 'm', 'street'), 'bordeaux': ('Bordeaux', 'Europe', 'm', 'street'),
 'barcelona': ('Barcelona', 'Europe', 'class', 'street'), 'edinburgh': ('Edinburgh', 'Europe', 'class', 'all'),
 'milano': ('Milan', 'Europe', 'm', 'street'), 'bologna': ('Bologna', 'Europe', 'class', 'street'), 'camden': ('London Camden', 'Europe', 'm', 'street'),
 'dublin': ('Dublin', 'Europe', 'class', 'street'), 'vancouver': ('Vancouver', 'North America', 'class', 'street'),
 'lacounty': ('Los Angeles County', 'North America', 'm', 'street'), 'buenosaires': ('Buenos Aires', 'South America', 'm', 'street'),
 'bogota': ('Bogota', 'South America', 'm', 'street'), 'saopaulo': ('Sao Paulo', 'South America', 'm', 'street'),
 'sydney': ('Sydney', 'Oceania', 'm', 'street'), 'adelaide': ('Adelaide', 'Oceania', 'm', 'street'),
 'christchurch': ('Christchurch', 'Oceania', 'm', 'street'), 'wellington': ('Wellington', 'Oceania', 'm', 'street'),
}
CITIES = sorted(META)
HC_BINS = [0, 4, 8, 12, 16, 20, 40]; HC_LAB = ['1-4', '4-8', '8-12', '12-16', '16-20', '20-40']

# ---------- register ----------
def _load():
    return {}, []          # each stage rewrites its own file completely
OUT, PREV_LOG = _load()

def log(msg):
    s = f'[{time.time()-T0:7.1f}s] {msg}'; print(s, flush=True); LOG.append(s)

def _py(v):
    if isinstance(v, dict): return {str(k): _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_py(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return None if not np.isfinite(v) else float(v)
    if isinstance(v, float) and not np.isfinite(v): return None
    if isinstance(v, np.bool_): return bool(v)
    return v

def fact(fid, value, definition, source, cls, note=''):
    assert cls in ('A', 'B', 'C'), cls
    OUT[fid] = dict(value=_py(value), definition=definition, source=source, cls=cls, note=note)
    return value

def save():
    os.makedirs(os.path.dirname(REGISTER), exist_ok=True)
    json.dump({'facts': OUT, 'log': PREV_LOG + LOG}, open(REGISTER, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'written {REGISTER} ({len(OUT)} facts)')

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''): h.update(ch)
    return h.hexdigest()

# ---------- data ----------
TAIPEI_CHM = os.path.join(DATA, 'cities', 'taipei_trees_chm.csv')

# Sensitivity of stage 32: BCN_REGISTER_KEEP=viari keeps only the Barcelona records held by the official street register
# (arbrat-viari, Open Data BCN 2020_1T, dl/barcelona_official), i.e. drops the zone-register records (arbrat-zona) and the record
# found in neither. Unset (the default) leaves the analysis population unchanged.
BCN_KEEP = os.environ.get('BCN_REGISTER_KEEP') or None
def _bcn_register(q='2020_1T'):
    import io, zipfile
    out = {}
    for kind in ('viari', 'zona'):
        with zipfile.ZipFile(os.path.join(DATA, 'dl', 'barcelona_official', f'{q}_arbrat_{kind}.csv.zip')) as z:
            n = z.namelist(); assert len(n) == 1
            D = pd.read_csv(io.BytesIO(z.read(n[0])), dtype=str, encoding='utf-8-sig', keep_default_na=False, usecols=['CODI'])
        for k in D.CODI.values: out.setdefault(k, kind)
    return out

def table_path(c):
    return os.path.join(DATA, 'trees_canyon.csv') if c == 'taipei' else os.path.join(DATA, 'cities', f'{c}_canyon.csv')

NONTREE_LABELS = ('vacant planting site', 'stump', 'stump with no planting plan', 'planting site', 'vacant', 'emplacement libre', 'souche',
                  'temporary aborted tree pit', '枯木')
def nontree_mask(species):
    """True for rows whose species field is one of the non-tree labels (case-insensitive, surrounding quotes and blanks ignored)."""
    s = pd.Series(species).astype(str).str.strip().str.strip("'\"").str.strip().str.lower()
    return s.isin(NONTREE_LABELS).values

def leafoff_rule(month, lat):
    month = np.asarray(month); lat = np.asarray(lat)
    return (((np.isin(month, [11, 12, 1, 2, 3])) & (lat > 28)) | ((np.isin(month, [5, 6, 7, 8, 9])) & (lat < -28))).astype(int)

def load(c, cols_extra=(), keep_nontree=False):
    """Analysis population of one city with standard columns. row = 0-based row position in the city table (join key for
    cities/<city>_crown.csv). keep_nontree=True keeps the non-tree records (flag nontree) and reproduces the pre-v21 frame and
    its index labels, which the cached street-level samples of stages 12, 16 and 17 are keyed on."""
    p = table_path(c)
    if c == 'taipei':
        T = pd.read_csv(p, low_memory=False); T['row'] = np.arange(len(T))
        # CHM values: re-sampled with the documented cities/city_chm.py (same code path as the other cities), joined on TreeID;
        # the CHM columns of trees_canyon.csv (chm_r2, v2_r2, chm_pt, acq_date) came from an undocumented script and are not used.
        T = T.drop(columns=['chm_r2', 'v2_r2', 'chm_pt', 'chm_r4', 'acq_date', 'acq_year', 'acq_month', 'v2_acq', 'hc', 'logH', 'miss'], errors='ignore')
        N = pd.read_csv(TAIPEI_CHM, usecols=['src_id', 'v1_max5', 'v2_max5', 'v1_pt', 'v2_pt', 'v1_acq'])
        T = T.merge(N, left_on='TreeID', right_on='src_id', how='left', validate='one_to_one')
        T = T.rename(columns={'TreeHeight': 'height_m', 'v1_max5': 'v1', 'v2_max5': 'v2', 'TreeType': 'species',
                              'TWD97X': 'x', 'TWD97Y': 'y', 'v1_acq': 'acq'})
        import pyproj
        tr = pyproj.Transformer.from_crs(3826, 4326, always_xy=True); T['lon'], T['lat'] = tr.transform(T.x.values, T.y.values)
        T['plant_year'] = np.nan
    else:
        T = pd.read_csv(p, low_memory=False); T['row'] = np.arange(len(T))
        if c == 'barcelona' and BCN_KEEP:
            _r = _bcn_register(); T = T[T.src_id.astype(str).map(_r).eq(BCN_KEEP).values].copy()
        T = T.rename(columns={'v1_max5': 'v1', 'v2_max5': 'v2', 'v1_acq': 'acq'})
        T['x'] = T.lon * 111320 * np.cos(np.radians(T.lat.median())); T['y'] = T.lat * 110540
        if 'species' not in T: T['species'] = np.nan
        if 'plant_year' not in T: T['plant_year'] = np.nan
    T = T[T.height_m.between(1, 40) & T.v1.notna() & T.v2.notna()].copy()
    T['nontree'] = nontree_mask(T.species)
    if not keep_nontree: T = T[~T.nontree].copy()
    T['city'] = c
    a = pd.to_datetime(T.acq, errors='coerce'); T['acq_year'] = a.dt.year; T['acq_month'] = a.dt.month
    T['blk'] = a.dt.to_period('M').astype(str)
    T['leafoff'] = leafoff_rule(T.acq_month.fillna(6).astype(int).values, np.full(len(T), T.lat.median()))
    T['miss1'] = (T.v1 < 2).astype(int); T['miss2'] = (T.v2 < 2).astype(int)
    T['logH'] = np.log(T.height_m); T['hw'] = T.hw.clip(0, 10); T['lbd'] = np.log1p(T.bld_dist.clip(0, 200))
    T['hc'] = pd.cut(T.height_m, HC_BINS, labels=HC_LAB)
    keep = ['city', 'row', 'nontree', 'lon', 'lat', 'x', 'y', 'height_m', 'logH', 'hc', 'v1', 'v2', 'miss1', 'miss2', 'acq', 'acq_year', 'acq_month', 'blk',
            'leafoff', 'species', 'plant_year', 'shaded', 'shaded_anti', 'hw', 'lbd', 'bld_dist', 'cell250', 'sun_el', 'bld_hmean30']
    keep += [k for k in cols_extra if k in T and k not in keep]
    if 'v1_pt' in T: keep.append('v1_pt')
    if 'v2_pt' in T: keep.append('v2_pt')
    return T[[k for k in keep if k in T]].reset_index(drop=True)

_LH = {}
def leaf(T):
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    from leafhabit import classify
    sp = T.species.astype(object).where(T.species.notna(), '')
    u = pd.unique(sp)
    m = {s: _LH.setdefault(s, classify(s)) for s in u}
    return sp.map(m)
