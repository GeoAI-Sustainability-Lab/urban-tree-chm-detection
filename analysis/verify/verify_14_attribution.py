# -*- coding: utf-8 -*-
"""Stage 14  Per-city attribution of CHM v2 omission to groups of causes (fact S14.attribution, class C).

For every city a gradient-boosting classifier (sklearn HistGradientBoostingClassifier) predicts omission (window maximum < 2 m)
from six groups of tree-level features, and SHAP values (TreeExplainer, Lundberg et al. 2020) are summed by group:
  tree        log inventory height, DBH (cities with >= 80 % coverage), leaf habit (D/E/S/U), species code (top 30 else 'other')
  age         acquisition year minus planting year (cities with >= 80 % coverage)
  density     inventory trees within 15 m and within 50 m, distance to nearest registered tree
  buildings   sunward flag, anti-solar flag, canyon H/W, log building distance, mean building height within 30 m
  terrain     elevation, slope, cosine of the incidence angle of the 10:30 sun on the terrain (Copernicus DEM GLO-30)
  acquisition leaf-off indicator, acquisition month, sun elevation (cities with more than one acquisition month only)
Attribution share of a group = sum of mean |SHAP| of its features / sum over all features. Model skill = 5-fold AUC.
A second, feature-count-insensitive measure: AUC drop on a 20 % hold-out when all features of a group are permuted together.
Two recommended strata per city: the two features (species code excluded) with the largest mean |SHAP| split at their medians
(0/1 for flags, deciduous versus evergreen for leaf habit),
with the observed omission rate and share of trees in each of the four cells (the 'where to check' table).
Training sample <= 150,000 trees per city; SHAP on <= 20,000 trees; seed fixed."""
import os, sys, json, math, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
from leafhabit import classify
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import shap, rasterio
from rasterio.transform import rowcol
warnings.filterwarnings('ignore')
SEED = 20261028; N_TRAIN = 150000; N_SHAP = 20000; DEMDIR = os.path.join(DATA, 'dem'); os.makedirs(DEMDIR, exist_ok=True)
GROUPS = {'tree': ['logH', 'dbh', 'lh', 'sp'], 'age': ['age'], 'density': ['n15', 'n50', 'dnn'], 'buildings': ['shaded', 'shaded_anti', 'hw', 'lbd', 'bld_hmean30'],
          'terrain': ['elev', 'slope', 'cos_inc'], 'acquisition': ['leafoff', 'acq_month', 'sun_el']}
GZH = {'tree': '樹木本身', 'age': '樹齡', 'density': '樹木密度', 'buildings': '建築', 'terrain': '地形', 'acquisition': '取像'}

def dem_tile(lat, lon):
    la = int(math.floor(lat)); lo = int(math.floor(lon))
    name = f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
    return f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'

def terrain(T):
    """elevation, slope (deg) and cos incidence of the sun at 10:30 (azimuth sun_az from the canyon table, elevation sun_el) at each tree."""
    elev = np.full(len(T), np.nan); slope = np.full(len(T), np.nan); cosi = np.full(len(T), np.nan)
    tiles = sorted({(math.floor(la), math.floor(lo)) for la, lo in zip(T.lat, T.lon)})
    for la, lo in tiles:
        sel = (np.floor(T.lat.values) == la) & (np.floor(T.lon.values) == lo)
        if not sel.any(): continue
        url = dem_tile(la + 0.5, lo + 0.5)
        try:
            with rasterio.open('/vsicurl/' + url) as s:
                lats = T.lat.values[sel]; lons = T.lon.values[sel]
                r0, c0 = s.index(lons.min(), lats.max()); r1, c1 = s.index(lons.max(), lats.min())
                r0, c0 = max(r0 - 3, 0), max(c0 - 3, 0); r1, c1 = min(r1 + 4, s.height), min(c1 + 4, s.width)
                a = s.read(1, window=((r0, r1), (c0, c1))).astype('f4'); nod = s.nodata
                if nod is not None: a[a == nod] = np.nan
                dy = 111320 * abs(s.res[1]); dx = 111320 * abs(s.res[0]) * math.cos(math.radians(la + 0.5))
                gy, gx = np.gradient(a, dy, dx)          # d/dlat (rows increase southwards), d/dlon
                dzdx = gx; dzdy = -gy                     # northwards positive
                sl = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
                asp = np.degrees(np.arctan2(dzdx, dzdy)) % 360      # downslope direction, clockwise from north
                rr, cc = rowcol(s.transform, lons, lats); rr = np.asarray(rr) - r0; cc = np.asarray(cc) - c0
                ok = (rr >= 0) & (rr < a.shape[0]) & (cc >= 0) & (cc < a.shape[1])
                idx = np.where(sel)[0][ok]
                elev[idx] = a[rr[ok], cc[ok]]; slope[idx] = sl[rr[ok], cc[ok]]
                sa = np.radians(T.sun_az.values[idx]); se = np.radians(T.sun_el.values[idx]); sp_ = np.radians(sl[rr[ok], cc[ok]]); ap = np.radians(asp[rr[ok], cc[ok]])
                cosi[idx] = np.cos(sp_) * np.sin(se) + np.sin(sp_) * np.cos(se) * np.cos(sa - ap)
        except Exception as e:
            log(f'  DEM tile {la},{lo} failed: {str(e)[:80]}')
    return elev, slope, cosi

def features(c):
    T = load(c, cols_extra=('dbh_cm', 'sun_az'))
    if 'sun_az' not in T:
        T['sun_az'] = np.nan
    T['lh'] = pd.Categorical(T.species.map(classify)).codes
    top = T.species.value_counts().index[:30]; T['sp'] = pd.Categorical(np.where(T.species.isin(top), T.species, 'other')).codes
    T['dbh'] = T.dbh_cm if ('dbh_cm' in T and T.dbh_cm.notna().mean() >= 0.8) else np.nan
    T['age'] = (T.acq_year - T.plant_year) if T.plant_year.notna().mean() >= 0.8 else np.nan
    xy = np.c_[T.x.values, T.y.values]; tree = cKDTree(xy)
    T['n15'] = tree.query_ball_point(xy, 15, return_length=True) - 1; T['n50'] = tree.query_ball_point(xy, 50, return_length=True) - 1
    d, _ = tree.query(xy, k=2); T['dnn'] = np.minimum(d[:, 1], 200)
    T['elev'], T['slope'], T['cos_inc'] = terrain(T)
    if T.acq_month.nunique() <= 1: T['leafoff'] = np.nan; T['acq_month'] = np.nan; T['sun_el'] = np.nan
    return T

per = {}; strata_tab = {}
for c in CITIES:
    T = features(c)
    feats = [f for g in GROUPS.values() for f in g if T[f].notna().mean() > 0]
    cat = [feats.index(f) for f in ('lh', 'sp') if f in feats]
    rng = np.random.default_rng(SEED)
    S = T.sample(min(N_TRAIN, len(T)), random_state=int(rng.integers(1 << 31)))
    X = S[feats].astype(float).values; y = S.miss2.values
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, categorical_features=cat if cat else None, random_state=SEED)
    auc = float(cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring='roc_auc').mean())
    # group permutation importance: AUC drop on a 20 % hold-out when all features of a group are permuted together (5 repeats)
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf.fit(Xtr, ytr); base = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]); gperm = {}
    prng = np.random.default_rng(SEED)
    for g, fs in GROUPS.items():
        idx = [feats.index(f) for f in fs if f in feats]
        if not idx: gperm[g] = 0.0; continue
        drops = []
        for _ in range(5):
            Xp = Xte.copy(); pi = prng.permutation(len(Xp)); Xp[:, idx] = Xp[pi][:, idx]
            drops.append(base - roc_auc_score(yte, clf.predict_proba(Xp)[:, 1]))
        gperm[g] = float(np.mean(drops))
    clf.fit(X, y)
    Xs = S[feats].astype(float).sample(min(N_SHAP, len(S)), random_state=SEED)
    sv = shap.TreeExplainer(clf).shap_values(Xs.values)
    sv = sv[1] if isinstance(sv, list) else sv
    mabs = pd.Series(np.abs(sv).mean(axis=0), index=feats)
    dirn = {f: float(np.corrcoef(Xs[f].fillna(Xs[f].median()).values, sv[:, i])[0, 1]) if Xs[f].nunique() > 1 else 0.0 for i, f in enumerate(feats)}
    gshare = {g: float(sum(mabs[f] for f in fs if f in feats) / mabs.sum()) for g, fs in GROUPS.items()}
    top2 = [f for f in mabs.sort_values(ascending=False).index if f != 'sp'][:2]
    cells = {}
    lhcat = pd.Categorical(T.species.map(classify)).categories
    def split(f):
        v = T[f]
        if f in ('shaded', 'shaded_anti', 'leafoff'): return v >= 0.5, '1', '0'
        if f == 'lh':
            lab = np.asarray(lhcat)[v.astype(int).values]; hi = pd.Series(np.where(lab == 'D', 1.0, 0.0), index=T.index)
            hi[~np.isin(lab, ['D', 'E'])] = np.nan; return hi, 'deciduous', 'evergreen'
        m = v.median(); return v > m, f'> {m:.3g}', f'≤ {m:.3g}'
    hi1, l1a, l1b = split(top2[0]); hi2, l2a, l2b = split(top2[1]); hi1 = pd.Series(hi1, index=T.index).astype(float); hi2 = pd.Series(hi2, index=T.index).astype(float)
    for a, la in ((True, l1a), (False, l1b)):
        for b, lb in ((True, l2a), (False, l2b)):
            m = ((hi1 == a) & (hi2 == b) & hi1.notna() & hi2.notna() & T[top2[0]].notna() & T[top2[1]].notna())
            cells[f'{top2[0]} {la} | {top2[1]} {lb}'] = dict(n=int(m.sum()), share=float(m.mean()), om=float(T.miss2[m].mean()) if m.sum() else None)
    per[c] = dict(n=int(len(T)), n_train=int(len(S)), auc_cv5=auc, features=feats, mean_abs_shap={f: float(mabs[f]) for f in feats}, direction=dirn,
                  group_share=gshare, group_perm_auc_drop=gperm, dominant_group=max(gshare, key=gshare.get), dominant_group_perm=max(gperm, key=gperm.get), top_features=top2, strata=cells,
                  dbh_used=bool(T.dbh.notna().any()), age_used=bool(T.age.notna().any()), terrain_ok=float(T.elev.notna().mean()), multi_month=bool(T.acq_month.notna().any()))
    log(f"{c}: AUC {auc:.3f}  dominant {per[c]['dominant_group']}  shares " + ' '.join(f"{g}={gshare[g]:.2f}" for g in GROUPS) + f"  top {top2}")

dom = pd.Series({c: per[c]['dominant_group'] for c in per})
summ = dict(n_cities=len(per), auc_median=float(np.median([per[c]['auc_cv5'] for c in per])), auc_min=float(min(per[c]['auc_cv5'] for c in per)), auc_max=float(max(per[c]['auc_cv5'] for c in per)),
            dominant_counts={g: int((dom == g).sum()) for g in GROUPS}, dominant_cities={g: sorted(dom.index[dom == g].tolist()) for g in GROUPS},
            dominant_counts_perm={g: int(sum(per[c]['dominant_group_perm'] == g for c in per)) for g in GROUPS},
            perm_drop_median={g: float(np.median([per[c]['group_perm_auc_drop'][g] for c in per])) for g in GROUPS},
            group_share_median={g: float(np.median([per[c]['group_share'][g] for c in per])) for g in GROUPS},
            cities_with_dbh=sorted(c for c in per if per[c]['dbh_used']), cities_with_age=sorted(c for c in per if per[c]['age_used']), cities_multi_month=sorted(c for c in per if per[c]['multi_month']))
fact('S14.attribution', dict(summary=summ, per_city=per, groups=GROUPS, groups_zh=GZH),
     'Per-city HistGradientBoosting omission model with 5-fold AUC; mean |SHAP| (TreeExplainer) summed by feature group and normalised; group permutation AUC drop on a 20 % hold-out; two top non-species features define four strata with observed omission rates.',
     'city tables via vlib.load; Copernicus DEM GLO-30 (AWS open data) for terrain; leafhabit.classify', 'C',
     note=f'seed {SEED}; <= {N_TRAIN} training trees, <= {N_SHAP} SHAP trees per city; acquisition group only in cities with more than one acquisition month')
save(); log(json.dumps(summ)[:600])
