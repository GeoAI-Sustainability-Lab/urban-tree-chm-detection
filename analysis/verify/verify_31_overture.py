# -*- coding: utf-8 -*-
"""Stage 31: building flags rebuilt from Overture Maps buildings, release 2026-11-18.0 (dl/overture_20261118/<city>.parquet,
extracted by scripts_v34/overture_extract.py; SHA-256 in RECEIPTS.jsonl), with ONE height-fill rule for every setting:
footprints >= 20 m2; H = Overture height, else floors x 3.2 m; missing H = median H of the measured footprints with centroid
within 150 m (>= 3 of them), else the city median of measured footprints; H clipped 2-300 m (the rule of the main analysis).
Footprints are kept within 450 m of a tree and filled within 250 m of a tree (the 150-m neighbours of those all lie in the pool, so the
fill equals the fill over the whole extract for every footprint that enters a tree's covariates).
Per tree (analysis population of vlib.load): nearest-footprint distance, mean H of footprints within 30 m, H/W, and the
sunward / anti-solar flags of vlib (centroid azimuth within +-tol of the solar azimuth at local mean solar time h on the
mid-month day of the v1 acquisition month, H / tan(elevation) >= centroid distance); 250-m cells in UTM (Taipei TWD97).
S31.main     : the model of stage 2 (logit miss2 ~ logH + sunward + antisolar + H/W + log(1+d), cluster-robust SE) per city,
               10:30 and +-35 deg, all trees; compared with the registered S2.shadow
S31.solar    : the 8 cities of stage 9, 100,000 trees (random_state 0), 3 solar times x 3 tolerances, same fill rule
S31.buildings: measured-height footprints only versus all footprints (filled), 10:30 and +-35 deg, same trees as S31.solar
S31.receipts : extract files, SHA-256, footprints and the share with height or floors"""
import os, sys, math, json
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import geopandas as gpd, shapely, duckdb, pyproj, statsmodels.formula.api as smf
from shapely.strtree import STRtree
from scipy.spatial import cKDTree as KD

EXT = os.path.join(DATA, 'dl', 'overture_20261118')
log('stage 31  building flags from Overture 2026-11-18.0')

def epsg_of(c, T):
    return 3826 if c == 'taipei' else (32600 if T.lat.mean() >= 0 else 32700) + int((T.lon.mean() + 180) // 6) + 1

def buildings(c, epsg, txy):
    """footprints whose centroid lies within 450 m of a tree (the fill pool); heights are filled for those within 250 m of a tree,
    which covers every footprint that can enter the 30-m flags and H/W and the nearest-footprint distance used (clipped at 200 m)"""
    d = duckdb.connect().execute(f"INSTALL spatial; LOAD spatial; SELECT height, num_floors, wkb FROM read_parquet('{EXT}/{c}.parquet')").df()
    B = gpd.GeoDataFrame(d.drop(columns='wkb'), geometry=shapely.from_wkb(d.wkb.apply(bytes)), crs='EPSG:4326').to_crs(epsg); del d
    B = B[B.area >= 20].reset_index(drop=True)
    cen = np.c_[B.geometry.centroid.x, B.geometry.centroid.y]
    dt, _ = KD(txy).query(cen, k=1, distance_upper_bound=450.0, workers=-1)
    keep = np.isfinite(dt); B = B[keep].reset_index(drop=True); cen = cen[keep]; dt = dt[keep]
    B['Hm'] = B.height.where(B.height.notna(), B.num_floors * 3.2)
    has = B.Hm.notna().values; H = B.Hm.values.astype(float).copy()
    city_med = float(np.nanmedian(H[has])) if has.sum() else 10.0
    if has.sum() > 50:
        kd = KD(cen[has]); Hh = H[has]; miss = np.where(~has & (dt <= 250.0))[0]
        for k0 in range(0, len(miss), 50000):
            mm = miss[k0:k0 + 50000]; nb = kd.query_ball_point(cen[mm], 150.0, workers=-1)
            H[mm] = [np.median(Hh[i]) if len(i) >= 3 else city_med for i in nb]
        H[~has & (dt > 250.0)] = city_med
    else:
        H[~has] = city_med
    B['H'] = np.clip(H, 2, 300); B['measured'] = has
    return B, cen, dict(n=int(len(B)), share_measured=float(has.mean()), city_median=city_med, pool_m=450, fill_m=250)

def sun(month, lat, hour):
    doy = int(30.4 * (month - 0.5)); dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365); ha = math.radians((hour - 12) * 15)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(dec) * math.cos(lat))) + 180
    return max(math.degrees(el), 5), az % 360

def geometry(c, T, B, cen, epsg):
    """per-tree building covariates and the tree-building pairs within 30 m"""
    if c == 'taipei': tx, ty = T.x.values, T.y.values
    else: tx, ty = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(T.lon.values, T.lat.values); tx, ty = np.asarray(tx), np.asarray(ty)
    pts = shapely.points(tx, ty); tree = STRtree(B.geometry.values)
    nn = tree.nearest(pts); dist = shapely.distance(pts, B.geometry.values[nn])
    pi, bi = tree.query(shapely.buffer(pts, 30.0), predicate='intersects')
    P = pd.DataFrame({'t': pi, 'b': bi, 'H': B.H.values[bi], 'meas': B.measured.values[bi]})
    P['d'] = np.hypot(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi]); P['az'] = (np.degrees(np.arctan2(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi])) + 360) % 360
    hmean = P.groupby('t').H.mean().reindex(range(len(T))).fillna(0).values
    cell = (np.floor(tx / 250).astype(np.int64) * 100000 + np.floor(ty / 250).astype(np.int64))
    hw = np.clip(hmean / (2 * np.clip(dist, 1, 60)), 0, 10)
    return P, dict(bld_dist=dist, hw=hw, lbd=np.log1p(np.clip(dist, 0, 200)), cell250=cell)

def flags(T, P, hour, tol, measured_only=False):
    Q = P[P.meas] if measured_only else P
    lat = math.radians(T.lat.mean()); mon = T.acq_month.fillna(6).astype(int).values
    sg = {m: sun(m, lat, hour) for m in np.unique(mon)}
    el = np.array([sg[m][0] for m in mon]); az = np.array([sg[m][1] for m in mon])
    e = el[Q.t.values]; s_az = az[Q.t.values]; out = []
    for off in (0, 180):
        dang = np.abs(((Q.az.values - (s_az + off) + 180) % 360) - 180); k = dang <= tol
        hit = (Q.H.values[k] / np.tan(np.radians(e[k]))) >= Q.d.values[k]
        f = np.zeros(len(T), int); f[np.unique(Q.t.values[k][hit])] = 1; out.append(f)
    return out

def fit(T, G, s, a):
    d = pd.DataFrame(dict(y=T.miss2.values, logH=T.logH.values, shaded=s, shaded_anti=a, hw=G['hw'], lbd=G['lbd'], cl=G['cell250']))
    m = smf.logit('y ~ logH + shaded + shaded_anti + hw + lbd', data=d).fit(disp=0, cov_type='cluster', cov_kwds={'groups': d.cl.values})
    ci = np.exp(m.conf_int())
    return dict(OR=float(np.exp(m.params.shaded)), lo=float(ci.loc['shaded', 0]), hi=float(ci.loc['shaded', 1]),
                OR_anti=float(np.exp(m.params.shaded_anti)), lo_anti=float(ci.loc['shaded_anti', 0]), hi_anti=float(ci.loc['shaded_anti', 1]),
                share=float(np.mean(s)), share_anti=float(np.mean(a)), n=int(len(d)))

REG = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json')))
REG = REG.get('facts', REG); S2 = REG['S2.shadow']['value']
receipts = [json.loads(l) for l in open(os.path.join(EXT, 'RECEIPTS.jsonl'))]
MAIN, SOL, BLD, BINFO = {}, {}, {}, {}
SENS = ['taipei', 'tokyo', 'paris', 'berlin', 'saopaulo', 'hongkong', 'dublin', 'vancouver']
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    epsg = epsg_of(c, T)
    if c == 'taipei': txy = np.c_[T.x.values, T.y.values]
    else: _x, _y = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(T.lon.values, T.lat.values); txy = np.c_[_x, _y]
    B, cen, BINFO[c] = buildings(c, epsg, txy)
    P, G = geometry(c, T, B, cen, epsg)
    s, a = flags(T, P, 10.5, 35)
    r = dict(n=int(len(T)), share_sun=float(s.mean()), share_anti=float(a.mean()), share_sun_registered=float(T.shaded.mean()),
             agree_sun=float((s == T.shaded.values).mean()))
    if s.sum() >= 100 and a.sum() >= 30:
        r['v2'] = fit(T, G, s, a)
        if 'v2' in S2.get(c, {}): r['registered'] = dict(OR=S2[c]['v2']['OR'], lo=S2[c]['v2']['lo'], hi=S2[c]['v2']['hi'], OR_anti=S2[c]['v2']['OR_anti'])
    MAIN[c] = r
    log(f"{c}: buildings {BINFO[c]['n']} measured {BINFO[c]['share_measured']:.2f}; sun share {r['share_sun']:.3f} (registered {r['share_sun_registered']:.3f}); "
        + (f"OR {r['v2']['OR']:.2f} ({r['v2']['lo']:.2f}-{r['v2']['hi']:.2f}) anti {r['v2']['OR_anti']:.2f}" if 'v2' in r else 'not estimated')
        + (f"; registered {r['registered']['OR']:.2f}" if 'registered' in r else ''))
    if c in SENS:
        idx = np.arange(len(T))
        if len(T) > 100000: idx = T.sample(100000, random_state=0).index.values
        Ts = T.loc[idx].reset_index(drop=True); Gs = {k: v[idx] for k, v in G.items()}
        sel = pd.Series(np.arange(len(T)))[idx]; remap = pd.Series(np.arange(len(idx)), index=idx)
        Ps = P[P.t.isin(idx)].copy(); Ps['t'] = remap.loc[Ps.t.values].values
        SOL[c] = {}
        for hour in (10.0, 10.5, 11.5):
            for tol in (25, 35, 45):
                s2, a2 = flags(Ts, Ps, hour, tol)
                if s2.sum() >= 100: SOL[c][f'{hour}|{tol}'] = fit(Ts, Gs, s2, a2)
        BLD[c] = dict(n_all=BINFO[c]['n'], share_measured=BINFO[c]['share_measured'])
        for lab, mo in (('all', False), ('measured', True)):
            s2, a2 = flags(Ts, Ps, 10.5, 35, measured_only=mo)
            if s2.sum() >= 100: BLD[c][lab] = fit(Ts, Gs, s2, a2)
        v = [x['OR'] for x in SOL[c].values()]
        log(f"  {c} settings {len(v)}: {min(v):.2f}-{max(v):.2f}; measured-only {BLD[c].get('measured', {}).get('OR', float('nan')):.2f}")
E = {c: r for c, r in MAIN.items() if 'v2' in r and 'registered' in r}
lr = np.array([math.log(r['v2']['OR'] / r['registered']['OR']) for r in E.values()])
summ = dict(n_estimated=len([1 for r in MAIN.values() if 'v2' in r]), n_compared=len(E),
            n_same_side=int(sum((r['v2']['OR'] - 1) * (r['registered']['OR'] - 1) > 0 for r in E.values())),
            n_ci_above_1=int(sum(r['v2']['lo'] > 1 for r in MAIN.values() if 'v2' in r)),
            n_ci_above_1_registered=int(sum(r['registered']['lo'] > 1 for r in E.values())),
            ratio_median=float(np.exp(np.median(lr))), ratio_min=float(np.exp(lr.min())), ratio_max=float(np.exp(lr.max())),
            city_ratio_min=min(E, key=lambda c: E[c]['v2']['OR'] / E[c]['registered']['OR']), city_ratio_max=max(E, key=lambda c: E[c]['v2']['OR'] / E[c]['registered']['OR']),
            spearman=float(pd.Series([r['v2']['OR'] for r in E.values()]).corr(pd.Series([r['registered']['OR'] for r in E.values()]), method='spearman')),
            agree_sun_median=float(np.median([r['agree_sun'] for r in MAIN.values()])), agree_sun_min=float(min(r['agree_sun'] for r in MAIN.values())))
sol_rng = {c: dict(min=min(x['OR'] for x in d.values()), max=max(x['OR'] for x in d.values()), base=d['10.5|35']['OR'], n=len(d),
                   n_above_1=int(sum(x['OR'] > 1 for x in d.values())), n_below_1=int(sum(x['OR'] < 1 for x in d.values()))) for c, d in SOL.items()}
fact('S31.main', dict(per_city=MAIN, summary=summ), 'model of stage 2 with building flags and H/W rebuilt from Overture 2026-11-18.0 (one fill rule, see stage docstring); '
     'registered = S2.shadow (release 2026-09-23.1); agree_sun = share of trees whose sunward flag is the same in both', 'dl/overture_20261118; canyon tables', 'B')
fact('S31.solar', dict(per_city=SOL, range=sol_rng), 'sunward OR per solar time (h) | azimuth tolerance (deg), same fill rule as S31.main, 100,000 trees per city', 'same', 'B')
fact('S31.buildings', BLD, 'sunward OR with all footprints (filled) versus measured-height footprints only, 10:30 and +-35 deg', 'same', 'B')
fact('S31.receipts', dict(files=receipts, buildings=BINFO), 'Overture building extracts (release, bytes, SHA-256, footprints, share with height or floors) and the footprints >= 20 m2 used', 'RECEIPTS.jsonl', 'A')
save()
