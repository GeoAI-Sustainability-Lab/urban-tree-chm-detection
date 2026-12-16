# -*- coding: utf-8 -*-
"""Stage 9: sensitivity analyses.
(A) omission definition: threshold 3 m instead of 2 m; single pixel instead of 5x5 m window; 
(B) building flags recomputed for solar time 10:00 / 10:30 / 11:30 and azimuth tolerance +-25 / 35 / 45 deg.
(C) building flags from footprints with measured height or floor count only, against all footprints with missing heights filled
    by the median measured height. B and C use the main model (sunward + anti-solar flags, cluster-robust SE); trees are
    subsampled to 100,000 per city (random_state 0)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import geopandas as gpd, shapely, duckdb, statsmodels.formula.api as smf
from shapely.strtree import STRtree
from scipy.stats import spearmanr

log('stage 9  sensitivity')
A = {}
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    big = T.height_m >= 12
    r = dict(v2_lt2=float((T.v2 < 2).mean()), v2_lt3=float((T.v2 < 3).mean()), v2_lt2_ge12=float((T.v2[big] < 2).mean()), v2_lt3_ge12=float((T.v2[big] < 3).mean()),
             v1_lt2=float((T.v1 < 2).mean()), v1_lt3=float((T.v1 < 3).mean()))
    if 'v2_pt' in T: r['v2_pt_lt2'] = float((T.v2_pt < 2).mean())
    if 'v1_pt' in T: r['v1_pt_lt2'] = float((T.v1_pt < 2).mean())
    A[c] = r
Adf = pd.DataFrame(A).T
rho = dict(threshold=float(spearmanr(Adf.v2_lt2, Adf.v2_lt3).statistic),
           window=float(spearmanr(Adf.dropna(subset=['v2_pt_lt2']).v2_lt2, Adf.dropna(subset=['v2_pt_lt2']).v2_pt_lt2).statistic),
           n_window=int(Adf.v2_pt_lt2.notna().sum()), diff_threshold=[float((Adf.v2_lt3 - Adf.v2_lt2).min()), float((Adf.v2_lt3 - Adf.v2_lt2).max())],
           diff_window=[float((Adf.v2_pt_lt2 - Adf.v2_lt2).min()), float((Adf.v2_pt_lt2 - Adf.v2_lt2).max())])
fact('S9.definition', dict(per_city=A, summary=rho), 'omission under alternative definitions; rho = Spearman rank correlation of city omission rates between definitions; diff = range of (alternative - main) over cities',
     'canyon tables', 'B')

def sun(month, lat, hour):
    doy = int(30.4 * (month - 0.5)); dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365); ha = math.radians((hour - 12) * 15)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(dec) * math.cos(lat))) + 180
    return max(math.degrees(el), 5), az % 360
def flags(T, B, hour, tol, epsg):
    g = gpd.GeoDataFrame(T, geometry=gpd.points_from_xy(T.lon, T.lat), crs='EPSG:4326').to_crs(epsg); pts = g.geometry.values
    tx, ty = g.geometry.x.values, g.geometry.y.values
    tree = STRtree(B.geometry.values); pi, bi = tree.query(shapely.buffer(pts, 30.0), predicate='intersects')
    cen = np.c_[B.geometry.centroid.x, B.geometry.centroid.y]; H = B.H.values
    df = pd.DataFrame({'t': pi, 'H': H[bi]}); df['d'] = np.hypot(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi])
    df['az'] = (np.degrees(np.arctan2(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi])) + 360) % 360
    lat = math.radians(T.lat.mean()); mon = T.acq_month.fillna(6).astype(int).values
    sg = {m: sun(m, lat, hour) for m in np.unique(mon)}
    el = np.array([sg[m][0] for m in mon]); az = np.array([sg[m][1] for m in mon])
    df['el'] = el[df.t.values]; df['saz'] = az[df.t.values]
    out = []
    for off in (0, 180):
        dang = np.abs(((df.az - (df.saz + off) + 180) % 360) - 180)
        sw = df[dang <= tol]; sh = (sw.H / np.tan(np.radians(sw.el)) >= sw.d).groupby(sw.t).max()
        s = np.zeros(len(T), int); s[sh.index[sh.values]] = 1; out.append(s)
    return out
def fit(T, s, a):
    d = T.assign(shaded=s, shaded_anti=a)
    m = smf.logit('miss2 ~ logH + shaded + shaded_anti + hw + lbd', data=d).fit(disp=0, cov_type='cluster', cov_kwds={'groups': d.cell250.values})
    ci = np.exp(m.conf_int())
    return dict(OR=float(np.exp(m.params.shaded)), lo=float(ci.loc['shaded', 0]), hi=float(ci.loc['shaded', 1]), OR_anti=float(np.exp(m.params.shaded_anti)),
                share=float(np.mean(s)))
def buildings(c, T, epsg):
    if c == 'taipei':
        B = gpd.read_file(os.path.join(DATA, 'buildings_merged.gpkg')); B = B[B.a >= 20].copy()
        meas = B.h_src.isin(['overture_h', 'floors', 'globfp']) if 'h_src' in B else B.H.notna()
        B['Hm'] = B.H.where(meas)
    else:
        x0, x1, y0, y1 = T.lon.min() - 0.005, T.lon.max() + 0.005, T.lat.min() - 0.005, T.lat.max() + 0.005
        con = duckdb.connect(); con.execute('INSTALL spatial; LOAD spatial;')
        cx = np.floor(T.lon / 0.01).astype(int); cy = np.floor(T.lat / 0.01).astype(int)
        cells = set(zip(cx, cy)); cells |= {(x + i, y + j) for x, y in list(cells) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        con.execute('CREATE TABLE cells(cx INTEGER, cy INTEGER)'); con.executemany('INSERT INTO cells VALUES (?,?)', list(cells))
        d = con.execute(f"""SELECT height,num_floors,wkb FROM (SELECT height,num_floors,wkb, CAST(floor(ST_XMin(ST_GeomFromWKB(wkb))/0.01) AS INTEGER) cx,
                         CAST(floor(ST_YMin(ST_GeomFromWKB(wkb))/0.01) AS INTEGER) cy FROM '{DATA}/dl/overture/{c}.parquet') b JOIN cells USING (cx,cy)""").df()
        B = gpd.GeoDataFrame(d.drop(columns='wkb'), geometry=shapely.from_wkb(d.wkb.apply(bytes)), crs='EPSG:4326').to_crs(epsg)
        B['a'] = B.area; B = B[B.a >= 20].copy(); B['Hm'] = B.height.where(B.height.notna(), B.num_floors * 3.2)
    Bm = B[B.Hm.notna()].copy(); Bm['H'] = Bm.Hm.clip(2, 300)
    Ba = B.copy(); Ba['H'] = Ba.Hm.fillna(Bm.H.median() if len(Bm) else 10.0).clip(2, 300)
    return Ba, Bm
SB, SC = {}, {}
for c in ['taipei', 'tokyo', 'paris', 'berlin', 'saopaulo', 'hongkong', 'dublin', 'vancouver']:
    T = load(c)
    if len(T) > 100000: T = T.sample(100000, random_state=0)
    T = T.reset_index(drop=True)
    epsg = 'EPSG:3826' if c == 'taipei' else (32600 if T.lat.mean() >= 0 else 32700) + int((T.lon.mean() + 180) // 6) + 1
    Ba, Bm = buildings(c, T, epsg)
    SB[c] = {}
    for hour in (10.0, 10.5, 11.5):
        for tol in (25, 35, 45):
            s, a = flags(T, Ba, hour, tol, epsg)
            if s.sum() >= 100: SB[c][f'{hour}|{tol}'] = fit(T, s, a)
    SC[c] = dict(n_all=int(len(Ba)), n_measured=int(len(Bm)))
    for lab, BB in (('all', Ba), ('measured', Bm)):
        if len(BB) < 100: continue
        s, a = flags(T, BB, 10.5, 35, epsg)
        if s.sum() >= 100: SC[c][lab] = fit(T, s, a)
    v = [x['OR'] for x in SB[c].values()]
    log(f"{c}: B range {min(v):.2f}-{max(v):.2f}; C all {SC[c].get('all', {}).get('OR', float('nan')):.2f} measured {SC[c].get('measured', {}).get('OR', float('nan')):.2f}")
fact('S9.solar', SB, 'sunward-flag OR (and anti-solar OR) with flags recomputed for solar time (h, local mean solar time) | azimuth tolerance (deg); buildings with missing height filled by the median measured height; trees subsampled to 100,000 (random_state 0); cluster-robust CI',
     'canyon tables; dl/overture/<city>.parquet; buildings_merged.gpkg (Taipei)', 'B')
fact('S9.buildings', SC, 'sunward-flag OR with footprints of all buildings (missing heights = median measured) versus measured-height footprints only, 10:30 and +-35 deg', 'same', 'B')
save()
