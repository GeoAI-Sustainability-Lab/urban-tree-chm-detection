"""Per-tree tables with the building covariates rebuilt from Overture Maps 2026-11-18.0 (same functions and fill rule as stage 31).
For every row of each canyon table (no population filter): cell250 (250-m cell in UTM, Taipei TWD97), shaded and shaded_anti
(10:30 local mean solar time, +-35 deg, mid-month day of the v1 acquisition month), bld_dist, bld_hmean30, hw, sun_el, sun_az.
The values of the 2026-10-19 tables are kept with the suffix _old. Output: <data_root>/cities_v34/<city>_canyon.csv.gz and
<data_root>/trees_canyon_v34.csv.gz (Taipei).  usage: python3 -I enrich_tables.py <data_root> [city ...]"""
import os, sys, math, json
import numpy as np, pandas as pd, geopandas as gpd, shapely, duckdb, pyproj
from shapely.strtree import STRtree
from scipy.spatial import cKDTree as KD
D = sys.argv[1]; EXT = os.path.join(D, 'dl', 'overture_20261118'); OUT = os.path.join(D, 'cities_v34'); os.makedirs(OUT, exist_ok=True)
CITIES = sys.argv[2:] or ['taipei'] + sorted(f[:-len('_canyon.csv.gz')] for f in os.listdir(os.path.join(D, 'cities')) if f.endswith('_canyon.csv.gz'))

def buildings(c, epsg, txy):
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
    B['H'] = np.clip(H, 2, 300); return B, cen

def sun(month, lat, hour=10.5):
    doy = int(30.4 * (month - 0.5)); dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + doy) / 365); ha = math.radians((hour - 12) * 15)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(dec) * math.cos(lat))) + 180
    return max(math.degrees(el), 5), az % 360

for c in CITIES:
    if c == 'taipei':
        src = os.path.join(D, 'trees_canyon.csv.gz'); dst = os.path.join(D, 'trees_canyon_v34.csv.gz')
        T = pd.read_csv(src, low_memory=False)
        A = pd.read_csv(os.path.join(D, 'cities', 'taipei_trees_chm_v25.csv.gz'), usecols=['src_id', 'v1_acq'])
        acq = T[['TreeID']].merge(A, left_on='TreeID', right_on='src_id', how='left').v1_acq.values
        tx, ty = T.TWD97X.values.astype(float), T.TWD97Y.values.astype(float); epsg = 3826
        lon, lat = pyproj.Transformer.from_crs(3826, 4326, always_xy=True).transform(tx, ty); lat0 = float(np.nanmean(lat))
    else:
        src = os.path.join(D, 'cities', f'{c}_canyon.csv.gz'); dst = os.path.join(OUT, f'{c}_canyon.csv.gz')
        T = pd.read_csv(src, low_memory=False); acq = T.v1_acq.values; lat0 = float(T.lat.mean())
        epsg = (32600 if lat0 >= 0 else 32700) + int((T.lon.mean() + 180) // 6) + 1
        tx, ty = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(T.lon.values, T.lat.values); tx, ty = np.asarray(tx), np.asarray(ty)
    B, cen = buildings(c, epsg, np.c_[tx, ty])
    pts = shapely.points(tx, ty); tree = STRtree(B.geometry.values)
    nn = tree.nearest(pts); dist = shapely.distance(pts, B.geometry.values[nn])
    pi, bi = tree.query(shapely.buffer(pts, 30.0), predicate='intersects')
    P = pd.DataFrame({'t': pi, 'H': B.H.values[bi], 'd': np.hypot(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi]),
                      'az': (np.degrees(np.arctan2(cen[bi, 0] - tx[pi], cen[bi, 1] - ty[pi])) + 360) % 360})
    n = len(T); hmean = P.groupby('t').H.mean().reindex(range(n)).fillna(0).values
    mon = pd.to_datetime(pd.Series(acq), errors='coerce').dt.month.fillna(6).astype(int).values
    sg = {m: sun(m, math.radians(lat0)) for m in np.unique(mon)}
    el = np.array([sg[m][0] for m in mon]); az = np.array([sg[m][1] for m in mon])
    e = el[P.t.values]; s_az = az[P.t.values]; fl = []
    for off in (0, 180):
        dang = np.abs(((P.az.values - (s_az + off) + 180) % 360) - 180); k = dang <= 35
        hit = (P.H.values[k] / np.tan(np.radians(e[k]))) >= P.d.values[k]
        f = np.zeros(n, int); f[np.unique(P.t.values[k][hit])] = 1; fl.append(f)
    for col in ('shaded', 'shaded_anti', 'bld_dist', 'bld_hmean30', 'hw', 'sun_el', 'sun_az', 'cell250'):
        if col in T: T = T.rename(columns={col: col + '_old'})
    T['shaded'] = fl[0]; T['shaded_anti'] = fl[1]; T['bld_dist'] = dist; T['bld_hmean30'] = hmean
    T['hw'] = hmean / (2 * np.clip(dist, 1, 60)); T['sun_el'] = el; T['sun_az'] = az
    T['cell250'] = np.floor(tx / 250).astype(np.int64) * 100000 + np.floor(ty / 250).astype(np.int64)
    T.to_csv(dst, index=False, compression={'method': 'gzip', 'mtime': 0})
    agree = float((T.shaded.values == T.shaded_old.fillna(-1).values).mean()) if 'shaded_old' in T else float('nan')
    print(json.dumps(dict(city=c, rows=n, shaded=int(T.shaded.sum()), shaded_anti=int(T.shaded_anti.sum()), agree_old=round(agree, 4), out=dst)), flush=True)
