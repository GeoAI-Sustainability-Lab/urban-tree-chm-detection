# -*- coding: utf-8 -*-
"""Pipeline of a city outside the 25 study cities. Stage 1 (no map value is read): area, streets, windows, buildings. Stage 2: CHM v2 windows, positions, composites, acquisition date, features.
Windows: 64 cells of 256 x 256 pixels drawn at random from the cells with at least 10 inventoried trees, as in the study cities."""
import os, sys, math, time, pickle, json, numpy as np, pandas as pd, shapely, duckdb, pyproj
sys.path[:0] = ['workflow', 'workflow', 'workflow']
CS = 'work'; OUT = f'{CS}/fusion/new'; os.makedirs(OUT, exist_ok=True); INV = f'{CS}/fusion/inv'; BASE = 's3://overturemaps-us-west-2/release/2026-11-18.0'
import fusionlib as F
def conn(): c = duckdb.connect(); c.sql("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'; SET threads=8; SET enable_progress_bar=false"); return c
def inventory(c):
    """trees with a valid position; the main cluster within 0.6 degree of the median; records without a height stay in as occupied positions (h = NaN)"""
    d = pd.read_pickle(f'{INV}/raw_{c}.pkl'); d = d[d.lon.notna() & d.lat.notna()].astype(dict(lon=float, lat=float)); d['h'] = pd.to_numeric(d.h, errors='coerce'); k = d.h.between(1, 40); m = np.median(d.loc[k, ['lon', 'lat']].values, 0); d = d[(np.abs(d.lon - m[0]) < 0.6) & (np.abs(d.lat - m[1]) < 0.6)]; d.loc[~d.h.between(1, 40), 'h'] = np.nan; return d.drop_duplicates(['lon', 'lat']).reset_index(drop=True)
def windows(d, seed, n=64, mint=10):
    k = d.h.notna().values; M = F.merc(d.lon.values[k], d.lat.values[k]); ix, iy = np.floor((M[:, 0] + F.R0) / F.RES).astype(int) // 256, np.floor((F.R0 - M[:, 1]) / F.RES).astype(int) // 256
    q = pd.Series(1, index=pd.MultiIndex.from_arrays([iy, ix])).groupby(level=[0, 1]).size(); q = q[q >= mint]; j = np.random.default_rng(seed).choice(len(q), min(n, len(q)), replace=False); return np.array([(int(b * 256), int(a * 256)) for a, b in q.index[np.sort(j)]]), len(q)
def boxes(O, pad): """window boxes in degrees with a margin in metres"""; lo0, la1 = F.lonlat(O[:, 0] * F.RES - F.R0, F.R0 - O[:, 1] * F.RES); lo1, la0 = F.lonlat((O[:, 0] + 256) * F.RES - F.R0, F.R0 - (O[:, 1] + 256) * F.RES); p = pad / 111000.; q = p / np.cos(np.radians(la0)); return np.c_[lo0 - q, la0 - p, lo1 + q, la1 + p]
def overture(O, theme, typ, cols, where, pad):
    b = boxes(O, pad); X0, Y0, X1, Y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(); con = conn(); con.register('w', pd.DataFrame(b, columns=['a', 'b', 'c', 'd']))
    return con.execute(f"WITH s AS (SELECT {cols}, geometry AS wkb, bbox FROM read_parquet('{BASE}/theme={theme}/type={typ}/*', hive_partitioning=1) WHERE bbox.xmin <= {X1} AND bbox.xmax >= {X0} AND bbox.ymin <= {Y1} AND bbox.ymax >= {Y0} {where}) SELECT * EXCLUDE (bbox) FROM s WHERE EXISTS (SELECT 1 FROM w WHERE s.bbox.xmin <= w.c AND s.bbox.xmax >= w.a AND s.bbox.ymin <= w.d AND s.bbox.ymax >= w.b)").df()
def stage1(c, seed):
    t = time.time(); d = inventory(c); O, nc = windows(d, seed); s = overture(O, 'transportation', 'segment', 'class', "AND subtype = 'road' AND class IN ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street')", 60); b = overture(O, 'buildings', 'building', 'height, num_floors', '', 200)
    pickle.dump(dict(origin=O, cells=nc, trees=d, streets=[bytes(x) for x in s.wkb], bld=[bytes(x) for x in b.wkb], height=pd.to_numeric(b.height).values.astype(float), floors=pd.to_numeric(b.num_floors).values.astype(float)), open(f'{OUT}/s1_{c}.pkl', 'wb')); return f"{c}: {len(d)} records, {int(d.h.notna().sum())} with height, {int((d.h >= 8).sum())} >= 8 m, {nc} cells, {len(O)} windows, {len(s)} streets, {len(b)} buildings ({np.isfinite(pd.to_numeric(b.height)).mean():.2f} with height), {time.time() - t:.0f} s"
if __name__ == '__main__': print(stage1(sys.argv[1], int(sys.argv[2])), flush=True); sys.stdout.flush(); os._exit(0)
