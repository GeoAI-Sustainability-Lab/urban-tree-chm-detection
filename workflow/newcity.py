# -*- coding: utf-8 -*-
"""Cut-outs of a city, before any value of the map is read: windows, inventoried trees, streets and building footprints around the windows (Overture Maps); in the benchmark cities the streets of the administrative area.
The windows are those of data/windows.csv. They were drawn at random from the cells of 256 x 256 pixels with at least 10 inventoried trees, up to 64 per city; draw() repeats the rule for a new city.
Writes work/fusion/new/s1_<city>.pkl. usage: newcity.py <city>"""
import os, sys, time, pickle, numpy as np, pandas as pd, duckdb, shapely
import fusionlib as F, inventory
OUT = 'work/fusion/new'; BASE = 's3://overturemaps-us-west-2/release/2026-11-18.0'; ROADS = "subtype = 'road' AND class IN ('primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street')"
def conn(): c = duckdb.connect(); c.sql("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'; SET threads=8; SET enable_progress_bar=false"); return c
def draw(d, seed, n=64, mint=10):
    """windows at random from the cells with at least mint trees"""
    k = d.h.notna().values; M = F.merc(d.lon.values[k], d.lat.values[k]); ix, iy = np.floor((M[:, 0] + F.R0) / F.RES).astype(int) // 256, np.floor((F.R0 - M[:, 1]) / F.RES).astype(int) // 256
    q = pd.Series(1, index=pd.MultiIndex.from_arrays([iy, ix])).groupby(level=[0, 1]).size(); q = q[q >= mint]; j = np.random.default_rng(seed).choice(len(q), min(n, len(q)), replace=False); return np.array([(int(b * 256), int(a * 256)) for a, b in q.index[np.sort(j)]])
def boxes(O, pad, size=256):
    """window boxes in degrees with a margin in metres"""
    lo0, la1 = F.lonlat(O[:, 0] * F.RES - F.R0, F.R0 - O[:, 1] * F.RES); lo1, la0 = F.lonlat((O[:, 0] + size) * F.RES - F.R0, F.R0 - (O[:, 1] + size) * F.RES); p = pad / 111000.; q = p / np.cos(np.radians(la0)); return np.c_[lo0 - q, la0 - p, lo1 + q, la1 + p]
def overture(O, theme, typ, cols, where, pad, size=256):
    """records of one Overture type whose bounding box touches a window"""
    b = boxes(O, pad, size); X0, Y0, X1, Y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(); con = conn(); con.register('w', pd.DataFrame(b, columns=['a', 'b', 'c', 'd']))
    return con.execute(f"WITH s AS (SELECT {cols}, geometry AS wkb, bbox FROM read_parquet('{BASE}/theme={theme}/type={typ}/*', hive_partitioning=1) WHERE bbox.xmin <= {X1} AND bbox.xmax >= {X0} AND bbox.ymin <= {Y1} AND bbox.ymax >= {Y0} {where}) SELECT * EXCLUDE (bbox) FROM s WHERE EXISTS (SELECT 1 FROM w WHERE s.bbox.xmin <= w.c AND s.bbox.xmax >= w.a AND s.bbox.ymin <= w.d AND s.bbox.ymax >= w.b)").df()
def footprints(O, pad=200., size=256): return [bytes(x) for x in overture(O, 'buildings', 'building', 'id', '', pad, size).wkb]
def by_cell(b, lon, lat, size=.01):
    """footprints read by cell of 0.01 degree, the cell of the lower left corner: those in the cells of the points and in the cells around them. The benchmark cities are read in this way, first around the inventoried trees and then around the sampled positions (newcity2.py, coreg_dev.py), so a window without positions has no footprints and is matched with the composite only"""
    P = set(zip(*[np.floor(np.asarray(v, float) / size).astype(int).tolist() for v in (lon, lat)])); K = {(i + u, j + v) for i, j in P for u in (-1, 0, 1) for v in (-1, 0, 1)}; k = np.floor(shapely.bounds(shapely.from_wkb(b))[:, :2] / size).astype(int); return [x for x, (i, j) in zip(b, k) if (i, j) in K]
def area(d):
    """administrative area of a city: the smallest division of the Overture release that holds at least 95% of (a sample of) the trees"""
    xy = d[['lon', 'lat']].values; s = xy[np.random.default_rng(1).choice(len(xy), min(len(xy), 4000), replace=False)]; mx, my = np.median(xy, 0)
    D = conn().sql(f"SELECT geometry AS wkb FROM read_parquet('{BASE}/theme=divisions/type=division_area/*', hive_partitioning=1) WHERE bbox.xmin <= {mx} AND bbox.xmax >= {mx} AND bbox.ymin <= {my} AND bbox.ymax >= {my}").df(); G = shapely.from_wkb([bytes(b) for b in D.wkb]); P = shapely.points(s)
    inside = np.array([shapely.contains(g, P).mean() for g in G]); size = np.array([shapely.area(shapely.transform(g, lambda a: np.c_[a[:, 0] * 111.32 * np.cos(np.radians(my)), a[:, 1] * 110.57])) for g in G]); k = np.where(inside >= .95)[0]; return G[k[np.argmin(size[k])]]
def area_streets(A):
    """streets that touch an administrative area, all of them and in the order of the release. A tree at the same distance from two segments goes to the one that the search tree returns first, which depends on the segments it holds"""
    x0, y0, x1, y1 = A.bounds; w = conn().sql(f"SELECT geometry AS wkb FROM read_parquet('{BASE}/theme=transportation/type=segment/*', hive_partitioning=1) WHERE bbox.xmin <= {x1} AND bbox.xmax >= {x0} AND bbox.ymin <= {y1} AND bbox.ymax >= {y0} AND {ROADS}").df().wkb
    w = [bytes(x) for x in w]; shapely.prepare(A); k = shapely.intersects(A, shapely.from_wkb(w)); return [x for x, i in zip(w, k) if i]
def stage1(c):
    t = time.time(); d = inventory.trees(c); O = inventory.windows(c); b = footprints(O)
    if c in inventory.BENCHMARK: b = by_cell(b, d.lon, d.lat)
    s = area_streets(area(d)) if c in inventory.BENCHMARK else [bytes(x) for x in overture(O, 'transportation', 'segment', 'class', f'AND {ROADS}', 60).wkb]
    os.makedirs(OUT, exist_ok=True); pickle.dump(dict(origin=O, trees=d, streets=s, bld=b), open(f'{OUT}/s1_{c}.pkl', 'wb')); return f"{c}: {len(d)} records, {int(d.h.notna().sum())} with height, {int((d.h >= 8).sum())} >= 8 m, {len(O)} windows, {len(s)} streets, {len(b)} buildings, {time.time() - t:.0f} s"
if __name__ == '__main__': print(stage1(sys.argv[1]), flush=True); sys.stdout.flush(); os._exit(0)
