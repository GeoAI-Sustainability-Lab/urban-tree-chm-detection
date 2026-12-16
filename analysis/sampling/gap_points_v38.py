# -*- coding: utf-8 -*-
"""Regenerate the control points of tools/gap_sample.py (same rule, same seed) from the archived raw inventories, without reading the CHM.
The sampled trees and the between-tree midpoints of stage 19 are reproduced so that CHM v1 can be read at the same midpoints (stage 34).
usage: python3 tools/gap_points_v38.py <out_dir> [<city> ...]     writes <out_dir>/<city>_points.csv (kind, row, lon, lat)
The per-tree tables are read from $MS6_DATA_ROOT (the tables of 2026-10-19 that the stage-19 samples were drawn from)."""
import os, sys, math, json, glob, io, gzip
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import pyproj
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'code')); sys.path.insert(0, os.path.join(ROOT, 'verify'))
OUT = sys.argv[1]; ARGS = sys.argv[2:]; sys.argv = [os.path.join(ROOT, 'tools', 'gap_points_v38.py')]
import f6base; f6base.vlib()
from vlib import load, CITIES
RAW = 'project/outputs'
SEED = 20261111; N_TREE = 4000; N_GAP = 4000; D_LO, D_HI, D_CLEAR = 24.0, 60.0, 12.0


def std(c):
    fs = sorted(glob.glob(f'{RAW}/inbox[34]/raw/{c}_trees_std.csv.gz*'))
    assert fs, c
    if len(fs) == 1: return pd.read_csv(fs[0], usecols=['lon', 'lat'], low_memory=False).dropna()
    raw = b''.join(open(f, 'rb').read() for f in fs)                      # bogota: two parts of one gzip file
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)), usecols=['lon', 'lat'], low_memory=False).dropna()


def all_registered(c):
    """Coordinates of every record of the harvested inventory (also those outside the analysis population), as in gap_sample.py."""
    if c == 'taipei':
        t = pd.concat([pd.read_csv(f'{RAW}/taipei_src/raw/{n}', usecols=['TWD97X', 'TWD97Y']) for n in ('TaipeiTree.csv', 'TaipeiParkTree.csv')])
        lon, lat = pyproj.Transformer.from_crs(3826, 4326, always_xy=True).transform(t.TWD97X.values, t.TWD97Y.values)
        return pd.DataFrame(dict(lon=lon, lat=lat)).dropna()
    if c == 'paris':
        t = pd.read_csv(f'{RAW}/inbox2/raw/paris_arbres.csv.gz', sep=';'); ll = t.geo_point_2d.str.split(',', expand=True).astype(float)
        return pd.DataFrame(dict(lon=ll[1], lat=ll[0])).dropna()
    if c == 'vancouver':
        t = pd.read_csv(f'{RAW}/inbox2/raw/vancouver_trees.csv.gz', sep=';'); ll = t.geo_point_2d.astype(str).str.split(',', expand=True)
        return pd.DataFrame(dict(lon=pd.to_numeric(ll[1], errors='coerce'), lat=pd.to_numeric(ll[0], errors='coerce'))).dropna()
    if c == 'wien':
        return pd.read_csv(f'{RAW}/inbox2/raw/wien_baum.csv.gz', usecols=['lon', 'lat']).dropna()
    return std(c)


def points(c):
    rng = np.random.default_rng(SEED)
    T = load(c, keep_nontree=True)
    P = T[~T.nontree]
    tr = P.sample(min(N_TREE, len(P)), random_state=int(rng.integers(1 << 31)))
    out = [pd.DataFrame(dict(kind='tree', row=tr.row.values, lon=tr.lon.values, lat=tr.lat.values))]
    A = all_registered(c); A = pd.concat([A, T[['lon', 'lat']]]).drop_duplicates()
    lat0 = float(T.lat.median()); kx = 111320 * math.cos(math.radians(lat0)); ky = 110540
    axy = np.c_[A.lon.values * kx, A.lat.values * ky]; tree = cKDTree(axy)
    pxy = np.c_[P.lon.values * kx, P.lat.values * ky]
    d, j = tree.query(pxy, k=2); d1 = d[:, 1]; j1 = j[:, 1]
    same = d[:, 0] > 1e-6
    ok = (d1 >= D_LO) & (d1 <= D_HI) & ~same
    mid = (pxy[ok] + axy[j1[ok]]) / 2
    dm, _ = tree.query(mid, k=1); mid = mid[dm >= D_CLEAR]
    mid = np.unique(np.round(mid, 1), axis=0)
    n_all = len(mid)
    if len(mid) > N_GAP: mid = mid[rng.choice(len(mid), N_GAP, replace=False)]
    out.append(pd.DataFrame(dict(kind='gap', row=-1, lon=mid[:, 0] / kx, lat=mid[:, 1] / ky)))
    D = pd.concat(out, ignore_index=True)
    v2 = T.set_index('row').loc[tr.row.values, 'v2'].values
    print(c, D.kind.value_counts().to_dict(), 'gap candidates', n_all, 'registered', len(A), 'tree_5px', round(float((v2 >= 2).mean()), 6), flush=True)
    return D


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for c in (ARGS or CITIES):
        f = os.path.join(OUT, f'{c}_points.csv')
        if os.path.exists(f): print(c, 'exists'); continue
        points(c).to_csv(f, index=False)
