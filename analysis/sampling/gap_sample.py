# -*- coding: utf-8 -*-
"""Control positions for the specificity of the detection rule (input of verify stage 19).

Usage: python3 gap_sample.py <city> [<city> ...]      writes $S/cities/<city>_ctrl.csv

Per city, CHM v2 (Meta / WRI, zoom-10 quadkey tiles, EPSG:3857, 1.194 m Web Mercator pixels) is read around four kinds of points:
  tree    : a fixed-seed random sample of N_TREE trees of the analysis population (non-tree records excluded)
  gap     : midpoints between a population tree and its nearest registered tree when the two are 24-60 m apart and no
            registered tree of the full inventory lies within 12 m of the midpoint (up to N_GAP, fixed seed)
  nontree : every inventory record of the pre-v21 frame whose species field labels a vacant planting site, stump or dead tree
  vacant  : Los Angeles County only, the records with Status = 'Vacant' that were dropped when the inventory was harvested
For every point the maximum of the square window of half-width k pixels (k = 0..8, i.e. 1 x 1 to 17 x 17 pixels) is stored as m0..m8.
m2 is the 5 x 5 pixel window of the main analysis; for tree points it must reproduce the stored value (checked in stage 19).
Tiles are downloaded one at a time and deleted after sampling."""
import os, sys, math, json, subprocess, time
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from scipy.spatial import cKDTree
import pyproj
S = 'data_root'
sys.path.insert(0, os.path.join(S, 'ms6', 'verify')); sys.argv = [sys.argv[0]] + sys.argv[1:]
from vlib import load, nontree_mask, DATA
BASE = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'
SEED = 20261111; N_TREE = 4000; N_GAP = 4000; K = 8; D_LO, D_HI, D_CLEAR = 24.0, 60.0, 12.0
TMP = os.path.join(S, 'tmp_tiles'); os.makedirs(TMP, exist_ok=True)
TR = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)

def quadkey(lon, lat, z=10):
    n = 2 ** z; x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n); q = ''
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if x & m: d += 1
        if y & m: d += 2
        q += str(d)
    return q

def all_registered(c):
    """Coordinates of every record of the harvested inventory (also those outside the analysis population)."""
    f = os.path.join(S, 'cities', f'{c}_trees_std.csv')
    if c == 'taipei':
        t = pd.concat([pd.read_csv(os.path.join(S, 'dl', n), usecols=['TWD97X', 'TWD97Y']) for n in ('TaipeiTree.csv', 'TaipeiParkTree.csv')])
        lon, lat = pyproj.Transformer.from_crs(3826, 4326, always_xy=True).transform(t.TWD97X.values, t.TWD97Y.values)
        return pd.DataFrame(dict(lon=lon, lat=lat)).dropna()
    if c == 'paris':
        t = pd.read_csv(os.path.join(S, 'dl/cities/paris_arbres.csv'), sep=';'); ll = t.geo_point_2d.str.split(',', expand=True).astype(float)
        return pd.DataFrame(dict(lon=ll[1], lat=ll[0])).dropna()
    if c == 'vancouver':
        t = pd.read_csv(os.path.join(S, 'dl/cities/vancouver_trees.csv'), sep=';'); ll = t.geo_point_2d.astype(str).str.split(',', expand=True)
        return pd.DataFrame(dict(lon=pd.to_numeric(ll[1], errors='coerce'), lat=pd.to_numeric(ll[0], errors='coerce'))).dropna()
    if c == 'wien':
        return pd.read_csv(os.path.join(S, 'dl/cities/wien_baum.csv'), usecols=['lon', 'lat']).dropna()
    return pd.read_csv(f, usecols=['lon', 'lat'], low_memory=False).dropna()

def points(c):
    rng = np.random.default_rng(SEED)
    T = load(c, keep_nontree=True)
    P = T[~T.nontree]
    tr = P.sample(min(N_TREE, len(P)), random_state=int(rng.integers(1 << 31)))
    out = [pd.DataFrame(dict(kind='tree', row=tr.row.values, lon=tr.lon.values, lat=tr.lat.values))]
    nt = T[T.nontree]
    if len(nt): out.append(pd.DataFrame(dict(kind='nontree', row=nt.row.values, lon=nt.lon.values, lat=nt.lat.values)))
    # gaps
    A = all_registered(c); A = pd.concat([A, T[['lon', 'lat']]]).drop_duplicates()
    lat0 = float(T.lat.median()); kx = 111320 * math.cos(math.radians(lat0)); ky = 110540
    axy = np.c_[A.lon.values * kx, A.lat.values * ky]; tree = cKDTree(axy)
    pxy = np.c_[P.lon.values * kx, P.lat.values * ky]
    d, j = tree.query(pxy, k=2); d1 = d[:, 1]; j1 = j[:, 1]          # nearest registered tree other than the tree itself
    same = d[:, 0] > 1e-6                                              # tree not found as its own nearest point (should not happen)
    ok = (d1 >= D_LO) & (d1 <= D_HI) & ~same
    mid = (pxy[ok] + axy[j1[ok]]) / 2
    dm, _ = tree.query(mid, k=1); mid = mid[dm >= D_CLEAR]
    mid = np.unique(np.round(mid, 1), axis=0)
    n_all = len(mid)
    if len(mid) > N_GAP: mid = mid[rng.choice(len(mid), N_GAP, replace=False)]
    out.append(pd.DataFrame(dict(kind='gap', row=-1, lon=mid[:, 0] / kx, lat=mid[:, 1] / ky)))
    if c == 'lacounty':
        rows = []
        with open(os.path.join(S, 'dl/cities/lacounty_raw/lacounty_trees.jsonl')) as f:
            for line in f:
                r = json.loads(line)
                if r['properties'].get('Status') == 'Vacant' and r.get('geometry'):
                    rows.append(r['geometry']['coordinates'][:2])
        V = pd.DataFrame(rows, columns=['lon', 'lat']).dropna().drop_duplicates()
        out.append(pd.DataFrame(dict(kind='vacant', row=-1, lon=V.lon.values, lat=V.lat.values)))
    D = pd.concat(out, ignore_index=True)
    print(c, D.kind.value_counts().to_dict(), 'gap candidates', n_all, 'registered', len(A), flush=True)
    return D

def sample(c):
    D = points(c)
    X, Y = TR.transform(D.lon.values, D.lat.values)
    D['q'] = [quadkey(lo, la) for lo, la in zip(D.lon, D.lat)]
    M = np.full((len(D), K + 1), np.nan, dtype=np.float32)
    for q, g in D.groupby('q'):
        f = os.path.join(TMP, f'{c}_{q}.tif'); t0 = time.time()
        for attempt in range(4):
            rc = subprocess.run(['curl', '-sS', '-L', '-f', '-m', '1800', '-o', f, f'{BASE}/{q}.tif'], capture_output=True)
            if rc.returncode == 0 and os.path.exists(f) and os.path.getsize(f) > 1000: break
            time.sleep(10)
        else:
            print('  DOWNLOAD FAILED', q, rc.stderr.decode()[:200], flush=True); continue
        with rasterio.open(f) as src:
            inv = ~src.transform; H, W = src.height, src.width
            for i in g.index:
                cc, rr = inv * (X[i], Y[i]); cc = int(math.floor(cc)); rr = int(math.floor(rr))
                if not (0 <= rr < H and 0 <= cc < W): continue
                a = src.read(1, window=Window(cc - K, rr - K, 2 * K + 1, 2 * K + 1), boundless=True, fill_value=255).astype(np.float32)
                a[a > 250] = np.nan
                for k in range(K + 1):
                    w = a[K - k:K + k + 1, K - k:K + k + 1]
                    if np.isfinite(w).any(): M[i, k] = np.nanmax(w)
        os.remove(f)
        print(f'  {q}: {len(g)} points, {time.time() - t0:.0f}s', flush=True)
    for k in range(K + 1): D[f'm{k}'] = M[:, k]
    D.drop(columns='q').to_csv(os.path.join(S, 'cities', f'{c}_ctrl.csv'), index=False)
    print(c, 'written', len(D), 'missing', int(np.isnan(M[:, 2]).sum()), flush=True)

if __name__ == '__main__':
    for c in sys.argv[1:]:
        if os.path.exists(os.path.join(S, 'cities', f'{c}_ctrl.csv')): print(c, 'exists, skipped'); continue
        sample(c)
