# -*- coding: utf-8 -*-
"""CHM v1 and CHM v2 at the between-tree midpoints of stage 19 (input of verify stage 34).

Usage: python3 tools/gap_v1_sample.py <points_dir> [<city> ...]
Reads <points_dir>/<city>_points.csv (tools/gap_points_v38.py: the sampled trees and midpoints of tools/gap_sample.py, same rule and
seed) and writes <points_dir>/<city>_gapv1.csv with, for every midpoint and for the first N_CHECK sampled trees,
  v1_m2, v2_m2 : maximum of the 5 x 5 pixel window centred on the pixel that contains the point (the detection window of the
                 analysis; values above 250 are no-data, a window without a valid pixel is left empty)
  v1_pt, v2_pt : the value of that pixel
Both products are read from the public tiles by windowed HTTPS reads (GDAL /vsicurl/): CHM v1 from the zoom-9 quadkey tiles
(65,536 x 65,536 pixels, one strip per row) and CHM v2 from the zoom-10 tiles (32,768 x 32,768 pixels, 512-pixel blocks). The two
grids share the 1.194 m Web Mercator pixel, so a point falls in the same pixel of both. Windows that cross a tile edge are completed
from the neighbouring tile. The sampled trees are re-read to check the reader against the stored per-tree values (stage 34)."""
import os, sys, math, time, threading
from concurrent.futures import ThreadPoolExecutor
# (certificate settings of the analysis environment removed)
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'; os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif'
os.environ['GDAL_HTTP_MAX_RETRY'] = '8'; os.environ['GDAL_HTTP_RETRY_DELAY'] = '2'; os.environ['GDAL_HTTP_TIMEOUT'] = '120'
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from pyproj import Transformer

R0 = 20037508.342789244
PROD = {'v1': dict(base='https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm', z=9, n=65536),
        'v2': dict(base='https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm', z=10, n=32768)}
RES = 2 * R0 / (2 ** 9 * 65536); assert abs(RES - 2 * R0 / (2 ** 10 * 32768)) < 1e-12
N_CHECK = 200; THREADS = 16
TR = Transformer.from_crs(4326, 3857, always_xy=True)
_loc = threading.local()


def quadkey(tx, ty, z):
    q = ''
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if tx & m: d += 1
        if ty & m: d += 2
        q += str(d)
    return q


def _ds(prod, tx, ty):
    if not hasattr(_loc, 'd'): _loc.d = {}
    k = (prod, tx, ty)
    if k not in _loc.d:
        P = PROD[prod]; url = f"/vsicurl/{P['base']}/{quadkey(tx, ty, P['z'])}.tif"
        for attempt in range(5):
            try:
                _loc.d[k] = rasterio.open(url); break
            except Exception as e:
                err = e; time.sleep(3 * (attempt + 1))
        else:
            raise err
    return _loc.d[k]


def window(prod, row, col):
    """5 x 5 window around the global pixel (row, col): array with NaN for no-data, completed across tile edges."""
    N = PROD[prod]['n']; a = np.full((5, 5), np.nan, np.float32)
    r0, c0 = row - 2, col - 2
    for ty in sorted({(r0 + i) // N for i in range(5)}):
        for tx in sorted({(c0 + j) // N for j in range(5)}):
            rr = [i for i in range(5) if (r0 + i) // N == ty]; cc = [j for j in range(5) if (c0 + j) // N == tx]
            for attempt in range(5):
                try:
                    b = _ds(prod, tx, ty).read(1, window=Window(c0 + cc[0] - tx * N, r0 + rr[0] - ty * N, len(cc), len(rr))); break
                except Exception as e:
                    err = e; _loc.d.pop((prod, tx, ty), None); time.sleep(3 * (attempt + 1))
            else:
                raise err
            b = b.astype(np.float32); b[b > 250] = np.nan
            a[rr[0]:rr[0] + len(rr), cc[0]:cc[0] + len(cc)] = b
    return a


def one(args):
    i, row, col = args; out = [i]
    for prod in ('v1', 'v2'):
        a = window(prod, row, col)
        out += [float(np.nanmax(a)) if np.isfinite(a).any() else np.nan, float(a[2, 2])]
    return out


def sample(d, c):
    D = pd.read_csv(os.path.join(d, f'{c}_points.csv'))
    S = pd.concat([D[D.kind == 'gap'], D[D.kind == 'tree'].head(N_CHECK)], ignore_index=True)
    X, Y = TR.transform(S.lon.values, S.lat.values)
    col = np.floor((X + R0) / RES).astype(np.int64); row = np.floor((R0 - Y) / RES).astype(np.int64)
    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        got = list(ex.map(one, [(i, int(row[i]), int(col[i])) for i in range(len(S))]))
    G = pd.DataFrame(got, columns=['i', 'v1_m2', 'v1_pt', 'v2_m2', 'v2_pt']).set_index('i').sort_index()
    for k in G.columns: S[k] = G[k].values
    S.to_csv(os.path.join(d, f'{c}_gapv1.csv'), index=False)
    g = S[S.kind == 'gap']
    print(f"{c}: {len(S)} points in {time.time() - t0:.0f}s, gaps {len(g)}, v1 >= 2 m {float((g.v1_m2 >= 2).mean()) if len(g) else float('nan'):.4f}, "
          f"v2 >= 2 m {float((g.v2_m2 >= 2).mean()) if len(g) else float('nan'):.4f}, empty v1 {int(g.v1_m2.isna().sum())} v2 {int(g.v2_m2.isna().sum())}", flush=True)


if __name__ == '__main__':
    d = sys.argv[1]
    cities = sys.argv[2:] or sorted(f[:-11] for f in os.listdir(d) if f.endswith('_points.csv'))
    for c in cities:
        if os.path.exists(os.path.join(d, f'{c}_gapv1.csv')): print(c, 'exists, skipped'); continue
        sample(d, c)
