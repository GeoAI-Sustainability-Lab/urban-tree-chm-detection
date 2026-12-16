# -*- coding: utf-8 -*-
"""Co-registration check (input of verify stage 19): detection of the sampled trees after shifting every point.

Usage: python3 shift_sample.py <city> [...]     writes $S/cities/<city>_shift.csv
For the 'tree' points of cities/<city>_ctrl.csv, the 5 x 5 pixel window maximum of CHM v2 is recomputed with the window centre
moved by (dx, dy) pixels, dx, dy in -8, -6, ..., 8 (81 offsets, up to about 9.5 m in Web Mercator pixels). One row per tree and
offset would be large, so the file stores per tree the 81 maxima as columns s_<dx>_<dy> (dx to the east, dy to the south, pixels).
If the trees and the map are co-registered, detection is highest at the zero offset."""
import os, sys, math, subprocess, time
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
import pyproj
S = 'data_root'
sys.path.insert(0, os.path.join(S, 'tools')); sys.path.insert(0, os.path.join(S, 'ms6', 'verify'))
BASE = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'
TMP = os.path.join(S, 'tmp_tiles'); os.makedirs(TMP, exist_ok=True)
TR = pyproj.Transformer.from_crs(4326, 3857, always_xy=True); OFF = list(range(-8, 9, 2)); R = 10

def quadkey(lon, lat, z=10):
    n = 2 ** z; x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n); q = ''
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if x & m: d += 1
        if y & m: d += 2
        q += str(d)
    return q

def run(c):
    D = pd.read_csv(os.path.join(S, 'cities', f'{c}_ctrl.csv')); D = D[D.kind == 'tree'].reset_index(drop=True)
    X, Y = TR.transform(D.lon.values, D.lat.values); D['q'] = [quadkey(a, b) for a, b in zip(D.lon, D.lat)]
    M = np.full((len(D), len(OFF) * len(OFF)), np.nan, dtype=np.float32)
    for q, g in D.groupby('q'):
        f = os.path.join(TMP, f'shift_{c}_{q}.tif')
        for attempt in range(4):
            rc = subprocess.run(['curl', '-sS', '-L', '-f', '-m', '1800', '-o', f, f'{BASE}/{q}.tif'], capture_output=True)
            if rc.returncode == 0 and os.path.exists(f) and os.path.getsize(f) > 1000: break
            time.sleep(10)
        else:
            print('  DOWNLOAD FAILED', q, flush=True); continue
        with rasterio.open(f) as src:
            inv = ~src.transform
            for i in g.index:
                cc, rr = inv * (X[i], Y[i]); cc = int(math.floor(cc)); rr = int(math.floor(rr))
                a = src.read(1, window=Window(cc - R, rr - R, 2 * R + 1, 2 * R + 1), boundless=True, fill_value=255).astype(np.float32); a[a > 250] = np.nan
                k = 0
                for dy in OFF:
                    for dx in OFF:
                        w = a[R + dy - 2:R + dy + 3, R + dx - 2:R + dx + 3]
                        if np.isfinite(w).any(): M[i, k] = np.nanmax(w)
                        k += 1
        os.remove(f); print(f'  {q}: {len(g)}', flush=True)
    out = pd.DataFrame(M, columns=[f's_{dx}_{dy}' for dy in OFF for dx in OFF]); out.insert(0, 'row', D.row.values)
    out.to_csv(os.path.join(S, 'cities', f'{c}_shift.csv'), index=False)
    print(c, 'zero-offset equals m2:', float((out['s_0_0'].values == D.m2.values).mean()), flush=True)

if __name__ == '__main__':
    for c in sys.argv[1:]:
        if os.path.exists(os.path.join(S, 'cities', f'{c}_shift.csv')): continue
        run(c)
