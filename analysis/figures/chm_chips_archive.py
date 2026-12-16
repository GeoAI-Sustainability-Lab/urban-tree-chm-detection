# -*- coding: utf-8 -*-
"""Save the CHM v2 windows shown in Fig. S10 (ten representative trees) and Fig. S14 (four undetected trees) as GeoTIFFs.

Each window is cut from the public CHM v2 tile (EPSG:3857, pixel values unchanged, values above 250 are no data) around the
inventory point, with the same size as in the figures: at least 60 ground metres a side, i.e. 2 n + 1 pixels with
n = ceil(30 / (pixel size x cos(latitude))). Pixels outside the tile are written as 255.
usage: python3 code/chm_chips_archive.py OUTDIR
Writes OUTDIR/<case>_chm_v2.tif and OUTDIR/chips.json (source tile, window, pixel ground size, 5 x 5 window maximum).
"""
import json
import math
import os
import sys

import fsspec
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
BASE = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'


def quadkey(lon, lat, z=10):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
    q = ''
    for i in range(z, 0, -1):
        d = 0
        m = 1 << (i - 1)
        if x & m:
            d += 1
        if y & m:
            d += 2
        q += str(d)
    return q


tr = Transformer.from_crs(4326, 3857, always_xy=True)
FS = fsspec.filesystem('https', client_kwargs={'trust_env': True})
OPEN = []

cases = []
M = pd.read_csv(os.path.join(ROOT, 'photos', 'taxa.csv'), dtype={'image_id': str})
for r in M.itertuples():
    cases.append(('Fig. S10', r.case, r.city, float(r.lon), float(r.lat), float(r.v2_max5)))
for case, tid in (('taipei_shadow', 13), ('dublin_leafoff', 17), ('tokyo_leafoff', 4), ('lacounty_lidar', 1)):
    P = pd.read_csv(os.path.join(ROOT, 'photos', f'{case}.csv'))
    r = P[P.tree == tid].iloc[0]
    cases.append(('Fig. S14', f'{case}_{tid:03d}', case.split('_')[0], float(r.lon), float(r.lat), None))

rec = {}
for fig, case, city, lon, lat, v2_reg in cases:
    X, Y = tr.transform(lon, lat)
    url = f'{BASE}/{quadkey(lon, lat)}.tif'
    src = rasterio.open(url, opener=FS.open)
    OPEN.append(src)                                   # kept open (closing an fsspec-backed dataset raises here)
    k = math.cos(math.radians(lat))
    g = src.res[0] * k
    row, col = src.index(X, Y)
    n = int(math.ceil(30 / g))
    win = Window(col - n, row - n, 2 * n + 1, 2 * n + 1)
    a = src.read(1, window=win, boundless=True, fill_value=255)
    prof = dict(driver='GTiff', width=a.shape[1], height=a.shape[0], count=1, dtype=a.dtype, crs=src.crs,
                transform=src.window_transform(win), compress='deflate')
    fn = f'{case}_chm_v2.tif'
    with rasterio.open(os.path.join(OUT, fn), 'w', **prof) as dst:
        dst.write(a, 1)
        dst.update_tags(source=url, tree_lon=f'{lon:.7f}', tree_lat=f'{lat:.7f}', figure=fig)
    c = a[n - 2:n + 3, n - 2:n + 3].astype(float)
    c[c > 250] = np.nan
    mx = float(np.nanmax(c))
    if v2_reg is not None:
        assert abs(mx - v2_reg) < 0.5, (case, mx, v2_reg)
    rec[fn] = dict(figure=fig, case=case, city=city, tree_lon=lon, tree_lat=lat, source=url,
                   window_col_off=int(col - n), window_row_off=int(row - n), size_px=[int(2 * n + 1)] * 2,
                   pixel_size_epsg3857_m=float(src.res[0]), pixel_ground_m=round(g, 4), window5x5_max_m=mx)
    print(fn, 2 * n + 1, round(g, 3), mx, flush=True)
json.dump(rec, open(os.path.join(OUT, 'chips.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('written', len(rec))
