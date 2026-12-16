# -*- coding: utf-8 -*-
"""Re-sample CHM v1 and CHM v2 at the Taipei inventory trees from the public tiles (5 x 5 pixel window maximum and point value),
the definition used for every city (2.2): tiles in EPSG:3857, window centred on the pixel that contains the tree, values above 250
are no-data. Output: data_root/cities/taipei_trees_chm_v25.csv.gz (src_id, v1_max5, v2_max5, v1_pt, v2_pt).
usage: python3 code/taipei_chm_resample.py [--extent X0 X1 Y0 Y1] [--products v1 v2]   (extent in EPSG:3826 metres)"""
import argparse, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import rasterio, fsspec
from rasterio.windows import Window
from pyproj import Transformer

os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
R0 = 20037508.342789244
PROD = {'v1': dict(base='https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm', z=9, n=65536),
        'v2': dict(base='https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm', z=10, n=32768)}
OUT = 'data_root/cities'


def quadkey(tx, ty, z):
    q = ''
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if tx & m: d += 1
        if ty & m: d += 2
        q += str(d)
    return q


def sample(X, Y, prod, threads=12):
    P = PROD[prod]; z, N = P['z'], P['n']
    res = 2 * R0 / (2 ** z * N)
    col = np.floor((X + R0) / res).astype(np.int64); row = np.floor((R0 - Y) / res).astype(np.int64)
    # every pixel of every 5 x 5 window
    dr, dc = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing='ij'); dr = dr.ravel(); dc = dc.ravel()
    R = row[:, None] + dr[None, :]; Cc = col[:, None] + dc[None, :]
    tx, ty = Cc // N, R // N
    fs = fsspec.filesystem('https', client_kwargs={'trust_env': True})
    vals = np.full(R.shape, np.nan, np.float32)
    for (a, b) in sorted(set(zip(tx.ravel().tolist(), ty.ravel().tolist()))):
        m = (tx == a) & (ty == b)
        lr, lc = R[m] - b * N, Cc[m] - a * N
        url = f"{P['base']}/{quadkey(a, b, z)}.tif"
        with rasterio.open(url, opener=fs.open) as src:
            bh, bw = src.block_shapes[0]
        if bw == N:     # strip layout (CHM v1): read the needed rows in runs
            rows = np.unique(lr)
            runs, s0 = [], rows[0]
            for p_, q_ in zip(rows[:-1], rows[1:]):
                if q_ != p_ + 1: runs.append((s0, p_)); s0 = q_
            runs.append((s0, rows[-1]))
            c0, c1 = int(lc.min()), int(lc.max())
            chunks = []
            for r0, r1 in runs:
                for k in range(r0, r1 + 1, 2000): chunks.append((k, min(r1, k + 1999)))
            def rd(ch, url=url, c0=c0, c1=c1):
                with rasterio.open(url, opener=fs.open) as s:
                    return ch, s.read(1, window=Window(c0, ch[0], c1 - c0 + 1, ch[1] - ch[0] + 1))
            got = {}
            with ThreadPoolExecutor(threads) as ex:
                for ch, arr in ex.map(rd, chunks): got[ch] = arr
            out = np.empty(lr.shape, np.float32)
            for ch, arr in got.items():
                k = (lr >= ch[0]) & (lr <= ch[1])
                out[k] = arr[lr[k] - ch[0], lc[k] - c0]
        else:           # tiled layout (CHM v2): read every needed block once
            br, bc = lr // bh, lc // bw
            blocks = sorted(set(zip(br.tolist(), bc.tolist())))
            def rd(bk, url=url, bh=bh, bw=bw):
                with rasterio.open(url, opener=fs.open) as s:
                    return bk, s.read(1, window=Window(bk[1] * bw, bk[0] * bh, bw, bh))
            got = {}
            with ThreadPoolExecutor(threads) as ex:
                for bk, arr in ex.map(rd, blocks): got[bk] = arr
            out = np.empty(lr.shape, np.float32)
            key = br * 100000 + bc
            for bk, arr in got.items():
                k = key == bk[0] * 100000 + bk[1]
                out[k] = arr[lr[k] - bk[0] * bh, lc[k] - bk[1] * bw]
        vals[m] = out
        print(f'  {prod} tile {quadkey(a, b, z)}: {int(m.sum())} window pixels', flush=True)
    raw_max = np.nanmax(vals, axis=1)
    v = np.where(vals > 250, np.nan, vals)
    with np.errstate(all='ignore'):
        mx = np.nanmax(v, axis=1)
    pt = v[:, 12]
    return mx, pt, raw_max


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--extent', nargs=4, type=float); ap.add_argument('--products', nargs='*', default=['v1', 'v2'])
    ap.add_argument('--out', default=os.path.join(OUT, 'taipei_trees_chm_v25.csv.gz'))
    a = ap.parse_args()
    T = pd.read_csv('data_root/trees_canyon.csv.gz', usecols=['TreeID', 'TWD97X', 'TWD97Y'])
    if a.extent:
        x0, x1, y0, y1 = a.extent; T = T[T.TWD97X.between(x0, x1) & T.TWD97Y.between(y0, y1)]
    tr = Transformer.from_crs(3826, 3857, always_xy=True); X, Y = tr.transform(T.TWD97X.values, T.TWD97Y.values)
    out = pd.DataFrame({'src_id': T.TreeID.values})
    for p in a.products:
        t0 = time.time(); mx, pt, raw = sample(np.asarray(X), np.asarray(Y), p)
        out[f'{p}_max5'] = mx; out[f'{p}_pt'] = pt
        print(f'{p}: {len(out)} trees, {np.isnan(mx).sum()} without value, {(raw > 250).sum()} windows touching no-data, {time.time() - t0:.0f} s', flush=True)
    out.to_csv(a.out, index=False)
    print('written', a.out)


if __name__ == '__main__':
    main()
