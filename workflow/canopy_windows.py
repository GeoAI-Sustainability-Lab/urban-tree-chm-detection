# -*- coding: utf-8 -*-
"""Windows of the cities with laser scanning for the canopy extent: map with a margin of 64 pixels, laser scanning height without buildings at the map pixel, building mask, image date. usage: canopy_windows.py <city> ..."""
import sys, os, pickle, numpy as np, pandas as pd, shapely, time
import fusionlib as F, feat; from coreg_dev import setup, OUT; from rasterio.features import rasterize; from rasterio.transform import from_origin
R0, RES = F.R0, F.RES; M = 64; DST = 'work/canopy'; os.makedirs(DST, exist_ok=True)
def one(c, O, near, folder, i):
    c0, r0 = int(O[i][0]), int(O[i][1]); p = f'{folder}/{c}_{i:02d}.npy'
    if not os.path.exists(p): return None
    v, nd = feat.chm(c0 - M, r0 - M, 256 + 2 * M, 256 + 2 * M); t = from_origin((c0 - M) * RES - R0, R0 - (r0 - M) * RES, RES, RES); W = 256 + 2 * M; B = near(shapely.box(t.c, t.f - W * RES, t.c + W * RES, t.f)); b = rasterize([(z, 1) for z in B], out_shape=(W, W), transform=t, fill=0, dtype='uint8') if len(B) else np.zeros((W, W), 'uint8')
    A = np.load(p).astype(np.float32); ok = np.isfinite(A) & (A > -5) & (A < 80); H = np.clip(np.where(ok, A, 0), 0, 60); lat = float(F.lonlat(0, R0 - (r0 + 128) * RES)[1]); cs = np.cos(np.radians(lat)); t2 = from_origin(c0 * RES - R0, R0 - r0 * RES, RES / 2, RES / 2); m = rasterize([(z, 1) for z in shapely.buffer(B, 1 / cs)], out_shape=(512, 512), transform=t2, fill=0, dtype='uint8') if len(B) else np.zeros((512, 512), 'uint8')
    q = lambda a, f: f(a.reshape(256, 2, 256, 2), axis=(1, 3)); V = np.where(m == 1, 0, H)
    return dict(i=i, c0=c0, r0=r0, chm=v, nodata=nd, bld=b, als=q(V, np.mean).astype(np.float32), alsmax=q(V, np.max).astype(np.float32), bldbuf=q(m.astype(np.float32), np.mean) >= .5, valid=q(ok.astype(np.float32), np.mean) >= .75, lat=lat, g=RES * cs)
if __name__ == '__main__':
    for c in sys.argv[1:]:
        t0 = time.time(); O, near, folder = setup(c); d = pickle.load(open(f'{OUT}/coreg56_{c}.pkl', 'rb'))['date']; O = np.asarray(O)[:, :2]; L = [x for x in F.POOL.map(lambda i: one(c, O, near, folder, i), range(len(O))) if x is not None]
        for x in L: x['date'] = str(d[x['i']])
        pickle.dump(L, open(f'{DST}/win_{c}.pkl', 'wb'), protocol=4); print(c, len(L), 'windows', pd.Series([x['date'] for x in L]).value_counts().to_dict(), f'{time.time() - t0:.0f} s', flush=True)
    sys.stdout.flush(); os._exit(0)
