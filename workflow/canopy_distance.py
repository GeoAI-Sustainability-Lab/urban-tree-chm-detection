# -*- coding: utf-8 -*-
"""Distance (m) from every sampled position of a city to the nearest canopy, by the rule of the label check: laser scanning height of at least 2 m outside the building footprints with a margin of 1 m. Windows without canopy get 200 m.
Writes work/canopy/distance_<city>.pkl (city, i0, distance). usage: canopy_distance.py <city> ..."""
import sys, os, numpy as np, pandas as pd, shapely
import fusionlib as F, feat; from coreg_dev import setup, OUT; from rasterio.features import rasterize; from rasterio.transform import from_origin; from scipy import ndimage as ndi
R0, RES = F.R0, F.RES; DST = 'work/canopy'; os.makedirs(DST, exist_ok=True)
if __name__ == '__main__':
    A = pd.read_pickle(f'{OUT}/table56c.pkl')
    for c in sys.argv[1:]:
        T = A[A.city == c]; O, near, folder = setup(c); x, y = feat.pix(T.lon.values, T.lat.values); cs = np.cos(np.radians(T.lat.median())); d = np.full(len(T), np.nan)
        for i in np.unique(T.w):
            p = f'{folder}/{c}_{i:02d}.npy'
            if not os.path.exists(p): continue
            H = np.load(p).astype(np.float32); t = from_origin(O[i, 0] * RES - R0, R0 - O[i, 1] * RES, RES / 2, RES / 2); B = near(shapely.box(t.c, t.f - 256 * RES, t.c + 256 * RES, t.f))
            m = rasterize([(z, 1) for z in shapely.buffer(B, 1 / cs)], out_shape=H.shape, transform=t, fill=0, dtype='uint8').astype(bool) if len(B) else np.zeros(H.shape, bool)
            V = (np.nan_to_num(np.where((H > -5) & (H < 80), H, np.nan)) >= 2) & ~m; D = ndi.distance_transform_edt(~V) * RES / 2 * cs if V.any() else np.full(H.shape, 200.)
            e = np.flatnonzero(T.w.values == i); u, v = ((x[e] - O[i, 0]) * 2).astype(int).clip(0, 511), ((y[e] - O[i, 1]) * 2).astype(int).clip(0, 511); d[e] = np.where(np.isfinite(H[v, u]), D[v, u], np.nan)
        pd.DataFrame(dict(city=c, i0=T.i0.values, distance=d)).to_pickle(f'{DST}/distance_{c}.pkl'); e = ((T.tree == 0) & (T.als4 < 2)).values; print(c, 'checked empty positions', int(e.sum()), 'within 10 m of canopy', round(float((d[e] <= 10).mean()), 3), 'least distance', round(float(np.nanmin(d[e])), 2), flush=True)
    sys.stdout.flush(); os._exit(0)
