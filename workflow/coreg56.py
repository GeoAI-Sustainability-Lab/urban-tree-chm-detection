# -*- coding: utf-8 -*-
"""Displacement of CHM v2 in every window of the 56 cities: normalised cross-correlation of the map with the annual NDVI composite and with building footprints for shifts of up to 24 pixels, and of the composite with the ALS canopy (16 cities)."""
import sys, os, pickle, numpy as np, pandas as pd, shapely, cv2; sys.path[:0] = ['workflow', 'workflow']
import fusionlib as F, feat; from coreg_dev import setup, OUT; from newcity2 import acquisition; from rasterio.features import rasterize; from rasterio.transform import from_origin
R0, RES = F.R0, F.RES; M, S, H = 24, 512, 128
def one(c, O, near, folder, i):
    c0, r0 = int(O[i][0]) - H, int(O[i][1]) - H; v, nd = feat.chm(c0 - M, r0 - M, S + 2 * M, S + 2 * M); v = np.minimum(v, 25).astype(np.float32); t = from_origin(c0 * RES - R0, R0 - r0 * RES, RES, RES); lat = float(F.lonlat(0, R0 - (r0 + S / 2) * RES)[1]); r = dict(g=RES * np.cos(np.radians(lat)), cover=float((v >= 2).mean()))
    B = near(shapely.box(t.c, t.f - S * RES, t.c + S * RES, t.f)); b = rasterize([(z, 1) for z in B], out_shape=(S, S), transform=t, fill=0, dtype='uint8').astype(np.float32) if len(B) else np.zeros((S, S), np.float32); r['bshare'] = float(b.mean())
    n = lambda A, T: cv2.matchTemplate(A, T.astype(np.float32), cv2.TM_CCOEFF_NORMED).astype(np.float32) if T.std() > 1e-6 and A.std() > 1e-6 else None
    x = (np.arange(0, S + 2 * M, 4) + 2 + c0 - M) * RES - R0; y = R0 - (np.arange(0, S + 2 * M, 4) + 2 + r0 - M) * RES; X, Y = np.meshgrid(x, y); lo, la = F.lonlat(X.ravel(), Y.ravel()); q = F.composites(lo, la, years=(2021,)); P = {k: cv2.resize(np.nan_to_num(q[f'{k}_21'].values.reshape(X.shape)).astype(np.float32), (S + 2 * M, S + 2 * M), interpolation=cv2.INTER_CUBIC) for k in ('p50', 'p90')}; bl = cv2.blur(v, (13, 13))
    r['ndvi'] = n(bl, P['p50'][M:-M, M:-M]); r['ndvi90'] = n(bl, P['p90'][M:-M, M:-M]); r['bld'] = n(v, -b) if .02 < b.mean() < .9 else None
    p = f'{folder}/{c}_{i:02d}.npy'
    if os.path.exists(p):
        A = np.load(p).astype(np.float32); A = np.clip(np.nan_to_num(np.where((A > -5) & (A < 80), A, 0)), 0, 25); cs = np.cos(np.radians(lat)); t2 = from_origin(O[i][0] * RES - R0, R0 - O[i][1] * RES, RES / 2, RES / 2); m = rasterize([(z, 1) for z in shapely.buffer(B, 1 / cs)], out_shape=(512, 512), transform=t2, fill=0, dtype='uint8') if len(B) else np.zeros((512, 512), 'uint8'); A = np.where(m == 1, 0, A).reshape(256, 2, 256, 2).mean((1, 3)); a = H + M; w = slice(a - M, a + 256 + M); r['als'] = n(v[w, w], A); r['als_ndvi'] = n(P['p50'][w, w], cv2.blur(A, (13, 13))); r['als_ndvi90'] = n(P['p90'][w, w], cv2.blur(A, (13, 13)))
    return i, r
if __name__ == '__main__':
    c = sys.argv[1]; O, near, folder = setup(c); L = [one(c, O, near, folder, i) for i in range(len(O))]; x = (O[:, 0] + 128) * RES - R0; y = R0 - (O[:, 1] + 128) * RES; lo, la = F.lonlat(x, y); d = acquisition(lo, la).dt.strftime('%Y-%m-%d').fillna('NaT').values; pickle.dump(dict(L=L, date=d, lon=lo, lat=la), open(f'{OUT}/coreg56_{c}.pkl', 'wb')); print(c, len(L), 'windows, dates', pd.Series(d).value_counts().head(5).to_dict(), 'mean building share', np.mean([r['bshare'] for _, r in L]).round(2), flush=True); sys.stdout.flush(); os._exit(0)
