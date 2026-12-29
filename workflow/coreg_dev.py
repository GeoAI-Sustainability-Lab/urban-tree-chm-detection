# -*- coding: utf-8 -*-
"""Position of CHM v2 against ALS: shift of the map that gives the best match with the ALS canopy in every window of the 16 ALS cities; the same shift estimated without ALS from building footprints and from the annual NDVI composite."""
import sys, os, pickle, numpy as np, pandas as pd, shapely, cv2; sys.path[:0] = ['workflow', 'workflow']
import fusionlib as F, feat; from design56 import OUT, CS; from dev_final import local_buildings; from rasterio.features import rasterize; from rasterio.transform import from_origin; from scipy import ndimage as ndi
R0, RES = F.R0, F.RES; M = 40; N = f'{OUT}/new'
def setup(c):
    if os.path.exists(f'{N}/s1_{c}.pkl'): Z = pickle.load(open(f'{N}/s1_{c}.pkl', 'rb')); O = Z['origin'][:, :2].astype(int); G = shapely.transform(shapely.from_wkb(Z['bld']), lambda x: F.merc(x[:, 0], x[:, 1])); tr = shapely.STRtree(G); return O, (lambda bx: G[tr.query(bx)]), N
    O = np.load(f'data_root/windows/{c}.npz')['origin'][:, :2].astype(int); X = pd.read_pickle(f'{OUT}/final_table.pkl'); X = X[X.city == c]; return O, local_buildings(c, X.lon.values, X.lat.values), f'{CS}/als_mnh'
def surfaces(c, O, near, folder, i):
    c0, r0 = O[i]; v, nd = feat.chm(int(c0) - M, int(r0) - M, 256 + 2 * M, 256 + 2 * M); v = np.minimum(v, 25).astype(np.float32); t = from_origin(c0 * RES - R0, R0 - r0 * RES, RES, RES); lat = np.degrees(np.arctan(np.sinh((R0 - (r0 + 128) * RES) / 6378137.0))); cs = np.cos(np.radians(lat)); bx = shapely.box(t.c, t.f - 256 * RES, t.c + 256 * RES, t.f); B = near(bx); b = rasterize([(z, 1) for z in B], out_shape=(256, 256), transform=t, fill=0, dtype='uint8').astype(np.float32) if len(B) else np.zeros((256, 256), np.float32); r = dict(g=RES * cs, lat=lat)
    ncc = lambda T: cv2.matchTemplate(v, T.astype(np.float32), cv2.TM_CCOEFF_NORMED) if T.std() > 1e-6 and v.std() > 1e-6 else None
    p = f'{folder}/{c}_{i:02d}.npy'
    if os.path.exists(p):
        A = np.load(p).astype(np.float32); A = np.clip(np.nan_to_num(np.where((A > -5) & (A < 80), A, 0)), 0, 25); t2 = from_origin(t.c, t.f, RES / 2, RES / 2); m = rasterize([(z, 1) for z in shapely.buffer(B, 1 / cs)], out_shape=(512, 512), transform=t2, fill=0, dtype='uint8') if len(B) else np.zeros((512, 512), 'uint8'); A = np.where(m == 1, 0, A).reshape(256, 2, 256, 2).mean((1, 3)); r['als'] = ncc(A); r['alscover'] = float((A >= 2).mean())
    r['bld'] = ncc(-b) if b.mean() > .02 else None; r['cover'] = float((v >= 2).mean()); x = (np.arange(256) + .5 + c0) * RES - R0; y = R0 - (np.arange(256) + .5 + r0) * RES; X, Y = np.meshgrid(x[::4], y[::4]); lo, la = F.lonlat(X.ravel(), Y.ravel()); q = F.composites(lo, la, years=(2021,))
    P = cv2.resize(np.nan_to_num(q.p50_21.values.reshape(64, 64)).astype(np.float32), (256, 256), interpolation=cv2.INTER_CUBIC); bl = cv2.blur(v, (13, 13)); r['ndvi'] = cv2.matchTemplate(bl, P, cv2.TM_CCOEFF_NORMED) if P.std() > 1e-6 and bl.std() > 1e-6 else None; return i, r
def peak(S): k = np.unravel_index(np.argmax(S), S.shape); return k[1] - M, k[0] - M, float(S[k]), float(S[M, M])
if __name__ == '__main__':
    c = sys.argv[1]; O, near, folder = setup(c); L = [surfaces(c, O, near, folder, i) for i in range(len(O))]; pickle.dump(L, open(f'{OUT}/coreg_{c}.pkl', 'wb')); R = []
    for i, r in L:
        e = dict(w=i, g=r['g'], cover=r['cover'], alscover=r.get('alscover'))
        for k in ('als', 'bld', 'ndvi'):
            if r.get(k) is not None: dx, dy, a, z = peak(r[k]); e.update({f'{k}_dx': dx * r['g'], f'{k}_dy': -dy * r['g'], f'{k}_ncc': a, f'{k}_ncc0': z})
        R.append(e)
    R = pd.DataFrame(R).assign(city=c); R.to_pickle(f'{OUT}/coregw_{c}.pkl'); q = R[(R.als_ncc > .4)]; print(c, 'windows', len(R), 'ALS peak > 0.4:', len(q), 'shift (m) median dx, dy', q[['als_dx', 'als_dy']].median().round(1).tolist(), 'length median', np.hypot(q.als_dx, q.als_dy).median().round(1), 'p90', np.hypot(q.als_dx, q.als_dy).quantile(.9).round(1) if len(q) else None, 'NCC 0 -> best', q.als_ncc0.mean().round(2), q.als_ncc.mean().round(2), flush=True); sys.stdout.flush(); os._exit(0)
