# -*- coding: utf-8 -*-
"""T2, inputs: every fourth pixel (both directions) of the ALS windows of 16 cities; map as released and co-registered (displacement estimated without ALS), ten inputs, further context of the 1 m map, ALS label. usage: t2_feats.py <city> ..."""
import sys, os, pickle, time, numpy as np, pandas as pd
sys.path[:0] = ['workflow', 'workflow']
import fusionlib as F, feat; from scipy import ndimage as ndi; from model import Fusion; from height56c import HeightV
R0, RES = F.R0, F.RES; M = 64; OUT = 'work/fusion'; DST = 'work/canopy'
def run(c, Q, D):
    L = pickle.load(open(f'{DST}/win_{c}.pkl', 'rb')); r = D[(D.city == c) & (D.date != 'all') & (D.windows >= 3) & (D.n_est > 0)].set_index('date'); cx, cy = float(D[D.city == c].cx.iloc[0]), float(D[D.city == c].cy.iloc[0]); P = []; gy, gx = np.meshgrid(np.arange(2, 256, 4), np.arange(2, 256, 4), indexing='ij'); gy, gx = gy.ravel(), gx.ravel()
    for w in L:
        g = w['g']; dx, dy = (float(r.dx[w['date']]), float(r.dy[w['date']])) if w['date'] in r.index else (0., 0.); sx, sy = int(round(dx / g)), int(round(-dy / g)); v = w['chm'].astype(np.float32); v[w['nodata']] = 0; K = 40; reg = v[M - K + sy:M + 256 + K + sy, M - K + sx:M + 256 + K + sx]; raw = v[M:M + 256, M:M + 256]; Y, X = gy + K, gx + K; t = (reg >= 2).astype(np.float32); o = lambda m: feat.odd(m, g); b = w['bld'][M - K:M + 256 + K, M - K:M + 256 + K].astype(np.float32)
        q = dict(w=w['i'], y=gy, x=gx, lon=0., lat=0., als=w['als'][gy, gx], valid=w['valid'][gy, gx], onbld=w['bldbuf'][gy, gx], raw0=raw[gy, gx], raw5=ndi.maximum_filter(v, 5)[gy + M, gx + M], v0=reg[Y, X], m5=ndi.maximum_filter(reg, 5)[Y, X], m9=ndi.maximum_filter(reg, 9)[Y, X], c10=ndi.uniform_filter(t, o(10))[Y, X], c30=ndi.uniform_filter(t, o(30))[Y, X], b10=ndi.uniform_filter(b, o(12))[Y, X], b30=ndi.uniform_filter(b, o(30))[Y, X], b0=b[Y, X])
        for k in (3, 7, 15, 31, 61): q[f'mean{k}'] = ndi.uniform_filter(reg, k)[Y, X]
        for k in (15, 31): q[f'max{k}'] = ndi.maximum_filter(reg, k)[Y, X]
        for k in (5, 15): u = ndi.uniform_filter(reg, k); q[f'sd{k}'] = np.sqrt(np.maximum(ndi.uniform_filter(reg * reg, k) - u * u, 0))[Y, X]
        q['dcan'] = np.minimum(ndi.distance_transform_edt(reg < 2), 40)[Y, X] * g; q['dbld'] = np.minimum(ndi.distance_transform_edt(b < .5), 40)[Y, X] * g; q['inside'] = np.minimum(ndi.distance_transform_edt(reg >= 2), 40)[Y, X] * g
        lo, la = F.lonlat((w['c0'] + gx + .5) * RES - R0, R0 - (w['r0'] + gy + .5) * RES); q['lon'], q['lat'] = lo, la; q['cs'] = np.cos(np.radians(la)); P.append(pd.DataFrame(q))
    T = pd.concat(P, ignore_index=True); T.insert(0, 'city', c); A = F.composites(T.lon.values + cx / (111320 * T.cs.values), T.lat.values + cy / 110540, years=(2021,))
    for k in ('p90', 'p50', 'p10', 'p50m', 'p90m', 'p10m', 'vv', 'vh'): T[k] = A[f'{k}_21'].values
    T['p_model'] = Q['loco'][c].score(T).astype(np.float32); f = T.select_dtypes('float64').columns.difference(['lon', 'lat']); T[f] = T[f].astype(np.float32); return T.drop(columns='cs')
if __name__ == '__main__':
    Q = pickle.load(open(f'{OUT}/fusion56c.pkl', 'rb')); D = pd.read_pickle(f'{OUT}/displacement.pkl')
    for c in sys.argv[1:]: t0 = time.time(); T = run(c, Q, D); T.to_pickle(f'{DST}/t2_{c}.pkl'); print(c, len(T), 'canopy share ALS', round(float((T.als[T.valid & ~T.onbld] >= 2).mean()), 3), f'{time.time() - t0:.0f} s', flush=True)
    sys.stdout.flush(); os._exit(0)
