# -*- coding: utf-8 -*-
"""Displacement of the map per image date from the surfaces of coreg56.py: offset of the NDVI composite against ALS, error of the estimates without ALS, best combination."""
import sys, os, glob, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
OUT = 'work/fusion'; M = 24
def peak(S):
    """position of the maximum with a parabola through its neighbours (pixels; x to the right, y downwards)"""
    k = np.unravel_index(np.nanargmax(S), S.shape); y, x = k; q = lambda a, b, c: 0.0 if a - 2 * b + c >= 0 else float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -.5, .5)); fx = q(S[y, x - 1], S[y, x], S[y, x + 1]) if 0 < x < S.shape[1] - 1 else 0.; fy = q(S[y - 1, x], S[y, x], S[y + 1, x]) if 0 < y < S.shape[0] - 1 else 0.; return x + fx - M, y + fy - M, float(S[k])
def mean(L, ix, k): S = [L[i][1][k] for i in ix if L[i][1].get(k) is not None and np.isfinite(L[i][1][k]).all()]; return (np.mean(S, 0), len(S)) if S else (None, 0)
def groups(P, mn=6):
    d = pd.Series(P['date']); return [('all', np.arange(len(d)))] + [(b, np.where(d == b)[0]) for b in d.value_counts().index if (d == b).sum() >= mn and b != 'NaT']
def shift(S, a, b):
    """surface moved so that value at (x, y) comes from (x + a, y + b); a, b in pixels"""
    from scipy.ndimage import shift as sh; return sh(S, (-b, -a), order=1, mode='nearest')
if __name__ == '__main__':
    f = open(f'{OUT}/coreg_fit.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); R, A = [], []; P = {os.path.basename(x)[8:-4]: pickle.load(open(x, 'rb')) for x in sorted(glob.glob(f'{OUT}/coreg56_*.pkl'))}
    for c, q in P.items():
        L = q['L']; g = np.median([r['g'] for _, r in L]); S, n = mean(L, range(len(L)), 'als_ndvi'); S9, _ = mean(L, range(len(L)), 'als_ndvi90')
        if n >= 20: x, y, v = peak(S); x9, y9, v9 = peak(S9); A.append(dict(city=c, lat=np.median(q['lat']), dx=x * g, dy=-y * g, ncc=v, dx90=x9 * g, dy90=-y9 * g, ncc90=v9))
    A = pd.DataFrame(A).set_index('city'); p('offset of the NDVI composite against the ALS canopy (m)'); p(A.round(2).to_string()); p(A.median().round(2).to_dict(), A.std().round(2).to_dict())
    for c, q in P.items():
        L = q['L']; g = np.median([r['g'] for _, r in L])
        for b, ix in groups(q):
            e = dict(city=c, date=b, n=len(ix), g=g, lat=float(np.median(q['lat'])))
            for k in ('als', 'ndvi', 'ndvi90', 'bld'):
                S, n = mean(L, ix, k)
                if n >= 4: x, y, v = peak(S); e.update({k + '_x': x * g, k + '_y': -y * g, k + '_v': v, k + '_n': n})
            R.append(e)
    R = pd.DataFrame(R); R.to_pickle(f'{OUT}/coreg_groups.pkl'); K = R[R.als_x.notna() & (R.date != 'all') & (R.als_v > .45)].copy() if 'als_x' in R else R.iloc[:0]; p('groups with ALS', len(K))
    for k in ('ndvi', 'ndvi90', 'bld'): dx, dy = K[k + '_x'] - K.als_x, K[k + '_y'] - K.als_y; p(k, 'minus ALS: median', dx.median().round(2), dy.median().round(2), 'SD', dx.std().round(2), dy.std().round(2), '| length of the error', np.hypot(dx, dy).median().round(2), 'after removing the median', np.hypot(dx - dx.median(), dy - dy.median()).median().round(2), np.hypot(dx - dx.median(), dy - dy.median()).quantile(.9).round(2))
    p(K[['city', 'date', 'n', 'als_x', 'als_y', 'als_v', 'ndvi_x', 'ndvi_y', 'ndvi90_x', 'ndvi90_y', 'bld_x', 'bld_y']].round(1).to_string()); print('done')
