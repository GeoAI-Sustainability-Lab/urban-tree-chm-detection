# -*- coding: utf-8 -*-
"""Third development stage: co-registered inputs (feats56.py), every one of 56 cities left out."""
import sys, os, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from design56 import *
T10 = ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m', 'b10', 'b30']
def unique_pixels(T):
    """One empty position per pixel of the map. The empty positions were drawn by moving a tree along its street by up to 150 m; moves beyond the end of the street segment were set to the end,
    so that many records shared one place. The inputs are read by pixel, so records of the same pixel are the same position; the first one is kept. Trees are records of the inventories and stay.
    Column i0: row of the position in table56.pkl."""
    import feat; x, y = feat.pix(T.lon.values, T.lat.values); T = T.assign(i0=np.arange(len(T)), gx=np.floor(x).astype(np.int64), gy=np.floor(y).astype(np.int64)); d = T.duplicated(['city', 'gx', 'gy', 'tree']) & (T.tree == 0); return T[~d].drop(columns=['gx', 'gy']).reset_index(drop=True)
def rows(c, T):
    """rows of the city c in a file that holds all sampled positions of the city, for the positions that T keeps"""
    global _FULL
    try: F0 = _FULL
    except NameError: F0 = _FULL = pd.read_pickle(f'{OUT}/table56.pkl').city.values
    i = np.where(F0 == c)[0]; k = T.i0.values[(T.city == c).values]; j = np.searchsorted(i, k); assert (i[j] == k).all(); return j
def regtable(ndvi=True, chm=True):
    T = pd.read_pickle(f'{OUT}/table56.pkl'); T['m5raw'] = T.m5; T['oldscore'] = T.score; T['date'] = ''; T['dx'] = T['dy'] = np.nan
    for c, i in T.groupby('city').groups.items():
        R = pd.read_pickle(f'{OUT}/reg/{c}_pos.pkl'); assert len(R) == len(i)
        for k in (['m5', 'm9', 'c10', 'c30'] if chm else []) + (['p90', 'p50', 'p10', 'p50m'] if ndvi else []) + ['date', 'dx', 'dy']: T.loc[i, k] = R[k].values
    return unique_pixels(T)
def rule(T, m, C, nm, p): d, e = curve(T, m.astype(float), np.array([.5, 1.5, 2.5]), C); p(f"{nm}: >= 1, 2, 3 m found {(100 * d.mean(0)).round(1)} false {(100 * e.mean(0)).round(1)} J {(100 * (d - e).mean(0)).round(1)}")
if __name__ == '__main__':
    f = open(f'{OUT}/design56c.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); T = regtable(); C = alscities(T); allp = np.ones(len(T), bool); tr, em = ((T.tree == 1) & (T.h >= 8)).values, (T.tree == 0).values; rule(T, T.m5raw.values, C, 'CHM v2 as released', p); rule(T, T.m5.values, C, 'CHM v2 co-registered', p)
    G = T.groupby('city'); a = pd.DataFrame({'set': G.set.first(), 'raw': G.apply(lambda d: (d.m5raw[(d.tree == 1) & (d.h >= 8)] >= 2).mean()), 'reg': G.apply(lambda d: (d.m5[(d.tree == 1) & (d.h >= 8)] >= 2).mean()), 'eraw': G.apply(lambda d: (d.m5raw[d.tree == 0] >= 2).mean()), 'ereg': G.apply(lambda d: (d.m5[d.tree == 0] >= 2).mean())}); p('inventory labels, 56 cities: detection mean', (100 * a[['raw', 'reg', 'eraw', 'ereg']].mean()).round(1).to_dict(), 'median', (100 * a[['raw', 'reg']].median()).round(1).to_dict(), 'better in', int((a.reg > a.raw).sum()), 'empty lower in', int((a.ereg < a.eraw).sum()))
    s = fitloco(T, allp, terms=T10); T['score'] = s; R, t = report(T, s, 'co-registered, ten inputs', p, C); p((100 * R[['d2', 'df', 'e2', 'ef', 'auc2', 'auc']]).round(0).astype(int).T.to_string()); T.to_pickle(f'{OUT}/table56c.pkl')
    s2 = fitloco(T, allp, terms=['m5', 'm9', 'c10', 'c30']); report(T, s2, 'co-registered, CHM v2 terms only', p, C); X = regtable(ndvi=False); s3 = fitloco(X, allp, terms=T10); report(X, s3, 'co-registered CHM v2, composite at the original position', p, C); print('done')
