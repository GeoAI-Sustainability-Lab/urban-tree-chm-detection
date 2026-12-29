# -*- coding: utf-8 -*-
"""Table of the positions that all later steps use: one empty position per map pixel, inputs of the map and of the composite at the co-registered or at the released position. Column i0: row of the position in table56.pkl.
As a script: leave-one-city-out prediction of a model with the map terms only and of a model with the composite at its original position."""
import sys, os, numpy as np, pandas as pd
import feat; from design56 import *; from positions import unique_pixels, take
T10 = ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m', 'b10', 'b30']
def regtable(ndvi=True, chm=True):
    T = pd.read_pickle(f'{OUT}/table56.pkl'); x, y = feat.pix(T.lon.values, T.lat.values); T = unique_pixels(T, np.floor(x), np.floor(y)); T['m5raw'] = T.m5; T['date'] = ''; T['dx'] = T['dy'] = np.nan
    for c, i in T.groupby('city').groups.items():
        R = take(pd.read_pickle(f'{OUT}/reg/{c}_pos.pkl'), T, c)
        for k in (['m5', 'm9', 'c10', 'c30'] if chm else []) + (['p90', 'p50', 'p10', 'p50m'] if ndvi else []) + ['date', 'dx', 'dy']: T.loc[i, k] = R[k].values
    return T
def rule(T, m, C, nm, p): d, e = curve(T, m.astype(float), np.array([.5, 1.5, 2.5]), C); p(f"{nm}: >= 1, 2, 3 m found {(100 * d.mean(0)).round(1)} false {(100 * e.mean(0)).round(1)} J {(100 * (d - e).mean(0)).round(1)}")
if __name__ == '__main__':
    f = open(f'{OUT}/design56c.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); T = regtable(); C = alscities(T); allp = np.ones(len(T), bool); tr, em = ((T.tree == 1) & (T.h >= 8)).values, (T.tree == 0).values; rule(T, T.m5raw.values, C, 'CHM v2 as released', p); rule(T, T.m5.values, C, 'CHM v2 co-registered', p)
    G = T.groupby('city'); a = pd.DataFrame({'set': G.set.first(), 'raw': G.apply(lambda d: (d.m5raw[(d.tree == 1) & (d.h >= 8)] >= 2).mean()), 'reg': G.apply(lambda d: (d.m5[(d.tree == 1) & (d.h >= 8)] >= 2).mean()), 'eraw': G.apply(lambda d: (d.m5raw[d.tree == 0] >= 2).mean()), 'ereg': G.apply(lambda d: (d.m5[d.tree == 0] >= 2).mean())}); p('inventory labels, 56 cities: detection mean', (100 * a[['raw', 'reg', 'eraw', 'ereg']].mean()).round(1).to_dict(), 'median', (100 * a[['raw', 'reg']].median()).round(1).to_dict(), 'better in', int((a.reg > a.raw).sum()), 'empty lower in', int((a.ereg < a.eraw).sum()))
    s2 = fitloco(T, allp, terms=['m5', 'm9', 'c10', 'c30']); report(T, s2, 'co-registered, CHM v2 terms only', p, C); X = regtable(ndvi=False); s3 = fitloco(X, allp, terms=T10); report(X, s3, 'co-registered CHM v2, composite at the original position', p, C); print('done')
