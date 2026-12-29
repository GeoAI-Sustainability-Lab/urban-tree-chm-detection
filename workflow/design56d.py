# -*- coding: utf-8 -*-
"""Inputs of the co-registered fusion left out singly or by group, and compact sets; every one of 56 cities left out."""
import sys; sys.path[:0] = ['workflow', 'workflow']
from design56c import *
CH, ND, BU = ['m5', 'm9', 'c10', 'c30'], ['p90', 'p50', 'p10', 'p50m'], ['b10', 'b30']
SETS = {'NDVI only': ND, 'NDVI and buildings': ND + BU, 'CHM v2 only': CH, 'CHM v2 and NDVI': CH + ND, 'CHM v2 and buildings': CH + BU, **{f'without {k}': [t for t in T10 if t != k] for k in T10}}
if __name__ == '__main__':
    T = pd.read_pickle(f'{OUT}/table56c.pkl'); C = alscities(T); f = open(f'{OUT}/design56d.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); allp = np.ones(len(T), bool); res = pd.read_pickle(f'{OUT}/design56d.pkl') if os.path.exists(f'{OUT}/design56d.pkl') else {}
    for n, L in SETS.items():
        s = res[n].astype(float) if n in res else fitloco(T, allp, terms=L); R, t = report(T, s, n, p, C); res[n] = s.astype(np.float32); pd.to_pickle(res, f'{OUT}/design56d.pkl')
    print('done')
