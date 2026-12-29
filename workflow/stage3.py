# -*- coding: utf-8 -*-
"""Final stage (co-registered inputs, ten terms): additive fusion and height regression (height56c.py), every one of 56 cities predicted by models fitted without it; one threshold from the ALS-checked labels of 16 cities.
Writes table56c.pkl (positions), fusion56c.pkl (models), threshold56c.json, stage3.log."""
import sys, os, json, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from design56c import *; from height56c import heights, HeightV
if __name__ == '__main__':
    T = regtable(); f = open(f'{OUT}/stage3.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); cc, y = T.city.values, T.tree.values.astype(int); use = ((T.tree == 0) | (T.h >= 8)).values; big = ((T.tree == 1) & (T.h >= 8)).values; C = alscities(T); cities = np.unique(cc)
    def one(c):
        a, q = use & (cc != c), cc == c; m = Fusion(False, T10).fit(T[a], y[a], weights(cc[a], y[a])); return c, m, m.score(T[q])
    M = {}; s = np.full(len(T), np.nan)
    for c, m, v in Parallel(2)(delayed(one)(c) for c in cities): M[c] = m; s[cc == c] = v
    T['hf'], T['hmean'], FH, H = heights(T, T10); T['score'] = s; g = np.linspace(.05, .97, 185); d, e = curve(T, s, g, C); J = (d - e).mean(0); k = int(np.argmax(J)); t = float(g[k]); v = np.array([.5, 1.5, 2.5, 3.5, 4.5]); p('ALS cities', len(C), C)
    for nm, m in (('CHM v2 as released', T.m5raw), ('CHM v2 co-registered', T.m5)): dv, ev = curve(T, m.values.astype(float), v, C); p(nm, '>= 1 to 5 m: found', (100 * dv.mean(0)).round(2), 'false', (100 * ev.mean(0)).round(2), 'J', (100 * (dv - ev).mean(0)).round(2))
    p('fusion: t*', round(t, 3), 'found', (100 * d.mean(0)[k]).round(2), 'false', (100 * e.mean(0)[k]).round(2), 'J', (100 * J[k]).round(2), '| J within 0.2 points for t', g[J > J[k] - .002][[0, -1]].round(3))
    d0, e0 = curve(T, T.oldscore.values.astype(float), g, C); J0 = (d0 - e0).mean(0); k0 = int(np.argmax(J0)); p('fusion without co-registration (eleven terms): t', g[k0].round(3), 'found', (100 * d0.mean(0)[k0]).round(2), 'false', (100 * e0.mean(0)[k0]).round(2), 'J', (100 * J0[k0]).round(2))
    for q in (ev.mean(0)[1], ev.mean(0)[0], .03, .05, .06, .08, .10): j = int(np.argmin(np.abs(e.mean(0) - q))); p(f'   false {100 * e.mean(0)[j]:.2f}: t {g[j]:.3f} found {100 * d.mean(0)[j]:.2f}')
    kn = [int(np.argmax((d - e)[np.arange(len(C)) != i].mean(0))) for i in range(len(C))]; p('threshold chosen on the other 15 ALS cities: t', g[kn].round(3), 'found', round(100 * np.mean([d[i, j] for i, j in enumerate(kn)]), 2), 'false', round(100 * np.mean([e[i, j] for i, j in enumerate(kn)]), 2))
    F = Fusion(False, T10).fit(T[use], y[use], weights(cc[use], y[use])); pickle.dump(dict(model=F, loco=M, t=t, height=FH, height_loco=H), open(f'{OUT}/fusion56c.pkl', 'wb')); json.dump(dict(t=t, als_cities=C), open(f'{OUT}/threshold56c.json', 'w')); T['score_all'] = F.score(T); p('model of all 56 cities against left-out scores r', np.corrcoef(T.score_all, s)[0, 1].round(4)); T.to_pickle(f'{OUT}/table56c.pkl'); print('done')
