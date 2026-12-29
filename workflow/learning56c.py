# -*- coding: utf-8 -*-
"""How many training cities the fusion needs: random sets of n cities (at least one with ALS), threshold from the ALS cities of the set, applied to all other cities."""
import sys, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from design56c import *
T = pd.read_pickle(f'{OUT}/table56c.pkl'); cc, y = T.city.values, T.tree.values.astype(int); use = ((T.tree == 0) | (T.h >= 8)).values; big = ((T.tree == 1) & (T.h >= 8)).values; P, E = labels(T); C = alscities(T); cities = np.unique(cc); m, m0 = T.m5.values, T.m5raw.values; g = np.linspace(.05, .97, 185); idx = {c: np.where(cc == c)[0] for c in cities}
base = {c: ((m0[idx[c]][big[idx[c]]] >= 2).mean(), roc_auc_score(np.r_[np.ones(big[idx[c]].sum()), np.zeros((y[idx[c]] == 0).sum())], np.r_[m0[idx[c]][big[idx[c]]], m0[idx[c]][y[idx[c]] == 0]]), (m[idx[c]][big[idx[c]]] >= 2).mean()) for c in cities}
def draw(n, k):
    r = np.random.default_rng(1000 * n + k)
    while True:
        S = r.choice(cities, n, replace=False)
        if np.isin(S, C).any(): break
    a = use & np.isin(cc, S); M = Fusion(False, T10).fit(T[a], y[a], weights(cc[a], y[a])); J = []
    for c in [c for c in S if c in C]: i = idx[c]; s = M.score(T.iloc[i]); J.append([(s[P[i]] > t).mean() - (s[E[i]] > t).mean() for t in g])
    t = g[int(np.argmax(np.mean(J, 0)))]; out = []
    for c in cities:
        if c in S: continue
        i = idx[c]; s = M.score(T.iloc[i]); b, e = big[i], y[i] == 0; out.append(dict(n=n, k=k, city=c, t=t, d2=base[c][0], dr=base[c][2], df=(s[b] > t).mean(), auc2=base[c][1], auc=roc_auc_score(np.r_[np.ones(b.sum()), np.zeros(e.sum())], np.r_[s[b], s[e]]), cd=(s[P[i]] > t).mean() if c in C else np.nan, cf=(s[E[i]] > t).mean() if c in C else np.nan))
    return out
R = pd.DataFrame(sum(Parallel(2)(delayed(draw)(n, k) for n in (3, 5, 10, 15, 20, 30, 40, 50) for k in range(12)), [])); R.to_pickle(f'{OUT}/learning56c.pkl'); f = open(f'{OUT}/learning56c.log', 'w'); R['better'], R['betterr'] = R.df > R.d2, R.df > R.dr; q = R.groupby(['n', 'k']).agg(d2=('d2', 'mean'), df=('df', 'mean'), med=('df', 'median'), better=('better', 'mean'), betterr=('betterr', 'mean'), dr=('dr', 'mean'), auc=('auc', 'mean'), auc2=('auc2', 'mean'), cd=('cd', 'mean'), cf=('cf', 'mean'), worst=('df', 'min')); q['J'] = q.cd - q.cf; print((100 * q.groupby('n').mean()).round(1).to_string(), '\nspread between draws\n', (100 * q.groupby('n').std()).round(1).to_string(), file=f, flush=True); f.close(); print('done')
