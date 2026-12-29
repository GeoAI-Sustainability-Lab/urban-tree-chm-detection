# -*- coding: utf-8 -*-
"""How much do the choices of the design matter? Nested cross-validation by eight groups of seven cities (two with ALS labels in every group).
For every group left out, the inputs, the position of the map (released or co-registered), the form of the terms, the penalty and the threshold are chosen by cross-validation among the other seven groups
(largest mean of found minus false over their ALS cities); the chosen design is fitted on the seven groups and applied to the group left out. Models are fitted once for every pair of groups left out.
Writes nested.pkl (scores of the outer models, inner curves, choices) and nested.log."""
import sys, os, json, pickle, itertools, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path[:0] = ['workflow', 'workflow']
from design56c import *; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
CS = 'work'; O51 = f'{CS}/validation'; CH, ND, BU = ['m5', 'm9', 'c10', 'c30'], ['p90', 'p50', 'p10', 'p50m'], ['b10', 'b30']
class Linear:
    def __init__(self, terms, C): self.t, self.C = terms, C
    def fit(self, X, y, w): self.med = X[self.t].median(); Z = X[self.t].fillna(self.med).values.astype(float); self.sc = StandardScaler().fit(Z); self.lr = LogisticRegression(C=self.C, max_iter=500).fit(self.sc.transform(Z), y, sample_weight=w); return self
    def score(self, X): return self.lr.predict_proba(self.sc.transform(X[self.t].fillna(self.med).values.astype(float)))[:, 1]
ADD = lambda terms, C=.05: (lambda: Fusion(False, terms, C)); LIN = lambda terms, C=.05: (lambda: Linear(terms, C))
CAND = {'r map': ('r', ADD(CH)), 'r map+ndvi': ('r', ADD(CH + ND)), 'r map+bld': ('r', ADD(CH + BU)), 'r map+ndvi+bld': ('r', ADD(CH + ND + BU)), 'r map+ndvi+bld+vh': ('r', ADD(CH + ND + ['vh'] + BU)), 'r map+ndvi+bld linear': ('r', LIN(CH + ND + BU)), 'r map+ndvi+bld C.005': ('r', ADD(CH + ND + BU, .005)), 'r map+ndvi+bld C.5': ('r', ADD(CH + ND + BU, .5)),
        '0 map+ndvi': ('0', ADD(CH + ND)), '0 map+ndvi+bld': ('0', ADD(CH + ND + BU)), '0 map+ndvi+bld+vh': ('0', ADD(CH + ND + ['vh'] + BU))}
if __name__ == '__main__':
    t0 = time.time(); D = {'r': pd.read_pickle(f'{OUT}/table56c.pkl')}; U = regtable(ndvi=False, chm=False); assert (U.city.values == D['r'].city.values).all() and np.allclose(U.lon, D['r'].lon); D['0'] = U; T = D['r']; f = open(f'{O51}/nested.log', 'w'); p = lambda *a: print(*a, file=f, flush=True)
    cc, y = T.city.values, T.tree.values.astype(int); use = ((T.tree == 0) | (T.h >= 8)).values; P, E = labels(T); C = alscities(T); cities = np.unique(cc); rng = np.random.default_rng(56); a, b = rng.permutation(C), rng.permutation([c for c in cities if c not in C]); G = [list(a[i::8]) + list(b[i::8]) for i in range(8)]; assert sorted(sum(G, [])) == sorted(cities); grp = {c: i for i, g in enumerate(G) for c in g}; gi = np.array([grp[c] for c in cc]); p('groups', G); lab = (P | E) & np.isin(cc, C); g = np.linspace(.05, .97, 185)
    jobs = [(k, z) for k in CAND for z in [(i,) for i in range(8)] + list(itertools.combinations(range(8), 2))]
    def one(k, z):
        pos, make = CAND[k]; X = D[pos]; tr = use & ~np.isin(gi, z); m = make().fit(X[tr], y[tr], weights(cc[tr], y[tr]))
        if len(z) == 1: q = np.where(gi == z[0])[0]; return k, z, q, m.score(X.iloc[q]).astype(np.float32)
        q = np.where(np.isin(gi, z) & lab)[0]; return k, z, q, m.score(X.iloc[q]).astype(np.float32)
    outer = {k: np.full(len(T), np.nan, np.float32) for k in CAND}; inner = {}
    for k in CAND:
        for k_, z, q, v in Parallel(2)(delayed(one)(k, z) for kk, z in jobs if kk == k):
            if len(z) == 1: outer[k][q] = v
            else: inner[(k, z)] = (q, v)
        s = outer[k]; d, e = curve(T, s.astype(float), g, C); J = (d - e).mean(0); i = int(np.argmax(J)); p(f"{k:24s} seven groups training, threshold on all ALS cities {g[i]:.3f}: found {100 * d.mean(0)[i]:.1f} false {100 * e.mean(0)[i]:.1f} J {100 * J[i]:.1f}   ({time.time() - t0:.0f} s)"); pickle.dump(dict(outer=outer, inner=inner, groups=G), open(f'{O51}/nested.pkl', 'wb'))
    def cv(k, a):
        """found and false of the ALS cities outside group a, from models without a and without the group of the city"""
        F, S = [], []
        for c in C:
            if grp[c] == a: continue
            q, v = inner[(k, tuple(sorted((a, grp[c]))))]; m = cc[q] == c; F.append([(v[m & P[q]] > t).mean() for t in g]); S.append([(v[m & E[q]] > t).mean() for t in g])
        return np.array(F).mean(0) - np.array(S).mean(0)
    pick, hit = [], np.zeros(len(T), bool); fix = np.zeros(len(T), bool)
    for a_ in range(8):
        J = {k: cv(k, a_) for k in CAND}; k = max(J, key=lambda x: J[x].max()); t = g[int(np.argmax(J[k]))]; q = gi == a_; hit[q] = outer[k][q] > t; tf = g[int(np.argmax(J['r map+ndvi+bld']))]; fix[q] = outer['r map+ndvi+bld'][q] > tf; pick.append((a_, k, float(t), float(J[k].max()), float(tf))); p('left out', a_, 'chosen', k, 'threshold', round(t, 3), 'inner J', round(100 * J[k].max(), 1), '| all designs', {x: round(100 * float(v.max()), 1) for x, v in J.items()}, '| final design, its threshold', round(tf, 3))
    def show(h, nm):
        d = np.array([h[P & (cc == c)].mean() for c in C]); e = np.array([h[E & (cc == c)].mean() for c in C]); big = ((T.tree == 1) & (T.h >= 8)).values; m0 = (T.m5raw >= 2).values; a = np.array([h[big & (cc == c)].mean() for c in cities]); b = np.array([m0[big & (cc == c)].mean() for c in cities]); p(f"{nm}: found {100 * d.mean():.1f} false {100 * e.mean():.1f} J {100 * (d - e).mean():.1f}; 56 cities median {100 * np.median(b):.1f} -> {100 * np.median(a):.1f}, better in {(a > b).sum()}, equal {(a == b).sum()}, lower {(a < b).sum()}"); return dict(found=d.mean(), false=e.mean(), median=np.median(a), better=int((a > b).sum()))
    R = dict(nested=show(hit, 'nested: design and threshold chosen inside'), final=show(fix, 'final design, threshold chosen inside'), main=show((T.score > json.load(open(f'{OUT}/threshold56c.json'))['t']).values, 'main analysis')); pickle.dump(dict(outer=outer, inner=inner, groups=G, pick=pick, hit=hit, fix=fix, result=R), open(f'{O51}/nested.pkl', 'wb')); json.dump(dict(result=R, pick=pick, groups=G), open(f'{O51}/nested.json', 'w'), default=float, indent=1); p(f'{time.time() - t0:.0f} s'); print('done')
