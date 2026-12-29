# -*- coding: utf-8 -*-
"""(1) Deployment without a tree inventory: the co-registration windows of every city come from the regular grid; the models of the main analysis (city left out) are applied to the new inputs.
(2) Effect of the training cities and of the co-registration in the 31 further cities with the final ten inputs: 25 or 55 training cities, released or co-registered position.
(3) Everything from the 25 benchmark cities (offsets, model, threshold) and windows from the grid, applied to the 31 further cities.
Writes free_eval.json, free_eval.pkl (scores) and free_eval.log. usage: free_eval.py [seed]"""
import sys, os, json, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from design56c import *; from height56c import HeightV; from scipy.stats import wilcoxon
O51 = 'work/validation'; S = sys.argv[1] if len(sys.argv) > 1 else '51'; g = np.linspace(.05, .97, 185)
T = pd.read_pickle(f'{OUT}/table56c.pkl'); t = json.load(open(f'{OUT}/threshold56c.json'))['t']; cc, y = T.city.values, T.tree.values.astype(int); cities = np.unique(cc); C = alscities(T); P, E = labels(T); big = ((T.tree == 1) & (T.h >= 8)).values; em = (T.tree == 0).values; use = em | big; bench = sorted(T.city[T.set == 'benchmark'].unique()); fur = [c for c in cities if c not in bench]; f = open(f'{O51}/free_eval_{S}.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); J = {}; m0 = (T.m5raw >= 2).values
def replace(folder, cols, cs, sfx=''):
    """table of the positions with other values of the inputs cols; take() checks city, number, identifier and coordinates of the positions"""
    X = T.copy()
    for c in cs:
        i = np.where(cc == c)[0]; R = take(pd.read_pickle(f'{O51}/{folder}/{c}{sfx}.pkl'), T, c)
        for k in cols: X.loc[i, k] = R[k].values
    return X
def show(h, nm, base=m0, score=None, base_score=None, cs=cities):
    A = [c for c in C if c in cs]; d = np.array([h[P & (cc == c)].mean() for c in A]); e = np.array([h[E & (cc == c)].mean() for c in A]); a = np.array([h[big & (cc == c)].mean() for c in cs]); b = np.array([base[big & (cc == c)].mean() for c in cs]); z = np.array([h[em & (cc == c)].mean() for c in cs]); o = dict(cities=len(cs), als=len(A), found=d.mean(), false=e.mean(), J=(d - e).mean(), median=np.median(a), mean=a.mean(), median0=np.median(b), better=int((a > b).sum()), equal=int((a == b).sum()), lower=int((a < b).sum()), p=float(wilcoxon(a, b).pvalue), empty=np.median(z))
    if score is not None: q = lambda v: np.array([roc_auc_score(np.r_[np.ones((big & (cc == c)).sum()), np.zeros((em & (cc == c)).sum())], np.r_[v[big & (cc == c)], v[em & (cc == c)]]) for c in cs]); u, v = q(score), q(T.m5raw.values.astype(float)); o.update(auc=u.mean(), auc0=v.mean(), auc_better=int((u > v).sum()), auc_p=float(wilcoxon(u, v).pvalue))
    p(f"{nm}: ALS labels ({len(A)}) found {100 * o['found']:.1f} false {100 * o['false']:.1f} J {100 * o['J']:.1f} | {len(cs)} cities median {100 * o['median0']:.1f} -> {100 * o['median']:.1f} (mean {100 * o['mean']:.1f}), better {o['better']} equal {o['equal']} lower {o['lower']}, p {o['p']:.2g}, empty positions {100 * o['empty']:.1f}" + (f", AUC {100 * o['auc0']:.1f} -> {100 * o['auc']:.1f}, better in {o['auc_better']}" if score is not None else '')); return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in o.items()}
J['main_reg'] = show((T.m5 >= 2).values, 'main: co-registered map'); J['main'] = show((T.score > t).values, 'main: fusion', score=T.score.values)
# (1) grid windows, models of the main analysis
X = replace('reg_free', ['m5', 'm9', 'c10', 'c30'], cities, f'_{S}'); M = pickle.load(open(f'{OUT}/fusion56c.pkl', 'rb'))['loco']; s1 = np.full(len(T), np.nan)
for c in cities: q = cc == c; s1[q] = M[c].score(X[q])
J['grid_reg'] = show((X.m5 >= 2).values, 'grid windows: co-registered map'); J['grid'] = show(s1 > t, 'grid windows: fusion', score=s1); d = np.array([((s1 > t)[big & (cc == c)].mean() - (T.score.values > t)[big & (cc == c)].mean()) for c in cities]); J['grid_vs_main'] = dict(median=float(np.median(d)), min=float(d.min()), max=float(d.max()), argmin=str(cities[d.argmin()]), argmax=str(cities[d.argmax()]), within1=int((np.abs(d) <= .01).sum()), within2=int((np.abs(d) <= .02).sum()), p=float(wilcoxon(d[d != 0]).pvalue)); p('change of the detection by city, grid minus main', J['grid_vs_main']); keep = dict(grid=s1.astype(np.float32), grid_m5=X.m5.values.astype(np.float32))
a_ = np.array([[(s1 > t)[P & (cc == c)].mean(), (s1 > t)[E & (cc == c)].mean(), (T.score.values > t)[P & (cc == c)].mean(), (T.score.values > t)[E & (cc == c)].mean()] for c in C]); J['grid_vs_main']['p_found'] = float(wilcoxon(a_[:, 0], a_[:, 2]).pvalue); J['grid_vs_main']['p_false'] = float(wilcoxon(a_[:, 1], a_[:, 3]).pvalue); p('ALS labels, grid against main: p found', J['grid_vs_main']['p_found'], 'false', J['grid_vs_main']['p_false'])
if S == '51':
    # (2) training cities and position
    U = regtable(ndvi=False, chm=False); isb = np.isin(cc, bench); Cb = [c for c in C if c in bench]; A = pd.read_pickle(f'{OUT}/alts56c.pkl')
    def pick(s, cs): d, e = curve(T, s, g, cs); return float(g[int(np.argmax((d - e).mean(0)))])
    def loo(X, tr):
        def one(c): a = tr & use & (cc != c); return c, Fusion(False, T10).fit(X[a], y[a], weights(cc[a], y[a])).score(X[cc == c])
        s = np.full(len(T), np.nan)
        for c, v in Parallel(2)(delayed(one)(c) for c in Cb): s[cc == c] = v
        return s
    def bench_model(X): a = isb & use; return Fusion(False, T10).fit(X[a], y[a], weights(cc[a], y[a]))
    def nested_t(s):
        """threshold for every further city: from the ALS cities without it"""
        d, e = curve(T, s, g, C); h = np.zeros(len(T), bool); L = []
        for c in fur: k = [i for i, x in enumerate(C) if x != c]; tt = float(g[int(np.argmax((d - e)[k].mean(0)))]); h[cc == c] = s[cc == c] > tt; L.append(tt)
        return h, L
    for nm, X_ in (('released', U), ('co-registered', T)):
        tb = pick(loo(X_, isb), Cb); s = bench_model(X_).score(X_); J[f'25 {nm}'] = dict(t=tb, **show(s > tb, f'25 training cities, {nm} position, t {tb:.3f}', score=s, cs=fur)); keep[f'25 {nm}'] = s.astype(np.float32)
        s = A['released positions'].astype(float) if nm == 'released' else T.score.values.astype(float); h, L = nested_t(s); J[f'55 {nm}'] = dict(t=[min(L), max(L)], **show(h, f'55 training cities, {nm} position, t {min(L):.3f}-{max(L):.3f}', score=s, cs=fur))
    # (3) everything from the benchmark cities
    X = replace('reg_bench', ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m'], cities); tb = pick(loo(X, isb), Cb); s = bench_model(X).score(X); J['25 all, grid'] = dict(t=tb, **show(s > tb, f'offsets, model and threshold of the 25 benchmark cities, grid windows, t {tb:.3f}', score=s, cs=fur)); J['25 all, grid reg'] = show((X.m5 >= 2).values, 'the same, co-registered map', cs=fur); keep['25 all, grid'] = s.astype(np.float32)
json.dump(J, open(f'{O51}/free_eval_{S}.json', 'w'), indent=1); pd.to_pickle(keep, f'{O51}/free_eval_{S}.pkl'); print(open(f'{O51}/free_eval_{S}.log').read())
