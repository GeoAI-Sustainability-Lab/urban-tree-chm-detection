# -*- coding: utf-8 -*-
"""Variants of the method in 56 cities and transfer to the 31 further cities: detection, false positive rate, Youden index and AUC with the labels checked by laser scanning, median detection with the inventory labels, cities above the released map.
Writes work/validation/variants.json (tables/variants.csv and tables/transfer.csv). usage: variants.py"""
import sys, os, json, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from design56c import *
O51 = 'work/validation'
T = pd.read_pickle(f'{OUT}/table56c.pkl'); t = json.load(open(f'{OUT}/threshold56c.json'))['t']; cc = T.city.values; cities = np.unique(cc); C = alscities(T); P, E = labels(T); big = ((T.tree == 1) & (T.h >= 8)).values; bench = sorted(T.city[T.set == 'benchmark'].unique()); fur = [c for c in cities if c not in bench]; m0 = (T.m5raw >= 2).values
def row(hit, score, cs):
    A = [c for c in C if c in cs]; d = np.array([hit[P & (cc == c)].mean() for c in A]); e = np.array([hit[E & (cc == c)].mean() for c in A]); a = np.array([hit[big & (cc == c)].mean() for c in cs]); b = np.array([m0[big & (cc == c)].mean() for c in cs])
    auc = np.mean([roc_auc_score(np.r_[np.ones((P & (cc == c)).sum()), np.zeros((E & (cc == c)).sum())], np.r_[score[P & (cc == c)], score[E & (cc == c)]]) for c in A]); o = dict(als=len(A), cities=len(cs), found=d.mean(), false=e.mean(), J=(d - e).mean(), auc=auc, median=np.median(a), better=int((a > b).sum()), lower=int((a < b).sum())); return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in o.items()}
F = {k: v.astype(float) for k, v in pd.read_pickle(f'{O51}/free_eval_51.pkl').items()}; J1 = json.load(open(f'{O51}/free_eval_51.json')); N = pickle.load(open(f'{O51}/nested.pkl', 'rb')); g = np.linspace(.05, .97, 185); out = {}
grp = {c: i for i, x in enumerate(N['groups']) for c in x}; gi = np.array([grp[c] for c in cc]); ns = np.full(len(T), np.nan)
for a_, k, *_ in N['pick']: q = gi == a_; ns[q] = N['outer'][k][q]
out['variants'] = {'released 2 m': row(m0, T.m5raw.values.astype(float), cities), 'co-registered 2 m': row((T.m5 >= 2).values, T.m5.values.astype(float), cities), 'released 1 m': row((T.m5raw >= 1).values, T.m5raw.values.astype(float), cities), 'co-registered 1 m': row((T.m5 >= 1).values, T.m5.values.astype(float), cities), 'main': row((T.score > t).values, T.score.values, cities), 'nested': row(N['hit'], ns, cities), 'grid map': row(F['grid_m5'] >= 2, F['grid_m5'], cities), 'grid': row(F['grid'] > t, F['grid'], cities)}
if os.path.exists(f'{O51}/free_eval_52.pkl'): F2 = {k: v.astype(float) for k, v in pd.read_pickle(f'{O51}/free_eval_52.pkl').items()}; out['variants']['grid 2 map'] = row(F2['grid_m5'] >= 2, F2['grid_m5'], cities); out['variants']['grid 2'] = row(F2['grid'] > t, F2['grid'], cities)
def loot(s):
    """hits with the threshold chosen on the ALS cities without the evaluated one"""
    d, e = curve(T, s, g, C); h = np.zeros(len(T), bool)
    for c in fur: k = [i for i, x in enumerate(C) if x != c]; h[cc == c] = s[cc == c] > float(g[int(np.argmax((d - e)[k].mean(0)))])
    return h
A = pd.read_pickle(f'{OUT}/alts56c.pkl'); r5 = A['released positions'].astype(float); X5 = T.score.values.astype(float); bm = T.m5.values.copy()
for c in fur: bm[cc == c] = take(pd.read_pickle(f'{O51}/reg_bench/{c}.pkl'), T, c)['m5'].values
r5 = np.asarray(r5); out['transfer'] = {'released map': row(m0, T.m5raw.values.astype(float), fur), 'co-registered map': row((T.m5 >= 2).values, T.m5.values.astype(float), fur), '25 released': row(F['25 released'] > J1['25 released']['t'], F['25 released'], fur), '55 released': row(loot(r5), r5, fur), '25 co-registered': row(F['25 co-registered'] > J1['25 co-registered']['t'], F['25 co-registered'], fur), '55 co-registered': row(loot(X5), X5, fur), 'all from 25, map': row(bm >= 2, bm.astype(float), fur), 'all from 25': row(F['25 all, grid'] > J1['25 all, grid']['t'], F['25 all, grid'], fur)}
for k in ('25 released', '55 released', '25 co-registered', '55 co-registered'): assert abs(out['transfer'][k]['J'] - J1[k]['J']) < 1e-6 and abs(out['transfer'][k]['median'] - J1[k]['median']) < 1e-6, k
assert abs(out['transfer']['all from 25']['J'] - J1['25 all, grid']['J']) < 1e-6 and abs(out['transfer']['all from 25, map']['J'] - J1['25 all, grid reg']['J']) < 1e-6
json.dump(out, open(f'{O51}/variants.json', 'w'), indent=1)
for s in out:
    for k, v in out[s].items(): print(f"{s} {k:20s} found {100 * v['found']:.1f} false {100 * v['false']:.1f} J {100 * v['J']:.1f} AUC {v['auc']:.3f} median {100 * v['median']:.1f} better {v['better']} lower {v['lower']} of {v['cities']}")
