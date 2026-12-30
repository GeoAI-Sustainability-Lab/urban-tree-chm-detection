# -*- coding: utf-8 -*-
"""Rows of tables/variants.csv (variants of the method in 56 cities) and tables/transfer.csv (transfer to the 31 further cities): detection rate, false positive rate, Youden index, and AUC on the labels checked by laser scanning,
median detection rate on the inventory labels, and number of cities above the released map. Reads the results of steps 11, 16, 17, 19, 26, and 27.
Writes work/validation/variants.json (values and thresholds), variants.csv, and transfer.csv, and prints the rows that differ from tables/ at the printed digits. usage: variants.py"""
import sys, os, json, csv, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from design56c import *
O51 = 'work/validation'; GRID = np.linspace(.05, .97, 185)
T = pd.read_pickle(f'{OUT}/table56c.pkl'); t = json.load(open(f'{OUT}/threshold56c.json'))['t']; cc = T.city.values; cities = np.unique(cc); C = alscities(T); P, E = labels(T); big = ((T.tree == 1) & (T.h >= 8)).values; bench = sorted(T.city[T.set == 'benchmark'].unique()); fur = [c for c in cities if c not in bench]; m0 = (T.m5raw >= 2).values
IX = {c: np.flatnonzero(cc == c) for c in cities}; TREE, EMPTY, BIG = ({c: i[m[i]] for c, i in IX.items()} for m in (P, E, big))
def row(hit, score, cs, threshold=None):
    A = [c for c in C if c in cs]; d = np.array([hit[TREE[c]].mean() for c in A]); e = np.array([hit[EMPTY[c]].mean() for c in A]); a = np.array([hit[BIG[c]].mean() for c in cs]); b = np.array([m0[BIG[c]].mean() for c in cs])
    auc = np.mean([roc_auc_score(np.r_[np.ones(len(TREE[c])), np.zeros(len(EMPTY[c]))], np.r_[score[TREE[c]], score[EMPTY[c]]]) for c in A])
    return dict(threshold=threshold, als=len(A), cities=len(cs), found=float(d.mean()), false=float(e.mean()), J=float((d - e).mean()), auc=float(auc), median=float(np.median(a)), better=int((a > b).sum()), lower=int((a < b).sum()))
def youden(s):
    """mean Youden index of the cities with checked labels at every threshold of the grid, one row for each city"""
    return np.array([[(s[TREE[c]] > u).mean() - (s[EMPTY[c]] > u).mean() for u in GRID] for c in C])
def best(s): u = float(GRID[int(np.argmax(youden(s).mean(0)))]); return row(s > u, s, cities, u)
def without_city(s):
    """threshold of every further city from the cities with checked labels without it"""
    J = youden(s); return {c: float(GRID[int(np.argmax(J[[i for i, x in enumerate(C) if x != c]].mean(0)))]) for c in fur}
def at(s, th):
    h = np.zeros(len(T), bool)
    for c, u in th.items(): h[IX[c]] = s[IX[c]] > u
    return h
num = lambda x: np.asarray(x).astype(float)
raw, reg, X = num(T.m5raw), num(T.m5), num(T.score); A = {k: num(v) for k, v in pd.read_pickle(f'{OUT}/alts56c.pkl').items()}; D = {k: num(v) for k, v in pd.read_pickle(f'{OUT}/design56d.pkl').items()}; F = {k: num(v) for k, v in pd.read_pickle(f'{O51}/free_eval_51.pkl').items()}; J1 = json.load(open(f'{O51}/free_eval_51.json')); N = pickle.load(open(f'{O51}/nested.pkl', 'rb'))
grp = {c: i for i, x in enumerate(N['groups']) for c in x}; gi = np.array([grp[c] for c in cc]); ns = np.full(len(T), np.nan)
for a_, k, *_ in N['pick']: q = gi == a_; ns[q] = N['outer'][k][q]
picks = [float(x[2]) for x in N['pick']] if len(N['pick'][0]) > 2 else None
# ---- variants in 56 cities, each evaluated in cities left out of the training
V = {'Released map, 2 m rule': row(m0, raw, cities, '2 m'), 'Co-registered map, 2 m rule': row(reg >= 2, reg, cities, '2 m'), 'Released map, 1 m rule': row(raw >= 1, raw, cities, '1 m'), 'Co-registered map, 1 m rule': row(reg >= 1, reg, cities, '1 m')}
V['Additive, ten inputs (corrected map)'] = row(X > t, X, cities, t); V['Linear logistic regression'] = best(A['linear']); V['Gradient-boosted trees'] = best(A['boosted']); V['Additive, inputs at released positions'] = r_ = best(A['released positions']); V['Corrected map, threshold of the row above'] = row(X > r_['threshold'], X, cities, r_['threshold'])
for k, n in (('CHM v2', 'CHM v2 only'), ('CHM v2 and buildings',) * 2, ('CHM v2 and NDVI',) * 2, ('NDVI', 'NDVI only'), ('NDVI and buildings',) * 2): V[k] = best(D[n])
for k, n in (('m5', 'Largest height, 5 × 5 pixels'), ('m9', 'Largest height, 9 × 9 pixels'), ('c10', 'Canopy share, 10 m'), ('c30', 'Canopy share, 30 m'), ('p90', 'NDVI, 90th percentile'), ('p50', 'NDVI, median'), ('p10', 'NDVI, 10th percentile'), ('p50m', 'NDVI, median over 30 m'), ('b10', 'Building share, 12 m'), ('b30', 'Building share, 30 m')): V[n] = best(D[f'without {k}'])
V['Nested cross-validation'] = row(N['hit'], ns, cities, picks); V['Windows from the regular grid, co-registered map'] = row(F['grid_m5'] >= 2, F['grid_m5'], cities, '2 m'); V['Windows from the regular grid, corrected map'] = row(F['grid'] > t, F['grid'], cities, t)
# ---- transfer to the further cities; the models of 55 cities take their threshold without the evaluated city
W = without_city(X); R = {'Released map': row(m0, raw, fur, '2 m'), 'Co-registered map': row(reg >= 2, reg, fur, '2 m')}
def from25(k, *old): u = J1[k]['t']; o = row(F[k] > u, F[k], fur, u); assert all(abs(o[j] - J1[k][j]) < 1e-6 for j in ('J', 'median')), k; return o
R['Fusion only, 25 training cities'] = from25('25 released'); w = without_city(A['released positions']); R['Fusion only, 55 training cities'] = row(at(A['released positions'], w), A['released positions'], fur, sorted(set(w.values()))); R['Corrected map, 25 training cities'] = from25('25 co-registered'); R['Corrected map, 55 training cities'] = row(at(X, W), X, fur, sorted(set(W.values()))); R['Corrected map, 25 training cities, threshold of the row above'] = row(at(F['25 co-registered'], W), F['25 co-registered'], fur, sorted(set(W.values())))
bm = reg.copy()
for c in fur: bm[IX[c]] = num(take(pd.read_pickle(f'{O51}/reg_bench/{c}.pkl'), T, c)['m5'])
R['Co-registered map, parameters of 25 cities, regular grid'] = row(bm >= 2, bm, fur, '2 m'); R['Corrected map, parameters of 25 cities, regular grid'] = from25('25 all, grid')
out = dict(variants=V, transfer=R)
if os.path.exists(f'{O51}/free_eval_52.pkl'): F2 = {k: num(v) for k, v in pd.read_pickle(f'{O51}/free_eval_52.pkl').items()}; out['second_random_order'] = {'Windows from the regular grid, co-registered map': row(F2['grid_m5'] >= 2, F2['grid_m5'], cities, '2 m'), 'Windows from the regular grid, corrected map': row(F2['grid'] > t, F2['grid'], cities, t)}
json.dump(out, open(f'{O51}/variants.json', 'w'), indent=1, ensure_ascii=False)
printed = lambda v, first: [f"{100 * v['found']:.1f}", f"{100 * v['false']:.1f}", f"{100 * v['J']:.1f}", f"{v['auc']:.3f}", f"{100 * v['median']:.1f}", '' if first else str(v['better'])]
for s, head in (('variants', 'Variant'), ('transfer', 'Product')):
    L = [[k, *printed(v, k.startswith('Released map') and i == 0)] for i, (k, v) in enumerate(out[s].items())]
    with open(f'{O51}/{s}.csv', 'w', encoding='utf-8', newline='') as fh: q = csv.writer(fh, lineterminator='\n'); q.writerow([head, 'Detection rate (%)', 'False positive rate (%)', 'Youden index', 'AUC', 'Median detection rate (%)', 'Cities improved']); q.writerows(L)
    p = f'tables/{s}.csv'; old = {r[0]: r[1:] for r in csv.reader(open(p, encoding='utf-8')) if any(r[1:])} if os.path.exists(p) else {}; print(s, len(L), 'rows;', f'{len(set(old) - {head})} rows in tables/' if old else 'no tables/ to compare with')
    if old: assert set(old) - {head} == {r[0] for r in L}, set(old) ^ {r[0] for r in L}
    for r in L:
        if old and old[r[0]] != r[1:]: print('  differs', r[0], '| tables/', *old[r[0]], '| this run', *r[1:])
