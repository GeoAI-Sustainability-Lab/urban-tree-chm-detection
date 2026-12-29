# -*- coding: utf-8 -*-
"""Table of the sampled positions of the 56 cities with the inputs at the released position of the map (table56.pkl), and the functions of the leave-one-city-out evaluation: prediction of every city by a model without it, labels checked with laser scanning, detection and false positive rate for a range of thresholds."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import inventory; from model import Fusion, TERMS, weights; from sklearn.metrics import roc_auc_score; from joblib import Parallel, delayed
OUT = 'work/fusion'
NOALS = ['lacounty', 'pittsburgh', 'riverside', 'lasvegas', 'plano', 'batonrouge', 'tallahassee', 'wuerzburg']      # height above ground of the 3DEP product is not zero on roads (US cities); surface model from image matching (Wuerzburg)
COLUMNS = ['city', 'tree', 'h', 'w', 'lon', 'lat'] + TERMS + ['als25', 'als4']
def table():
    """all sampled positions, city by city in the order of inventory.CITIES"""
    T = pd.concat([pd.read_pickle(f'{OUT}/new/pos_{c}.pkl')[COLUMNS].assign(set='benchmark' if c in inventory.BENCHMARK else 'further') for c in inventory.CITIES], ignore_index=True); T.loc[T.city.isin(NOALS), ['als25', 'als4']] = np.nan; return T
def fitloco(T, use, terms=TERMS, C=0.05, train=None, cities=None):
    """scores of the positions 'use' of every city from a model without this city"""
    cc, y = T.city.values, T.tree.values.astype(int); tr = use & ((T.tree == 0) | (T.h >= 8)).values & (train if train is not None else True)
    def one(c): a = tr & (cc != c); q = use & (cc == c); return q, Fusion(False, terms, C).fit(T[a], y[a], weights(cc[a], y[a])).score(T[q])
    s = np.full(len(T), np.nan)
    for q, v in Parallel(2)(delayed(one)(c) for c in (cities or np.unique(cc))): s[q] = v
    return s
def labels(T): return ((T.tree == 1) & (T.h >= 8) & (T.als25 >= 2)).values, ((T.tree == 0) & (T.als4 < 2)).values
def alscities(T): P, E = labels(T); return [c for c in np.unique(T.city) if (P & (T.city == c)).sum() >= 50 and (E & (T.city == c)).sum() >= 100]
def curve(T, s, g, C): P, E = labels(T); return np.array([[(s[P & (T.city == c).values] > t).mean() for t in g] for c in C]), np.array([[(s[E & (T.city == c).values] > t).mean() for t in g] for c in C])
def report(T, s, nm, p, C, g=np.linspace(.05, .97, 185)):
    m = T.m5.values; d, e = curve(T, s, g, C); J = (d - e).mean(0); k = int(np.argmax(J)); d2, e2 = curve(T, m.astype(float), np.array([.5, 1.5]), C); at = lambda q: (lambda j: f'{100 * d.mean(0)[j]:.1f}/{100 * e.mean(0)[j]:.1f}')(int(np.argmin(np.abs(e.mean(0) - q)))); tr, em = ((T.tree == 1) & (T.h >= 8)).values, (T.tree == 0).values; R = []
    for c in np.unique(T.city): q = (T.city == c).values; a, b = q & tr, q & em; R.append(dict(city=c, set=T.set[q].iloc[0], d2=(m[a] >= 2).mean(), d1=(m[a] >= 1).mean(), df=(s[a] > g[k]).mean(), e2=(m[b] >= 2).mean(), ef=(s[b] > g[k]).mean(), auc=roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[s[a], s[b]]), auc2=roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(b.sum())], np.r_[m[a], m[b]])))
    R = pd.DataFrame(R).set_index('city'); p(f"{nm}: t {g[k]:.3f} ALS ({len(C)}) found/false {100 * d.mean(0)[k]:.1f}/{100 * e.mean(0)[k]:.1f} J {100 * J[k]:.1f} (CHM v2 >= 2 m {100 * d2.mean(0)[1]:.1f}/{100 * e2.mean(0)[1]:.1f}, >= 1 m {100 * d2.mean(0)[0]:.1f}/{100 * e2.mean(0)[0]:.1f}); at the false rate of >= 2 m {at(e2.mean(0)[1])}, of >= 1 m {at(e2.mean(0)[0])}")
    for st in ('benchmark', 'further'): r = R[R.set == st]; p(f"   {st}: detection mean {100 * r.d2.mean():.1f} -> {100 * r.df.mean():.1f} median {100 * r.d2.median():.1f} -> {100 * r.df.median():.1f}, better in {(r.df > r.d2).sum()} of {len(r)}, worst change {100 * (r.df - r.d2).min():.1f} ({(r.df - r.d2).idxmin()}); empty positions {100 * r.e2.mean():.1f} -> {100 * r.ef.mean():.1f}; AUC mean {100 * r.auc2.mean():.1f} -> {100 * r.auc.mean():.1f}, better in {(r.auc > r.auc2).sum()}")
    return R, g[k]
if __name__ == '__main__': T = table(); T.to_pickle(f'{OUT}/table56.pkl'); print(len(T), 'positions in', T.city.nunique(), 'cities; trees', int((T.tree == 1).sum()), 'empty', int((T.tree == 0).sum()), '; cities with labels checked by laser scanning', len(alscities(T)))
