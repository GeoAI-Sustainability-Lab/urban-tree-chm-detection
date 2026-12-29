# -*- coding: utf-8 -*-
"""Height of the trees that the fusion adds: additive ridge regression of tree height on the inputs of the fusion, every city left out in turn; checked against ALS (largest height within 2.5 m) and the inventories."""
import sys, os, numpy as np, pandas as pd, pickle; sys.path[:0] = ['workflow', 'workflow']
from model import Fusion, TERMS; from citycodes import CODE; from sklearn.linear_model import Ridge
CS = 'work'; OUT = f'{CS}/fusion'
class Height(Fusion):
    """same terms and splines, squared loss"""
    def __init__(self, season=True, terms=TERMS, alpha=30.0): super().__init__(season, terms); self.alpha = alpha
    def fit(self, X, h, w):
        from sklearn.preprocessing import SplineTransformer
        self.med = {t: float(np.nanmedian(X[t].values.astype(float))) for t in self.terms}; self.sp = {t: SplineTransformer(n_knots=6, degree=3, knots='quantile', extrapolation='constant').fit(np.nan_to_num(X[t].values.astype(float), nan=self.med[t])[:, None]) for t in self.terms}
        L = self._raw(X); self.cut = np.r_[0, np.cumsum([l.shape[1] for l in L])]; Z = np.concatenate(L, 1); self.mu, sd = Z.mean(0), Z.std(0); self.sd = np.where(sd > 1e-9, sd, np.inf); self.rg = Ridge(alpha=self.alpha).fit((Z - self.mu) / self.sd, h, sample_weight=w); return self
    def height(self, X): return self.rg.predict((np.concatenate(self._raw(X), 1) - self.mu) / self.sd)
def cityweights(c): w = 1 / pd.Series(1, index=range(len(c))).groupby(np.asarray(c)).transform('size').values; return w / w.mean()
def loco_height(T, season=True, terms=TERMS, target='h', use=None):
    k = ((T.tree == 1) & (T.h >= 8) & T[target].notna()).values if use is None else use; o = np.full(len(T), np.nan); cc = T.city.values
    for c in np.unique(cc): a = k & (cc != c); o[cc == c] = Height(season, terms).fit(T[a], T[target].values[a].astype(float), cityweights(cc[a])).height(T[cc == c])
    return o
if __name__ == '__main__':
    T = pd.read_pickle(f'{OUT}/final_table.pkl'); t = pickle.load(open(f'{OUT}/fusion.pkl', 'rb'))['t']; f = open(f'{OUT}/height_dev.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); T['hv2'] = loco_height(T, False, ['m5', 'm9', 'c10', 'c30']); T['hf'] = loco_height(T); T['ha'] = loco_height(T, False, ['p90', 'p50', 'p10', 'p50m', 'vh', 'b10', 'b30']); T['htrain'] = np.nan
    for c in T.city.unique(): k = (T.city == c) & (T.tree == 1) & (T.h >= 8); T.loc[T.city == c, 'hmean'] = np.average(T.h[(T.city != c) & (T.tree == 1) & (T.h >= 8)], weights=cityweights(T.city[(T.city != c) & (T.tree == 1) & (T.h >= 8)].values))
    P = (T.tree == 1) & (T.h >= 8); A = P & (T.als25 >= 2); mis = T.m5 < 2; rec = mis & (T.score > t)
    def line(nm, k, ref):
        r = [];
        for col in ('m5', 'hmean', 'ha', 'hv2', 'hf'):
            e = (T[col] - T[ref])[k]; g = e.groupby(T.city[k]); n = g.size(); q = n[n >= 30].index; r.append(f"{col}: bias {g.mean()[q].mean():6.2f} MAE {e.abs().groupby(T.city[k]).mean()[q].mean():5.2f} RMSE {np.sqrt((e ** 2).groupby(T.city[k]).mean()[q]).mean():5.2f} r {np.mean([np.corrcoef(T[col][k & (T.city == c)], T[ref][k & (T.city == c)])[0, 1] for c in q]) if col != 'hmean' else np.nan:5.2f}")
        p(nm, f'(n {int(k.sum())}, {len(q)} cities)'); [p('   ', x) for x in r]
    line('ALS, all found or missed trees', A, 'als25'); line('ALS, trees that CHM v2 misses', A & mis, 'als25'); line('ALS, recovered trees', A & rec, 'als25'); line('inventory, all', P, 'h'); line('inventory, recovered', P & rec, 'h'); p('inventory against ALS', (T.h - T.als25)[A].groupby(T.city[A]).agg(['mean', 'std']).round(2).T.to_string()); T[['city', 'hv2', 'hf', 'ha']].to_pickle(f'{OUT}/height_dev.pkl'); print('done')
