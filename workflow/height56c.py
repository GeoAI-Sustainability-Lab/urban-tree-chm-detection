# -*- coding: utf-8 -*-
"""Height of the trees found by the fusion: additive ridge regression of the ALS height (largest non-building height within 2.5 m) on the ten inputs of the fusion, fitted on the inventoried trees of the ALS cities except the city that is predicted.
The predictions are rescaled so that their variance equals that of the ALS heights of the training trees (reduced major axis, Cohen et al. 2003), since a regression alone draws small and tall trees towards the mean.
heights(T) returns left-out heights, mean height of the training trees, the model of all ALS cities and the models of the left-out cities. As a script: writes them into table56c.pkl and fusion56c.pkl and compares targets (height56c.log)."""
import sys, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from height_dev import Height, cityweights; from sklearn.preprocessing import SplineTransformer; from sklearn.linear_model import Ridge
T10 = ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m', 'b10', 'b30']
class HeightV(Height):
    """additive ridge regression with the variance of the target; knots between the 0.5th and 99.5th percentile of an input and constant beyond, since few trees support a curve at the ends (height_tail.py)"""
    keep = True
    def fit(self, X, h, w):
        v = {t: X[t].values.astype(float) for t in self.terms}; self.med = {t: float(np.nanmedian(v[t])) for t in self.terms}; v = {t: np.nan_to_num(v[t], nan=self.med[t]) for t in self.terms}; self.sp = {t: SplineTransformer(n_knots=6, degree=3, knots='quantile', extrapolation='constant').fit(np.clip(v[t], *np.quantile(v[t], [.005, .995]))[:, None]) for t in self.terms}
        L = self._raw(X); self.cut = np.r_[0, np.cumsum([l.shape[1] for l in L])]; Z = np.concatenate(L, 1); self.mu, sd = Z.mean(0), Z.std(0); self.sd = np.where(sd > 1e-9, sd, np.inf); self.rg = Ridge(alpha=self.alpha).fit((Z - self.mu) / self.sd, h, sample_weight=w); u = Height.height(self, X); self.mu_u, self.mu_h = np.average(u, weights=w), np.average(h, weights=w); self.k = float(np.sqrt(np.average((h - self.mu_h) ** 2, weights=w) / np.average((u - self.mu_u) ** 2, weights=w))); return self
    def height(self, X): u = Height.height(self, X); return self.mu_h + self.k * (u - self.mu_u)
def heights(T, terms=T10, cls=HeightV, target='als25', use=None, alpha=30.):
    from design56 import alscities
    C = alscities(T); cc = T.city.values; tr = ((T.tree == 1) & (T.als25 >= 2) & T.city.isin(C)).values if use is None else use; y = T[target].values.astype(float); h, hm, M = np.full(len(T), np.nan), np.full(len(T), np.nan), {}
    full = cls(False, terms, alpha).fit(T[tr], y[tr], cityweights(cc[tr])); mf = np.average(y[tr], weights=cityweights(cc[tr]))
    for c in np.unique(cc):
        q = cc == c; a = tr & ~q
        if a.sum() == tr.sum(): M[c], m = full, mf
        else: M[c] = cls(False, terms, alpha).fit(T[a], y[a], cityweights(cc[a])); m = np.average(y[a], weights=cityweights(cc[a]))
        h[q], hm[q] = M[c].height(T[q]), m
    return h, hm, full, M
if __name__ == '__main__':
    from design56 import alscities, OUT
    T = pd.read_pickle(f'{OUT}/table56c.pkl'); Q = pickle.load(open(f'{OUT}/fusion56c.pkl', 'rb')); t = Q['t']; f = open(f'{OUT}/height56c.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); C = alscities(T); cc = T.city.values; P = ((T.tree == 1) & (T.als25 >= 2) & T.city.isin(C)).values; big = P & (T.h >= 8).values; F = (T.score > t).values; A = T.als25.values.astype(float)
    def ev(nm, v, S):
        for sn, q0 in S:
            K = [c for c in C if (q0 & (cc == c)).sum() >= 30]; r = np.array([(lambda e, a, b: (e.mean(), np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.corrcoef(a, b)[0, 1], np.polyfit(b, a, 1)[0]))((v - A)[q0 & (cc == c)], v[q0 & (cc == c)], A[q0 & (cc == c)]) for c in K]); b = pd.cut(T.als25[q0], [2, 6, 10, 15, 20, 60]); m = pd.Series((v - A)[q0]).groupby(b.values, observed=True).mean().round(1).tolist(); p(f'{nm:44s} {sn:34s} n {int(q0.sum()):6d} cities {len(K):2d} bias {r[:, 0].mean():6.2f} MAE {r[:, 1].mean():5.2f} RMSE {r[:, 2].mean():5.2f} r {r[:, 3].mean():.2f} slope {r[:, 4].mean():.2f} | bias by ALS class {m}')
    S = [('>= 8 m, found by the fusion', big & F), ('>= 8 m, only the fusion', big & F & (T.m5raw < 2).values), ('all heights, found by the fusion', P & F)]; ev('CHM v2 as released', T.m5raw.values.astype(float), S); ev('CHM v2 co-registered', T.m5.values.astype(float), S)
    h, hm, full, M = heights(T); ev('ALS target, all trees, variance kept', h, S); ev('ALS target, all trees', heights(T, cls=Height)[0], S); ev('ALS target, trees >= 8 m, variance kept', heights(T, use=big)[0], S); ev('ALS target, trees >= 8 m', heights(T, use=big, cls=Height)[0], S); ev('ALS target, trees >= 8 m found by the fusion, variance kept', heights(T, use=big & F)[0], S); ev('ALS target, all trees found by the fusion, variance kept', heights(T, use=P & F)[0], S); ev('mean of the training trees', hm, S); ev('ALS target, all trees, map terms, variance kept', heights(T, terms=['m5', 'm9', 'c10', 'c30'])[0], S)
    p('share of left-out heights below 2 m among found trees', float((h[P & F] < 2).mean()), 'below 0', float((h[P & F] < 0).mean()), 'k', full.k); T['hf'], T['hmean'] = h, hm; Q['height'], Q['height_loco'] = full, M; T.to_pickle(f'{OUT}/table56c.pkl'); pickle.dump(Q, open(f'{OUT}/fusion56c.pkl', 'wb')); print('done')
