# -*- coding: utf-8 -*-
"""Additive models of the fusion: logistic regression for the probability of a tree, ridge regression for the height; inputs as cubic B-splines."""
import warnings, numpy as np, pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import LogisticRegression, Ridge
warnings.filterwarnings('ignore', message="'C' was deprecated")          # scikit-learn from 1.10 on; the parameter leaves in 1.14 (requirements.txt)
TERMS = ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m', 'vh', 'b10', 'b30']
RENAME = {'v2_m5': 'm5', 'v2_m9': 'm9', 'v2_c10': 'c10', 'v2_c30': 'c30', 'p90_21': 'p90', 'p50_21': 'p50', 'p10_21': 'p10', 'p50m_21': 'p50m', 'vh_21': 'vh'}
class Fusion:
    def __init__(self, season=True, terms=TERMS, C=0.05): self.season, self.terms, self.C = season, list(terms), C
    def _raw(self, X):
        L = [self.sp[t].transform(np.nan_to_num(X[t].values.astype(float), nan=self.med[t])[:, None]) for t in self.terms]
        if self.season: s = X['s'].values.astype(float); z = (np.nan_to_num(X['m5'].values.astype(float)) < 1).astype(float); a = np.nan_to_num((X['p90'] - X['p10']).values.astype(float)); L.append(np.c_[s * z * a, s * a, z * a, s * z, s])
        return L
    def fit(self, X, y, w):
        self.med = {t: float(np.nanmedian(X[t].values.astype(float))) for t in self.terms}; self.sp = {t: SplineTransformer(n_knots=6, degree=3, knots='quantile', extrapolation='constant').fit(np.nan_to_num(X[t].values.astype(float), nan=self.med[t])[:, None]) for t in self.terms}
        L = self._raw(X); self.cut = np.r_[0, np.cumsum([l.shape[1] for l in L])]; Z = np.concatenate(L, 1); self.mu, sd = Z.mean(0), Z.std(0); self.sd = np.where(sd > 1e-9, sd, np.inf); self.lr = LogisticRegression(C=self.C, max_iter=500).fit((Z - self.mu) / self.sd, y, sample_weight=w); return self
    def logit(self, X): return ((np.concatenate(self._raw(X), 1) - self.mu) / self.sd) @ self.lr.coef_[0] + self.lr.intercept_[0]
    def score(self, X): return 1 / (1 + np.exp(-self.logit(X)))
    def parts(self, X):
        """contribution of every term to the log-odds, centred on the training data"""
        Z = (np.concatenate(self._raw(X), 1) - self.mu) / self.sd; n = self.terms + (['season'] if self.season else []); return pd.DataFrame({k: Z[:, a:b] @ self.lr.coef_[0][a:b] for k, a, b in zip(n, self.cut[:-1], self.cut[1:])}, index=X.index)
def weights(city, y): w = 1 / pd.Series(1, index=range(len(y))).groupby([np.asarray(city), np.asarray(y)]).transform('size').values; return w / w.mean()
class Height(Fusion):
    """same terms and splines, squared loss"""
    def __init__(self, season=True, terms=TERMS, alpha=30.0): super().__init__(season, terms); self.alpha = alpha
    def fit(self, X, h, w):
        self.med = {t: float(np.nanmedian(X[t].values.astype(float))) for t in self.terms}; self.sp = {t: SplineTransformer(n_knots=6, degree=3, knots='quantile', extrapolation='constant').fit(np.nan_to_num(X[t].values.astype(float), nan=self.med[t])[:, None]) for t in self.terms}
        L = self._raw(X); self.cut = np.r_[0, np.cumsum([l.shape[1] for l in L])]; Z = np.concatenate(L, 1); self.mu, sd = Z.mean(0), Z.std(0); self.sd = np.where(sd > 1e-9, sd, np.inf); self.rg = Ridge(alpha=self.alpha).fit((Z - self.mu) / self.sd, h, sample_weight=w); return self
    def height(self, X): return self.rg.predict((np.concatenate(self._raw(X), 1) - self.mu) / self.sd)
def cityweights(c): w = 1 / pd.Series(1, index=range(len(c))).groupby(np.asarray(c)).transform('size').values; return w / w.mean()
