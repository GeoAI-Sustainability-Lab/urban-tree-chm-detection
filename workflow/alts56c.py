# -*- coding: utf-8 -*-
"""Alternatives to the additive fusion with the same co-registered inputs, every one of 56 cities left out: linear logistic regression, gradient-boosted trees; and the additive fusion with the map and the composite at their released positions. Writes alts56c.pkl and alts56c.log."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path[:0] = ['workflow', 'workflow']
from design56c import *; from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
if __name__ == '__main__':
    T = pd.read_pickle(f'{OUT}/table56c.pkl'); C = alscities(T); f = open(f'{OUT}/alts56c.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); cc, y = T.city.values, T.tree.values.astype(int); tr = ((T.tree == 0) | (T.h >= 8)).values; res = {}; med = T.loc[tr, T10].median(); X = T[T10].fillna(med).values.astype(float)
    def loco(make):
        def one(c): a, q = tr & (cc != c), cc == c; m = make(); k = {'logisticregression__sample_weight': weights(cc[a], y[a])} if hasattr(m, 'steps') else {'sample_weight': weights(cc[a], y[a])}; return c, m.fit(X[a], y[a], **k).predict_proba(X[q])[:, 1]
        s = np.full(len(T), np.nan)
        for c, v in Parallel(2)(delayed(one)(c) for c in np.unique(cc)): s[cc == c] = v
        return s
    s = loco(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=500))); report(T, s, 'linear logistic regression, same inputs', p, C); res['linear'] = s.astype(np.float32)
    s = loco(lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, random_state=0)); report(T, s, 'gradient-boosted trees, same inputs', p, C); res['boosted'] = s.astype(np.float32)
    U = regtable(ndvi=False, chm=False); s = fitloco(U, np.ones(len(U), bool), terms=T10); report(U, s, 'additive fusion, inputs at released positions', p, C); res['released positions'] = s.astype(np.float32); pd.to_pickle(res, f'{OUT}/alts56c.pkl'); print('done')
