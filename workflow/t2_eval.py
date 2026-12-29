# -*- coding: utf-8 -*-
"""T2, evaluation: canopy (ALS height >= 2 m) at the grid points outside buildings in 16 cities. Every model and every threshold comes from the other cities."""
import sys, os, glob, json, numpy as np, pandas as pd, time
from sklearn.preprocessing import SplineTransformer, StandardScaler; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline; from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.metrics import roc_auc_score; from joblib import Parallel, delayed
DST = 'work/canopy'; T = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(f'{DST}/t2_*.pkl')) if 'result' not in p], ignore_index=True); T = T[T.valid & ~T.onbld].reset_index(drop=True); y = (T.als >= 2).values.astype(int); cc = T.city.values; C = np.unique(cc); print('points', len(T), 'cities', len(C), 'canopy', y.mean().round(3), flush=True)
T10 = ['m5', 'm9', 'c10', 'c30', 'p90', 'p50', 'p10', 'p50m', 'b10', 'b30']; CTX = T10 + ['v0', 'mean3', 'mean7', 'mean15', 'mean31', 'mean61', 'max15', 'max31', 'sd5', 'sd15', 'dcan', 'dbld', 'inside', 'p90m', 'p10m', 'vv', 'vh', 'b0']; MAP = [k for k in CTX if k not in ('p90', 'p50', 'p10', 'p50m', 'p90m', 'p10m', 'vv', 'vh')]
rng = np.random.default_rng(1); sub = np.concatenate([rng.choice(np.where(cc == c)[0], 30000, replace=False) for c in C]); sc = cc[sub]; X = {k: np.nan_to_num(T[k].values.astype(np.float32), nan=float(np.nanmedian(T[k].values))) for k in CTX}; Z = lambda ks, i: np.stack([X[k][i] for k in ks], 1)
def add(ks): return make_pipeline(SplineTransformer(n_knots=6, degree=3, knots='quantile', extrapolation='constant'), StandardScaler(), LogisticRegression(C=.05, max_iter=300))
def gb(ks): return HistGradientBoostingClassifier(max_iter=250, learning_rate=.08, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1., random_state=0)
def loco(ks, make):
    def one(c):
        tr = sub[sc != c]; m = make(ks).fit(Z(ks, tr), y[tr]); q = np.where(cc == c)[0]; return q, m.predict_proba(Z(ks, q))[:, 1]
    s = np.zeros(len(T), np.float32)
    for q, v in Parallel(2)(delayed(one)(c) for c in C): s[q] = v
    return s
def conf(s, t): p = s >= t; return np.array([[(p & (y == 1) & (cc == c)).sum(), (p & (y == 0) & (cc == c)).sum(), (~p & (y == 1) & (cc == c)).sum()] for c in C], float)
f1 = lambda k: 2 * k[:, 0] / (2 * k[:, 0] + k[:, 1] + k[:, 2]); iou = lambda k: k[:, 0] / k.sum(1); cov = lambda k: (k[:, 0] + k[:, 1]) / (k[:, 0] + k[:, 2]) - 1
def nested(s, G):
    """threshold with the largest mean F1 in the other cities"""
    K = np.stack([conf(s, t) for t in G]); F = np.stack([f1(k) for k in K]); r = np.zeros((len(C), 3)); ts = []
    for i in range(len(C)): j = int(np.argmax(np.delete(F, i, 1).mean(1))); r[i] = K[j, i]; ts.append(G[j])
    return r, ts
R = {}
def rep(nm, k, s=None, ts=None):
    R[nm] = dict(f1=f1(k).tolist(), iou=iou(k).tolist(), cover=cov(k).tolist(), prec=(k[:, 0] / (k[:, 0] + k[:, 1])).tolist(), rec=(k[:, 0] / (k[:, 0] + k[:, 2])).tolist()); a = [roc_auc_score(y[cc == c], s[cc == c]) for c in C] if s is not None else [np.nan]; R[nm]['auc'] = [float(x) for x in a]
    print(f"{nm:46s} F1 {100 * f1(k).mean():5.1f} IoU {100 * iou(k).mean():5.1f} precision {100 * np.mean(R[nm]['prec']):5.1f} recall {100 * np.mean(R[nm]['rec']):5.1f} AUC {100 * np.mean(a):5.1f} | canopy area bias: median {100 * np.median(cov(k)):6.1f} %, mean abs {100 * np.abs(cov(k)).mean():5.1f} %" + (f' | t {min(ts):.2f}-{max(ts):.2f}' if ts else ''), flush=True)
raw, reg = T.raw0.values.astype(np.float32), T.v0.values.astype(np.float32); G = np.linspace(.05, .95, 46)
for nm, s in (('CHM v2 as released', raw), ('CHM v2 co-registered', reg)):
    for t in (1, 2, 3): rep(f'{nm}, >= {t} m', conf(s, t), s)
TH = json.load(open('work/fusion/threshold56c.json'))['t']; rep('model of the positions, its threshold', conf(T.p_model.values, TH), T.p_model.values); k, ts = nested(T.p_model.values, G); rep('model of the positions, threshold for canopy', k, T.p_model.values, ts); S = {}
for nm, ks, mk in (('additive, ten inputs + map value, ALS labels', T10 + ['v0'], add), ('boosted trees, map and its context only', MAP, gb), ('boosted trees, map context + Sentinel', CTX, gb)):
    t0 = time.time(); s = loco(ks, mk); S[nm] = s; k, ts = nested(s, G); rep(nm, k, s, ts); print('   ', f'{time.time() - t0:.0f} s', flush=True)
json.dump(dict(cities=C.tolist(), results=R), open(f'{DST}/t2_result.json', 'w')); pd.DataFrame(S).to_pickle(f'{DST}/t2_scores_result.pkl')
b = 'CHM v2 co-registered, >= 2 m'
for nm in R:
    if nm != b: d = np.array(R[nm]['f1']) - np.array(R[b]['f1']); print(f'{nm:46s} F1 better than the co-registered map in {(d > 0).sum():2d} of {len(C)} cities, mean difference {100 * d.mean():5.1f}')
print(pd.DataFrame({nm: np.round(100 * np.array(R[nm]['f1']), 1) for nm in R}, index=C).T.to_string())
