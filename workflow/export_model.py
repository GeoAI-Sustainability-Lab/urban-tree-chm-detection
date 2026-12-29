# -*- coding: utf-8 -*-
"""Writes the coefficients of the final models (all 56 cities) as plain numbers, model.json: probability of a tree and height, each a sum of ten cubic B-splines, with the threshold and the constants of the co-registration.
Checks that apply_model.py, which reads only this file, gives the scores and heights of the fitted models."""
import sys, os, json, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from design56c import *; from height56c import HeightV; import coreg_apply as ca
OUTJ = 'work/tables/model.json'
def spl(m, coef, scale=1.0):
    """f_k(x) = sum_j c_j B_j(x) + offset, x limited to the range of the knots"""
    T_ = {}
    for t, a, b in zip(m.terms, m.cut[:-1], m.cut[1:]): q = m.sp[t].bsplines_[0]; c = coef[a:b] / m.sd[a:b] * scale; T_[t] = dict(knots=[float(x) for x in q.t], coefficients=[float(x) for x in c], offset=float(-(c * m.mu[a:b]).sum()), median=m.med[t]); assert q.k == 3 and len(q.t) == len(c) + 4
    return T_
if __name__ == '__main__':
    Q = pickle.load(open(f'{OUT}/fusion56c.pkl', 'rb')); F, H = Q['model'], Q['height']; K = ca.constants(pd.read_pickle(f'{OUT}/estimates.pkl')); r = lambda v: [round(float(x), 3) for x in v]
    J = dict(description='Fusion of CHM v2 with annual NDVI and building cover: log-odds of a tree = intercept + sum of f_k(x_k); height (m) = intercept + sum of g_k(x_k). Each function is a cubic B-spline, constant outside the range of its knots. Missing inputs take the median.', training=dict(cities=int(pd.read_pickle(f'{OUT}/summary56c.pkl').shape[0]), height_cities=16),
             inputs=dict(m5='largest map height within 5 x 5 pixels (m)', m9='largest map height within 9 x 9 pixels (m)', c10='share of pixels with a map height of at least 2 m in a square of 10 m', c30='the same in 30 m', p90='90th percentile of annual NDVI', p50='median of annual NDVI', p10='10th percentile of annual NDVI', p50m='mean of the annual median NDVI over 30 m', b10='share of building footprints in a square of 12 m', b30='the same in 30 m'),
             tree=dict(threshold=float(Q['t']), intercept=float(F.lr.intercept_[0]), terms=spl(F, F.lr.coef_[0])), height=dict(intercept=float(H.mu_h - H.k * H.mu_u + H.k * H.rg.intercept_), terms=spl(H, H.rg.coef_, H.k)),
             coregistration=dict(note='offset of each estimate relative to laser scanning, metres to the east and towards the pole; the map is read at the position moved by the displacement of its image date, the composite at the position moved by its own offset', ndvi=r(K['ndvi90']), buildings=r(K['bld']), composite=r(K['composite']), agreement_m=8.0, minimum_windows=3))
    json.dump(J, open(OUTJ, 'w'), indent=1); import apply_model as am; M = am.load(OUTJ); T = pd.read_pickle(f'{OUT}/table56c.pkl'); p, h = am.tree_probability(M, T), am.tree_height(M, T); print('largest difference of the probability', float(np.nanmax(np.abs(p - T.score_all.values))), 'of the height', float(np.nanmax(np.abs(h - H.height(T)))), os.path.getsize(OUTJ), 'bytes')
