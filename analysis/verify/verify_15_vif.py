# -*- coding: utf-8 -*-
"""Stage 15  Collinearity diagnostic for the regression models of section 2.6 (fact S15.vif, class A).

Variance inflation factors (VIF) of the covariates, computed on the design matrix with an intercept
(statsmodels variance_inflation_factor), for
  shadow model (per city, stage 2):        logH, shaded, shaded_anti, hw, lbd
  pooled leaf-habit model (stage 4):       logH, leafoff, D, shaded, hw, lbd   (deciduous and evergreen trees; the
                                           leafoff x D interaction and city fixed effects are left out, because an
                                           interaction is collinear with its main effects by construction)
Cities with fewer than 5,000 trees are skipped, as in stage 2. Deterministic (no sampling below 300,000 trees;
above that a fixed-seed sample of 300,000)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
from leafhabit import classify
from statsmodels.stats.outliers_influence import variance_inflation_factor

SEED = 20261029; NMAX = 300000
def vif(df, cols):
    X = df[cols].astype(float).dropna()
    X = X.loc[:, X.std() > 0]
    M = np.c_[np.ones(len(X)), X.values]
    return {c: float(variance_inflation_factor(M, i + 1)) for i, c in enumerate(X.columns)}, int(len(X))

SHADOW = ['logH', 'shaded', 'shaded_anti', 'hw', 'lbd']
POOLED = ['logH', 'leafoff', 'D', 'shaded', 'hw', 'lbd']
per = {}; parts = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    S = T.sample(NMAX, random_state=SEED) if len(T) > NMAX else T
    v, n_ = vif(S, SHADOW)
    per[c] = dict(n=n_, vif=v, max=max(v.values()), argmax=max(v, key=v.get))
    lh = T.species.map(classify); P = T[lh.isin(['D', 'E'])].copy(); P['D'] = (lh[lh.isin(['D', 'E'])] == 'D').astype(int)
    parts.append(P[POOLED + ['city']])
    log(f"{c}: max VIF {per[c]['max']:.2f} ({per[c]['argmax']})")
A = pd.concat(parts, ignore_index=True)
A = A.sample(NMAX, random_state=SEED) if len(A) > NMAX else A
pv, pn = vif(A, POOLED)
mx = [per[c]['max'] for c in per]
summ = dict(n_cities=len(per), shadow_max_vif_median=float(np.median(mx)), shadow_max_vif_max=float(np.max(mx)),
            shadow_max_vif_argmax=max(per, key=lambda c: per[c]['max']), shadow_max_vif_feature=per[max(per, key=lambda c: per[c]['max'])]['argmax'],
            pooled_n=pn, pooled_vif=pv, pooled_max_vif=float(max(pv.values())))
fact('S15.vif', dict(summary=summ, per_city=per),
     'Variance inflation factors of the covariates of the per-city shadow model and of the pooled leaf-habit model (main effects only), design matrix with intercept.',
     'city tables via vlib.load; leafhabit.classify', 'A', note=f'<= {NMAX} trees per computation (fixed seed {SEED})')
save(); log(str(summ))
