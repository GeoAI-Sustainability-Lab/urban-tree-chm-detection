# -*- coding: utf-8 -*-
"""Stage 2: sunward building flag and anti-solar negative-control flag, per city and CHM version.
Model: logit P(omission) = b0 + b1 log(H) + b2 sunward + b3 antisolar + b4 H/W + b5 log(1 + d_bld); cluster-robust
standard errors with 250-m grid cells as clusters. Estimated when >= 100 trees carry the sunward flag."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import statsmodels.formula.api as smf

log('stage 2  shadow and negative control')
res = {}
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    r = dict(n=len(T), n_sun=int(T.shaded.sum()), n_anti=int(T.shaded_anti.sum()), share_sun=float(T.shaded.mean()),
             share_anti=float(T.shaded_anti.mean()))
    none = (T.shaded == 0) & (T.shaded_anti == 0)
    for v in ('1', '2'):
        y = T[f'miss{v}']
        r[f'om_v{v}_none'] = float(y[none].mean()); r[f'om_v{v}_sun'] = float(y[T.shaded == 1].mean()) if r['n_sun'] else None
        r[f'om_v{v}_anti'] = float(y[T.shaded_anti == 1].mean()) if r['n_anti'] else None
        if r['n_sun'] >= 100:
            T['y'] = y
            m = smf.logit('y ~ logH + shaded + shaded_anti + hw + lbd', data=T).fit(disp=0, cov_type='cluster', cov_kwds={'groups': T.cell250.values})
            ci = np.exp(m.conf_int())
            r[f'v{v}'] = dict(OR=float(np.exp(m.params.shaded)), lo=float(ci.loc['shaded', 0]), hi=float(ci.loc['shaded', 1]), p=float(m.pvalues.shaded),
                              OR_anti=float(np.exp(m.params.shaded_anti)), lo_anti=float(ci.loc['shaded_anti', 0]), hi_anti=float(ci.loc['shaded_anti', 1]),
                              p_anti=float(m.pvalues.shaded_anti), ratio=float(np.exp(m.params.shaded - m.params.shaded_anti)),
                              OR_hw=float(np.exp(m.params.hw)), n_clusters=int(T.cell250.nunique()))
            # same model with model-based SE, for the width comparison
            m0 = smf.logit('y ~ logH + shaded + shaded_anti + hw + lbd', data=T).fit(disp=0)
            ci0 = np.exp(m0.conf_int())
            r[f'v{v}']['lo_model'] = float(ci0.loc['shaded', 0]); r[f'v{v}']['hi_model'] = float(ci0.loc['shaded', 1])
    res[c] = r
    if 'v2' in r:
        log(f"{c}: sun {r['v2']['OR']:.2f} ({r['v2']['lo']:.2f}-{r['v2']['hi']:.2f}) anti {r['v2']['OR_anti']:.2f} ratio {r['v2']['ratio']:.2f}")
    else:
        log(f"{c}: n_sun {r['n_sun']} not estimated")
fact('S2.shadow', res, 'per city: share of trees with a sunward / anti-solar building flag; v2 omission with neither flag, with sunward flag, with anti-solar flag; '
     'logistic model OR for sunward (OR, lo, hi) and anti-solar (OR_anti, lo_anti, hi_anti) flags, cluster-robust 95% CI (clusters = 250-m cells); '
     'ratio = OR / OR_anti; lo_model/hi_model = model-based 95% CI of the sunward OR', 'cities/<city>_canyon.csv, trees_canyon.csv', 'B')
E = {c: r for c, r in res.items() if 'v2' in r}
dirc = sorted([c for c, r in E.items() if r['v2']['ratio'] >= 1.5 and r['v2']['lo'] > 1])
nond = sorted([c for c, r in E.items() if r['v2']['ratio'] < 1.5 and r['v2']['lo'] > 1 and r['v2']['lo_anti'] > 1])
fact('S2.groups', dict(directional=dirc, nondirectional=nond, n_estimated=len(E), not_estimated=sorted(set(res) - set(E))),
     'directional = sunward OR lower CI bound > 1 and OR/OR_anti >= 1.5; nondirectional = both flags with lower CI bound > 1 and ratio < 1.5', 'S2.shadow', 'B')
save()
