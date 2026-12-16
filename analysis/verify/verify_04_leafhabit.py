# -*- coding: utf-8 -*-
"""Stage 4: imagery season by leaf habit.
(a) pooled logistic model over all cities with city fixed effects: miss2 ~ logH + leafoff * D + sunward + H/W + log(1+d)
    on trees of class D or E (leafhabit.classify); cluster-robust SE with city-specific 250-m cells.
(b) within each city that has >= 1,500 trees in both leaf-off and other blocks: the same model without city effects,
    separately for D and E trees (>= 300 trees per season and class), and with the interaction.
(c) look-up of v2 omission by season x leaf habit x sunward flag x height class: tree-weighted and city-equal-weighted."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import statsmodels.formula.api as smf

log('stage 4  leaf habit x season')
parts = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    T['lh'] = leaf(T)
    parts.append(T[['city', 'height_m', 'logH', 'hc', 'leafoff', 'lh', 'shaded', 'hw', 'lbd', 'cell250', 'miss2', 'blk']])
A = pd.concat(parts, ignore_index=True)
A['cl'] = A.city + '_' + A.cell250.astype(str)
P = A[A.lh.isin(['D', 'E'])].copy(); P['D'] = (P.lh == 'D').astype(int)
m = smf.logit('miss2 ~ logH + leafoff * D + shaded + hw + lbd + C(city)', data=P).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': pd.factorize(P.cl)[0]})
ci = np.exp(m.conf_int()); b = m.params; V = m.cov_params()
se_d = float(np.sqrt(V.loc['leafoff', 'leafoff'] + V.loc['leafoff:D', 'leafoff:D'] + 2 * V.loc['leafoff', 'leafoff:D']))
pooled = dict(n=int(len(P)), n_cities=int(P.city.nunique()), n_leafoff=int(P.leafoff.sum()),
              OR_leafoff_E=dict(OR=float(np.exp(b.leafoff)), lo=float(ci.loc['leafoff', 0]), hi=float(ci.loc['leafoff', 1])),
              OR_leafoff_D=dict(OR=float(np.exp(b.leafoff + b['leafoff:D'])), lo=float(np.exp(b.leafoff + b['leafoff:D'] - 1.96 * se_d)), hi=float(np.exp(b.leafoff + b['leafoff:D'] + 1.96 * se_d))),
              OR_interaction=dict(OR=float(np.exp(b['leafoff:D'])), lo=float(ci.loc['leafoff:D', 0]), hi=float(ci.loc['leafoff:D', 1]), p=float(m.pvalues['leafoff:D'])),
              OR_D_leafon=dict(OR=float(np.exp(b.D)), lo=float(ci.loc['D', 0]), hi=float(ci.loc['D', 1])),
              share_S=float((A.lh == 'S').mean()), share_U=float((A.lh == 'U').mean()))
fact('S4.pooled', pooled, 'pooled logistic model with city fixed effects on D and E trees; OR_leafoff_E = leaf-off OR for evergreen trees, OR_leafoff_D = for deciduous trees (delta-method CI), OR_interaction = ratio of the two; cluster-robust CI (city x 250-m cell)',
     'all canyon tables; leafhabit.classify', 'B')
log(f"pooled: E {pooled['OR_leafoff_E']['OR']:.2f} D {pooled['OR_leafoff_D']['OR']:.2f} int {pooled['OR_interaction']['OR']:.2f}")
wc = {}
for c, g in A.groupby('city'):
    if g.leafoff.nunique() < 2 or g.leafoff.value_counts().min() < 1500: continue
    r = {}
    for k in ('D', 'E'):
        s = g[g.lh == k]
        if s.leafoff.value_counts().reindex([0, 1]).fillna(0).min() < 300: continue
        mm = smf.logit('miss2 ~ logH + leafoff + shaded + hw + lbd', data=s).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': s.cell250.values})
        cc = np.exp(mm.conf_int().loc['leafoff'])
        r[k] = dict(OR=float(np.exp(mm.params.leafoff)), lo=float(cc[0]), hi=float(cc[1]), n_off=int(s.leafoff.sum()), n_on=int((s.leafoff == 0).sum()),
                    om_ge8_on=float(s.miss2[(s.leafoff == 0) & (s.height_m >= 8)].mean()), om_ge8_off=float(s.miss2[(s.leafoff == 1) & (s.height_m >= 8)].mean()))
    s = g[g.lh.isin(['D', 'E'])].assign(D=lambda x: (x.lh == 'D').astype(int))
    if s.D.nunique() == 2 and s.groupby(['leafoff', 'D']).size().min() >= 300:
        mi = smf.logit('miss2 ~ logH + leafoff * D + shaded + hw + lbd', data=s).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': s.cell250.values})
        ci2 = np.exp(mi.conf_int().loc['leafoff:D'])
        r['interaction'] = dict(OR=float(np.exp(mi.params['leafoff:D'])), lo=float(ci2[0]), hi=float(ci2[1]), p=float(mi.pvalues['leafoff:D']))
    wc[c] = r
    log(f'{c}: ' + ', '.join(f"{k} {v['OR']:.2f}" for k, v in r.items()))
fact('S4.within_city', wc, 'per city with both seasons: leaf-off OR for deciduous (D) and evergreen (E) trees, models fitted separately (cluster-robust CI), and the leafoff x D interaction OR from a joint model; om_ge8_* = v2 omission of trees >= 8 m by season',
     'all canyon tables; leafhabit.classify', 'B')
# look-up
A['season'] = np.where(A.leafoff == 1, 'leaf-off', 'leaf-on'); A['shade'] = np.where(A.shaded == 1, 'sunward', 'none')
L = A[A.lh.isin(['D', 'E'])]
lk = {}
for key, g in L.groupby(['season', 'lh', 'shade', 'hc'], observed=True):
    pc = g.groupby('city').miss2.agg(['mean', 'size'])
    pc = pc[pc['size'] >= 30]
    lk['|'.join(map(str, key))] = dict(n=int(len(g)), n_cities=int(g.city.nunique()), om_v2=float(g.miss2.mean()),
                                       om_v2_cityeq=float(pc['mean'].mean()) if len(pc) else None, n_cities_ge30=int(len(pc)))
fact('S4.lookup', lk, 'v2 omission by season (calendar rule) | leaf habit (D/E) | sunward flag | inventory height class; om_v2 = tree-weighted, om_v2_cityeq = mean over cities with >= 30 trees in the cell',
     'all canyon tables', 'B')
save()
