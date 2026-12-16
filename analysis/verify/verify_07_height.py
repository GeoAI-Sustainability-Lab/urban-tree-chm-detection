# -*- coding: utf-8 -*-
"""Stage 7: height error of detected trees (CHM max 5x5 m >= 2 m) against inventory height.
Per city (all cities; slope statistics on numeric-height cities only): mean bias (CHM - inventory), MAE, RMSE, Pearson r,
OLS slope of CHM on inventory height and the reciprocal of the OLS slope of inventory on CHM (errors-in-variables bracket),
bias by inventory height class; pooled bias indexed by CHM height class; leave-one-city-out gradient boosting correction and
local linear recalibration on n = 200 randomly drawn trees (40 draws, seed 20261020)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 20261020
log('stage 7  height error')
parts = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    if len(T) > 120000: T = T.sample(120000, random_state=0)
    T['htype'] = META[c][2]; parts.append(T)
D = pd.concat(parts, ignore_index=True)
D['det1'] = D.v1 >= 2; D['det2'] = D.v2 >= 2; D['b1'] = D.v1 - D.height_m; D['b2'] = D.v2 - D.height_m
res = {}
for c, g in D.groupby('city'):
    r = dict(htype=g.htype.iloc[0], n=int(len(g)))
    for v in ('1', '2'):
        d = g[g[f'det{v}']]; b = d[f'b{v}']
        r[f'v{v}'] = dict(n_det=int(len(d)), bias=float(b.mean()), mae=float(b.abs().mean()), rmse=float(np.sqrt((b ** 2).mean())),
                          r=float(d[[f'v{v}', 'height_m']].corr().iloc[0, 1]), slope=float(np.polyfit(d.height_m, d[f'v{v}'], 1)[0]),
                          slope_upper=float(1 / np.polyfit(d[f'v{v}'], d.height_m, 1)[0]))
        r[f'v{v}']['by_class'] = {lab: (float(b[d.hc == lab].mean()) if (d.hc == lab).sum() >= 100 else None) for lab in HC_LAB}
    res[c] = r
num = {c: r for c, r in res.items() if r['htype'] == 'm'}
S = pd.DataFrame({c: dict(b1=r['v1']['bias'], b2=r['v2']['bias'], s2=r['v2']['slope'], su=r['v2']['slope_upper'], r2=r['v2']['r'], rmse=r['v2']['rmse'],
                          b2040=r['v2']['by_class']['20-40'], b812=r['v2']['by_class']['8-12'], b14=r['v2']['by_class']['1-4']) for c, r in num.items()}).T.astype(float)
summ = dict(n_numeric=int(len(S)), bias_v1_mean=float(S.b1.mean()), bias_v2_mean=float(S.b2.mean()), slope_v2_median=float(S.s2.median()),
            slope_v2_min=float(S.s2.min()), slope_v2_max=float(S.s2.max()), slope_upper_median=float(S.su.median()), slope_upper_min=float(S.su.min()),
            slope_upper_max=float(S.su.max()), r_v2_median=float(S.r2.median()), rmse_v2_min=float(S.rmse.min()), rmse_v2_max=float(S.rmse.max()),
            bias_20_40=dict(min=float(S.b2040.min()), max=float(S.b2040.max())), bias_8_12=dict(min=float(S.b812.min()), max=float(S.b812.max())),
            bias_1_4=dict(min=float(S.b14.min()), max=float(S.b14.max())))
fact('S7.city', res, 'height error of detected trees per city and CHM version: bias = mean(CHM - inventory), MAE, RMSE, r, slope = OLS of CHM on inventory, slope_upper = 1 / OLS slope of inventory on CHM; by_class = bias by inventory height class (>= 100 trees)', 'canyon tables (cities > 120,000 trees subsampled, random_state 0)', 'B')
fact('S7.summary', summ, 'summaries over numeric-height cities', 'S7.city', 'B')
# CHM-indexed bias (numeric-height cities, detected v2)
d = D[(D.htype == 'm') & D.det2].copy()
d['season'] = np.where(d.leafoff == 1, 'leaf-off', 'leaf-on'); d['shade'] = np.where(d.shaded == 1, 'sunward', 'none')
d['hcc'] = pd.cut(d.v2, [2, 4, 8, 12, 16, 20, 60], labels=['2-4', '4-8', '8-12', '12-16', '16-20', '20+'], right=False)
lk = {'|'.join(map(str, k)): dict(n=int(len(g)), bias=float(g.b2.mean()), inv_mean=float(g.height_m.mean()), chm_mean=float(g.v2.mean()))
      for k, g in d.groupby(['season', 'shade', 'hcc'], observed=True)}
fact('S7.lookup_chm', lk, 'pooled bias (CHM v2 - inventory) of detected trees in numeric-height cities by season | sunward flag | CHM v2 height class', 'S7 data', 'B')
# LOCO GBM and local 200-tree linear recalibration
X = ['v2', 'leafoff', 'sun_el', 'shaded', 'hw', 'lbd']
rng = np.random.default_rng(SEED); lo = {}
for c in num:
    tr, te = d.city != c, d.city == c; t = d[te]
    gb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(d.loc[tr, X], d.loc[tr, 'b2'])
    corr = t.b2 - gb.predict(t[X])
    loc_b, loc_r = [], []
    for k in range(40):
        idx = rng.choice(len(t), 200, replace=False); mk = np.zeros(len(t), bool); mk[idx] = True
        bb = np.polyfit(t.v2.values[mk], t.height_m.values[mk], 1); e = np.polyval(bb, t.v2.values[~mk]) - t.height_m.values[~mk]
        loc_b.append(e.mean()); loc_r.append(np.sqrt((e ** 2).mean()))
    lo[c] = dict(bias_raw=float(t.b2.mean()), rmse_raw=float(np.sqrt((t.b2 ** 2).mean())), bias_loco=float(corr.mean()), rmse_loco=float(np.sqrt((corr ** 2).mean())),
                 bias_local200=float(np.mean(loc_b)), absbias_local200=float(np.mean(np.abs(loc_b))), rmse_local200=float(np.mean(loc_r)))
LO = pd.DataFrame(lo).T
fact('S7.correction', dict(per_city=lo, mean_abs_bias=dict(raw=float(LO.bias_raw.abs().mean()), loco=float(LO.bias_loco.abs().mean()), local200=float(LO.absbias_local200.mean())),
                          mean_rmse=dict(raw=float(LO.rmse_raw.mean()), loco=float(LO.rmse_loco.mean()), local200=float(LO.rmse_local200.mean())), seed=SEED, draws=40),
     'height correction of detected trees: LOCO gradient boosting on v2, leaf-off flag, solar elevation, sunward flag, H/W, distance (random_state 0); local linear recalibration of inventory height on CHM with 200 random trees, evaluated on the remaining trees, mean over 40 draws',
     'S7 data', 'C', note='local recalibration is a Monte Carlo mean over 40 draws; GBM deterministic given random_state')
log(f"bias v1 {summ['bias_v1_mean']:.2f} v2 {summ['bias_v2_mean']:.2f} slope {summ['slope_v2_median']:.2f}; rmse raw {LO.rmse_raw.mean():.2f} loco {LO.rmse_loco.mean():.2f} local {LO.rmse_local200.mean():.2f}")
save()
