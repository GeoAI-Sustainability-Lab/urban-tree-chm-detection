# -*- coding: utf-8 -*-
"""Stage 5: Sentinel-2 NDVI of the tree corridor per acquisition block and the block-level model.
Inputs: s2_blocks/<city>_scenes.csv (scene mean NDVI over corridor pixels, from s2_block_leaf.py).
Per block (>= 3,000 trees): monthly climatology 2019-2022 = 75th percentile of scene means per month (months with >= 2
scenes, others linearly interpolated, scenes with >= 60 % valid corridor pixels); NDVI ratio r = (NDVI_t - min)/(max - min)
using the acquisition month of the acquisition year when observed, otherwise the climatology; seasonal amplitude
A = (max - min)/max. Block model: OLS of logit(v2 omission of trees >= 8 m) on A(1 - r), solar elevation, sunward-flag
share, mean H/W and acquisition year, city-cluster-robust SE; linear mixed model with a city random intercept;
leave-one-city-out prediction.
Without the scene files the Sentinel-2 block statistics are read from outputs/stage05_phenology_v36.json (see the code).
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import statsmodels.formula.api as smf

log('stage 5  Sentinel-2 block model')
# NDVI statistics per block, recomputed from the scene files
leafrows = []
for f in sorted(glob.glob(os.path.join(DATA, 's2_blocks', '*_scenes.csv'))):
    S = pd.read_csv(f)
    if not len(S): continue
    S['date'] = pd.to_datetime(S.date); S['m'] = S.date.dt.month; S['y'] = S.date.dt.year; S = S[S.valid_frac >= 0.6]
    for (c, b), g in S.groupby(['city', 'block']):
        if len(g) < 12: continue
        yr, mo = int(b[:4]), int(b[5:7]); grp = g[g.y.between(2019, 2022)].groupby('m').ndvi
        clim = grp.quantile(0.75).where(grp.size() >= 2).reindex(range(1, 13)).interpolate(limit_direction='both')
        if clim.isna().all(): continue
        mx, mn = clim.max(), clim.min(); om = (g.y == yr) & (g.m == mo)
        obs = g[om].ndvi.quantile(0.75) if om.sum() else np.nan
        r_obs = (obs - mn) / max(mx - mn, 1e-3) if np.isfinite(obs) else np.nan
        leafrows.append(dict(city=c, blk=b, n_scenes=int(len(g)), ndvi_max=mx, ndvi_min=mn, A=(mx - mn) / mx,
                             r_clim=(clim[mo] - mn) / max(mx - mn, 1e-3), r_obs=r_obs, n_obs=int(om.sum()),
                             month_max=int(clim.idxmax()), month_min=int(clim.idxmin())))
if not leafrows:
    # v37: the scene files of s2_block_leaf.py are not in this workspace. The Sentinel-2 quantities of every block (r, A, r source,
    # scene count) do not depend on the per-tree tables, so they are taken from the frozen copy of the v36 fact S5.blocks
    # (outputs/stage05_phenology_v36.json, written by verify/freeze_stage05.py); the block covariates below are recomputed.
    PH = json.load(open(os.path.join(MS, 'outputs', 'stage05_phenology_v36.json'), encoding='utf-8'))
    for k, v in PH['blocks'].items():
        if v['r'] is None: continue
        c, b = k.split('|')
        leafrows.append(dict(city=c, blk=b, n_scenes=v['n_scenes'], A=v['A'], r_obs=v['r'] if v['r_source'] == 'observed' else np.nan,
                             r_clim=v['r'] if v['r_source'] == 'climatology' else np.nan))
    log(f"Sentinel-2 block statistics from {PH['source']} ({len(leafrows)} blocks)")
SRC5 = 's2_blocks/*_scenes.csv; canyon tables' if 'PH' not in globals() else f"{PH['source']} (Sentinel-2 r, A); canyon tables"
L = pd.DataFrame(leafrows); L['r'] = L.r_obs.fillna(L.r_clim); L['deficit'] = L.A * (1 - L.r)
rows = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    T['lh'] = leaf(T)
    for b, g in T.groupby('blk'):
        if len(g) < 3000 or b == 'NaT': continue
        g8 = g[g.height_m >= 8]
        rows.append(dict(city=c, blk=b, n=len(g), n_ge8=len(g8), om_ge8=g8.miss2.mean(), sun_el=g.sun_el.median(), shaded=g.shaded.mean(),
                         hw=g.hw.mean(), acq_year=int(b[:4]), leafoff=int(g.leafoff.iloc[0]), median_h=g.height_m.median(),
                         decid=float((g.lh == 'D').sum() / max(g.lh.isin(['D', 'E']).sum(), 1))))
B = pd.DataFrame(rows).merge(L, on=['city', 'blk'], how='left')
B['logit8'] = np.log(B.om_ge8 / (1 - B.om_ge8))
M = B.dropna(subset=['r']).copy(); cl = pd.factorize(M.city)[0]
fact('S5.blocks', {f'{r.city}|{r.blk}': dict(n=int(r.n), om_ge8=float(r.om_ge8), r=None if pd.isna(r.r) else float(r.r), A=None if pd.isna(r.A) else float(r.A),
                   deficit=None if pd.isna(r.deficit) else float(r.deficit), r_source='observed' if pd.notna(r.r_obs) else ('climatology' if pd.notna(r.r) else None),
                   n_scenes=None if pd.isna(r.n_scenes) else int(r.n_scenes), sun_el=float(r.sun_el), shaded=float(r.shaded), hw=float(r.hw), leafoff=int(r.leafoff))
                   for r in B.itertuples()},
     'per acquisition block (>= 3000 trees): v2 omission of trees >= 8 m, NDVI ratio r, seasonal amplitude A, A(1-r), block covariates', SRC5, 'B')
corr = {v: float(M[[v, 'om_ge8']].corr(method='spearman').iloc[0, 1]) for v in ['r', 'deficit', 'A', 'sun_el', 'shaded', 'hw', 'acq_year', 'leafoff', 'decid', 'median_h']}
models = {}
for name, form in [('r', 'logit8 ~ r'), ('deficit', 'logit8 ~ deficit'), ('full', 'logit8 ~ deficit + sun_el + shaded + hw + acq_year'),
                   ('calendar', 'logit8 ~ leafoff + sun_el + shaded + hw + acq_year'), ('full_h', 'logit8 ~ deficit + sun_el + shaded + hw + acq_year + median_h')]:
    m = smf.ols(form, data=M).fit(cov_type='cluster', cov_kwds={'groups': cl})
    models[name] = dict(r2=float(m.rsquared), coef={k: dict(b=float(m.params[k]), se=float(m.bse[k]), p=float(m.pvalues[k])) for k in m.params.index})
mm = smf.mixedlm('logit8 ~ deficit + sun_el + shaded + hw + acq_year', data=M, groups=M.city).fit(reml=True)
models['mixed'] = dict(coef={k: dict(b=float(mm.params[k]), se=float(mm.bse[k]), p=float(mm.pvalues[k])) for k in ['deficit', 'sun_el', 'shaded', 'hw', 'acq_year']},
                       group_var=float(mm.cov_re.iloc[0, 0]))
pred = pd.Series(index=M.index, dtype=float)
for c in M.city.unique():
    tr, te = M[M.city != c], M[M.city == c]
    m = smf.ols('logit8 ~ deficit + sun_el + shaded + hw + acq_year', data=tr).fit()
    pred[te.index] = 1 / (1 + np.exp(-m.predict(te)))
e = M.om_ge8 - pred
loco = dict(n_blocks=int(len(M)), n_cities=int(M.city.nunique()), mae=float(e.abs().mean()), r=float(np.corrcoef(M.om_ge8, pred)[0, 1]),
            mae_naive=float(np.mean([abs(M.om_ge8[i] - M.om_ge8[M.city != M.city[i]].mean()) for i in M.index])))
tok = M[M.city == 'tokyo']
fact('S5.model', dict(n_blocks_total=int(len(B)), n_blocks_s2=int(len(M)), spearman=corr, models=models, loco=loco,
                      tokyo={r.blk: dict(obs=float(r.om_ge8), pred=float(pred[i])) for i, r in tok.iterrows()}),
     'block-level OLS on logit(v2 omission >= 8 m) with city-cluster-robust SE; mixed = linear mixed model with city random intercept (REML); loco = leave-one-city-out prediction with the full model; mae_naive = mean of the other cities as prediction',
     'S5.blocks', 'B')
log(f"full R2 {models['full']['r2']:.2f} calendar {models['calendar']['r2']:.2f} LOCO MAE {loco['mae']:.3f} r {loco['r']:.2f}")
B.to_csv(os.path.join(MS, 'outputs', 'block_table.csv'), index=False); M.assign(pred_loco=pred).to_csv(os.path.join(MS, 'outputs', 'block_model.csv'), index=False)
save()
