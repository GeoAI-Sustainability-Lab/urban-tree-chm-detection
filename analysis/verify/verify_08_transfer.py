# -*- coding: utf-8 -*-
"""Stage 8: omission model conditioned on inventory attributes, evaluated leave-one-city-out (LOCO), and comparison with
local validation samples.
Model: histogram gradient boosting classifier (250 iterations, learning rate 0.08, 31 leaves, random_state 0) of v2 omission on
log inventory height, leaf habit (D, E, S, U coded 0-3), calendar leaf-off flag, solar elevation, acquisition year, sunward flag,
H/W and log(1 + d_bld); up to 150,000 trees per city (random_state 0).
Local validation: n registered trees drawn at random from the held-out city (40 draws, seed 20261020); estimators of the city
omission rate of trees >= 8 m: (i) sample proportion, (ii) LOCO probabilities with intercept-only logistic recalibration
(calibration-in-the-large), shift shrunk by n/(n + 50), (iii) the same without shrinkage. Strata = inventory height class x
sunward flag x leaf habit (>= 200 trees); cells = 1-km grid cells with >= 100 trees >= 8 m. Horvitz-Thompson count of trees
>= 8 m from detected trees weighted by 1/(1 - p), p capped at 0.95."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 20261020
log('stage 8  transfer and local validation')
parts = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    if len(T) > 150000: T = T.sample(150000, random_state=0)
    T['lh'] = leaf(T); parts.append(T)
D = pd.concat(parts, ignore_index=True)
D['lhc'] = D.lh.map({'D': 0, 'E': 1, 'S': 2, 'U': 3}); D['acq_year'] = D.acq_year.fillna(2019)
D['cell1k'] = D.city + '_' + (np.floor(D.x / 1000).astype(int)).astype(str) + '_' + (np.floor(D.y / 1000).astype(int)).astype(str)
X = ['logH', 'lhc', 'leafoff', 'sun_el', 'acq_year', 'shaded', 'hw', 'lbd']
cache = os.path.join(MS, 'outputs', 'loco_pred_v6.npy')
if os.path.exists(cache) and len(np.load(cache)) == len(D):
    pred = np.load(cache); log('LOCO predictions from cache')
else:
    pred = np.zeros(len(D))
    for c in sorted(D.city.unique()):
        tr = (D.city != c).values
        gb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31, random_state=0, categorical_features=[1])
        pred[~tr] = gb.fit(D.loc[tr, X], D.loc[tr, 'miss2']).predict_proba(D.loc[~tr, X])[:, 1]
        log(f'LOCO {c} done')
    np.save(cache, pred)
D['p'] = pred
rows = {}
for c, t in D.groupby('city'):
    m8, m12 = t.height_m >= 8, t.height_m >= 12
    rows[c] = dict(n=int(len(t)), auc=float(roc_auc_score(t.miss2, t.p)), obs_all=float(t.miss2.mean()), pred_all=float(t.p.mean()),
                   obs_ge8=float(t.miss2[m8].mean()), pred_ge8=float(t.p[m8].mean()), obs_ge12=float(t.miss2[m12].mean()), pred_ge12=float(t.p[m12].mean()))
L = pd.DataFrame(rows).T.astype(float)
rng = np.random.default_rng(SEED)
def boot_r(a, b, B=2000):
    a, b = np.asarray(a), np.asarray(b); rr = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a)); rr.append(np.corrcoef(a[i], b[i])[0, 1])
    return [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
summ = {}
for k in ('all', 'ge8', 'ge12'):
    e = L[f'obs_{k}'] - L[f'pred_{k}']
    summ[k] = dict(mae=float(e.abs().mean()), r=float(np.corrcoef(L[f'obs_{k}'], L[f'pred_{k}'])[0, 1]), r_ci=boot_r(L[f'obs_{k}'], L[f'pred_{k}']), bias=float(e.mean()))
hb = LogisticRegression(max_iter=300).fit(D[['logH']], D.miss2)
summ['auc_median'] = float(L.auc.median()); summ['auc_height_only_pooled'] = float(roc_auc_score(D.miss2, hb.predict_proba(D[['logH']])[:, 1]))
fact('S8.loco', dict(per_city=rows, summary=summ), 'LOCO prediction of city omission rates; r_ci = percentile bootstrap over cities (2000 resamples, seed 20261020); auc = within-city AUC of the LOCO probabilities; auc_height_only_pooled = pooled logistic regression on log height',
     'canyon tables; leafhabit.classify', 'C', note='GBM deterministic given random_state 0; bootstrap seeded')
log(f"LOCO ge8 MAE {summ['ge8']['mae']:.3f} r {summ['ge8']['r']:.2f}")
# local validation
def recal(p, s): o = p / (1 - p) * np.exp(s); return o / (1 + o)
res = []; strat = []; cells = []
for c, g in D.groupby('city'):
    g = g[g.height_m >= 8].copy(); g['stratum'] = g.hc.astype(str) + '|' + g.shaded.astype(str) + '|' + g.lh
    res.append(dict(city=c, n=0, err_model=abs(g.p.mean() - g.miss2.mean())))
    for n in [50, 100, 200, 500, 1000]:
        el, es, ef, se = [], [], [], []
        for rep in range(40):
            idx = rng.choice(len(g), min(n, len(g) // 2), replace=False); mk = np.zeros(len(g), bool); mk[idx] = True
            s, r = g[mk], g[~mk]; ps = s.miss2.mean()
            el.append(abs(ps - r.miss2.mean())); se.append(np.sqrt(ps * (1 - ps) / len(s)))
            oo = (s.miss2.sum() + 1) / (len(s) - s.miss2.sum() + 1); op = (s.p.sum() + 1) / (len(s) - s.p.sum() + 1); sh = np.log(oo / op)
            es.append(abs(recal(r.p.values, sh * len(s) / (len(s) + 50)).mean() - r.miss2.mean()))
            pr = recal(r.p.values, sh); ef.append(abs(pr.mean() - r.miss2.mean()))
            if n == 200 and rep < 10:
                rr = r.assign(pr=pr); ss = s.groupby('stratum').miss2.agg(['mean', 'size'])
                for st, q in rr.groupby('stratum'):
                    if len(q) < 200: continue
                    loc = ss['mean'].get(st, np.nan) if ss['size'].get(st, 0) >= 20 else ps
                    strat.append(dict(city=c, rep=rep, stratum=st, n=len(q), obs=q.miss2.mean(), local=loc, model=q.p.mean(), recal=q.pr.mean()))
                for cl_, q in rr.groupby('cell1k'):
                    if len(q) < 100: continue
                    cells.append(dict(city=c, rep=rep, cell=cl_, n=len(q), obs=q.miss2.mean(), local=ps, model=q.p.mean(), recal=q.pr.mean()))
        res.append(dict(city=c, n=n, err_local=np.mean(el), se_binom=np.mean(se), err_shrunk=np.mean(es), err_full=np.mean(ef)))
R = pd.DataFrame(res)
tab = {}
for n, g in R.groupby('n'):
    tab[int(n)] = {k: dict(median=float(g[k].median()), max=float(g[k].max())) for k in ['err_model', 'err_local', 'se_binom', 'err_shrunk', 'err_full'] if g[k].notna().any()}
ST = pd.DataFrame(strat); CE = pd.DataFrame(cells)
w = ST.n
stv = dict(n_strata=int(ST.groupby(['city', 'stratum']).ngroups), n_cities=int(ST.city.nunique()),
           mae_local=float(np.average((ST.obs - ST.local).abs(), weights=w)), mae_model=float(np.average((ST.obs - ST.model).abs(), weights=w)),
           mae_recal=float(np.average((ST.obs - ST.recal).abs(), weights=w)))
rw = {}
for c, g in CE.groupby('city'):
    q = g.groupby('cell').agg(obs=('obs', 'mean'), m=('recal', 'mean'))
    if len(q) >= 8: rw[c] = dict(cells=int(len(q)), r=float(np.corrcoef(q.obs, q.m)[0, 1]))
cev = dict(n_cells=int(CE.groupby(['city', 'cell']).ngroups), mae_local=float((CE.obs - CE.local).abs().mean()), mae_model=float((CE.obs - CE.model).abs().mean()),
           mae_recal=float((CE.obs - CE.recal).abs().mean()), r_recal=float(np.corrcoef(CE.obs, CE.recal)[0, 1]),
           within_city=rw, within_median=float(np.median([v['r'] for v in rw.values()])))
fact('S8.local', dict(table=tab, strata=stv, cells=cev, draws=40, seed=SEED),
     'absolute error of the city omission rate of trees >= 8 m (median and maximum over cities, mean over 40 draws per city) by estimator and local sample size; strata and 1-km cells evaluated with n = 200 (first 10 draws), local = sample proportion of the stratum (>= 20 sampled trees) or of the city',
     'S8 data', 'C', note='Monte Carlo means over 40 seeded draws')
ht = {}
for c, g in D.groupby('city'):
    g = g[g.height_m >= 8]; p = np.clip(g.p.values, 0, 0.95); det = (g.miss2 == 0).values
    ht[c] = dict(true=int(len(g)), detected=int(det.sum()), corrected=float((1 / (1 - p[det])).sum()))
H = pd.DataFrame(ht).T.astype(float); H['dr'] = H.detected / H.true; H['cr'] = H.corrected / H.true
fact('S8.ht', dict(per_city=ht, mean_abs_dev=dict(detected=float((H.dr - 1).abs().mean()), corrected=float((H.cr - 1).abs().mean())),
                   range_detected=[float(H.dr.min()), float(H.dr.max())], range_corrected=[float(H.cr.min()), float(H.cr.max())],
                   n_further=int(((H.cr - 1).abs() > (H.dr - 1).abs()).sum()), further=sorted(H.index[(H.cr - 1).abs() > (H.dr - 1).abs()])),
     'Horvitz-Thompson count of trees >= 8 m with LOCO probabilities (p <= 0.95); ratios to the registered count', 'S8 data', 'B')
pd.DataFrame(rows).T.to_csv(os.path.join(MS, 'outputs', 'loco_city.csv')); R.to_csv(os.path.join(MS, 'outputs', 'local_validation.csv'), index=False)
CE.to_csv(os.path.join(MS, 'outputs', 'cell_eval.csv'), index=False)
save()
