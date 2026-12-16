# -*- coding: utf-8 -*-
"""Stage 21  Where the omissions are, what the version change removed, and time since acquisition (facts S21.*, class B).

(a) S21.composition  Trees omitted by CHM v2 partitioned in a fixed order into
        lt8          inventory height below 8 m
        ge8_lodec    height >= 8 m, deciduous, imaged in a leaf-off acquisition group (calendar rule)
        ge8_sun      height >= 8 m, not in the previous class, sun-side building flag
        ge8_other    height >= 8 m, none of the above
    with the share of each class among omitted trees and among all trees, and its v2 detection rate.
(b) S21.version      v1 and v2 omission of trees >= 8 m under four conditions (clean = no sun-side flag and not a deciduous tree
    imaged leaf-off; lodec; loev = evergreen imaged leaf-off; sun = sun-side flag), per city with >= 300 trees in the condition,
    and the relative reduction 1 - omission_v2 / omission_v1; detection by height class for both versions.
(c) S21.height50     Height at which the detection rate reaches 50% and 90%: isotonic (monotone non-decreasing) regression of
    detection on inventory height per city and version, first height with a fitted rate at or above the level
    (None when the level is not reached at 40 m).
(d) S21.time         Numeric-height cities, detected trees: least squares of CHM v2 minus inventory height on acquisition year with
    city and height-class fixed effects and the leaf-off indicator, cities with at least two acquisition years of >= 3,000
    detected trees each; cluster-robust standard error (city x 250-m cell).
(e) S21.palms        Palms against other trees, cities with >= 300 palms of >= 8 m: v2 detection by height class, and the Los Angeles
    County leaf-off x deciduous interaction with and without palms."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import statsmodels.formula.api as smf
from sklearn.isotonic import IsotonicRegression
import warnings; warnings.filterwarnings('ignore')

MIN_COND = 300
PALM = (r"(?i)\b(washingtonia|syagrus|arecastrum|archontophoenix|phoenix|trachycarpus|chamaerops|butia|brahea|livistona|roystonea|howea|"
        r"chamaedorea|caryota|sabal|dypsis|chrysalidocarpus|ravenea|wodyetia|jubaea|bismarckia|cocos|areca|rhopalostylis|ptychosperma|veitchia)\b"
        r"|\bpalm\b|椰|蒲葵|海棗|檳榔|棕櫚")
log('stage 21  composition of omissions, version change, time since acquisition')
parts = []
for c in CITIES:
    T = load(c); T['lh'] = leaf(T); T['sun'] = (T.shaded == 1).astype(int)
    T['palm'] = T.species.astype(str).str.contains(PALM, regex=True)
    parts.append(T[['city', 'blk', 'height_m', 'hc', 'miss1', 'miss2', 'v2', 'leafoff', 'lh', 'sun', 'acq_year', 'cell250', 'palm', 'logH', 'shaded', 'shaded_anti', 'hw', 'lbd']])
A = pd.concat(parts, ignore_index=True)
A['lodec'] = ((A.leafoff == 1) & (A.lh == 'D')).astype(int)
A['cat'] = np.where(A.height_m < 8, 'lt8', np.where(A.lodec == 1, 'ge8_lodec', np.where(A.sun == 1, 'ge8_sun', 'ge8_other')))
CATS = ['lt8', 'ge8_lodec', 'ge8_sun', 'ge8_other']

# ---------------- (a)
def comp(g):
    om = g[g.miss2 == 1]
    return dict(n=int(len(g)), n_omitted=int(len(om)),
                share_of_omitted={k: float((om.cat == k).mean()) for k in CATS}, share_of_trees={k: float((g.cat == k).mean()) for k in CATS},
                detection={k: (float(1 - g.miss2[g.cat == k].mean()) if (g.cat == k).sum() >= 100 else None) for k in CATS})
pc = {c: comp(g) for c, g in A.groupby('city')}
S = pd.DataFrame({c: pc[c]['share_of_omitted'] for c in pc}).T
summ_a = dict(pooled=comp(A), median={k: float(S[k].median()) for k in CATS}, min={k: float(S[k].min()) for k in CATS}, max={k: float(S[k].max()) for k in CATS},
              n_cities_lt8_majority=int((S.lt8 > 0.5).sum()), n_cities=int(len(S)),
              lodec_cities={c: float(S.loc[c, 'ge8_lodec']) for c in S.index if S.loc[c, 'ge8_lodec'] >= 0.10},
              other_median_detection=float(np.median([pc[c]['detection']['ge8_other'] for c in pc if pc[c]['detection']['ge8_other'] is not None])))
fact('S21.composition', dict(per_city=pc, summary=summ_a),
     'trees omitted by CHM v2 partitioned in fixed order: height < 8 m; >= 8 m deciduous imaged leaf-off; >= 8 m with a sun-side building flag; >= 8 m none of these; '
     'share of each class among omitted trees and among all trees, and its v2 detection (>= 100 trees)', 'canyon tables; leafhabit.classify', 'B')
log(f"composition pooled {summ_a['pooled']['share_of_omitted']}  median {summ_a['median']}")

# ---------------- (b)
B = A[A.height_m >= 8]
conds = dict(clean=(B.sun == 0) & (B.lodec == 0), lodec=B.lodec == 1, loev=(B.leafoff == 1) & (B.lh == 'E'), sun=B.sun == 1)
ver = {}
for c, g in B.groupby('city'):
    r = {}
    for k, m in conds.items():
        s = g[m.loc[g.index]]
        if len(s) >= MIN_COND and s.miss1.mean() > 0:
            r[k] = dict(n=int(len(s)), om_v1=float(s.miss1.mean()), om_v2=float(s.miss2.mean()), rel_reduction=float(1 - s.miss2.mean() / s.miss1.mean()))
    ver[c] = r
def msum(k, f): v = [ver[c][k][f] for c in ver if k in ver[c]]; return dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), n=int(len(v)))
byc = {}
for lab in HC_LAB:
    d1 = []; d2 = []
    for c, g in A[A.hc == lab].groupby('city'):
        if len(g) >= 100: d1.append(1 - g.miss1.mean()); d2.append(1 - g.miss2.mean())
    byc[lab] = dict(n_cities=len(d1), det_v1=float(np.median(d1)), det_v2=float(np.median(d2)), gain_pp=float(np.median(np.array(d2) - np.array(d1)) * 100))
summ_b = {k: dict(om_v1=msum(k, 'om_v1'), om_v2=msum(k, 'om_v2'), rel_reduction=msum(k, 'rel_reduction')) for k in conds}
summ_b['by_height_class'] = byc
summ_b['n_cities_v2_worse_sun'] = [c for c in ver if 'sun' in ver[c] and ver[c]['sun']['om_v2'] > ver[c]['sun']['om_v1']]
fact('S21.version', dict(per_city=ver, summary=summ_b),
     'v1 and v2 omission of trees >= 8 m by condition (clean, lodec, loev, sun; cities with >= 300 trees in the condition), relative reduction 1 - om_v2 / om_v1; '
     'median detection by height class of both versions over cities with >= 100 trees in the class', 'canyon tables', 'B')
log('version: ' + ', '.join(f"{k} v1 {summ_b[k]['om_v1']['median']:.3f} v2 {summ_b[k]['om_v2']['median']:.3f} red {summ_b[k]['rel_reduction']['median']:.2f} (n {summ_b[k]['om_v1']['n']})" for k in conds))

# ---------------- (c)
def crossing(h, y, level):
    o = np.argsort(h); iso = IsotonicRegression(y_min=0, y_max=1, increasing=True).fit(h[o], y[o])
    grid = np.arange(1.0, 40.01, 0.1); f = iso.predict(grid); i = np.where(f >= level)[0]
    return (float(grid[i[0]]) if len(i) else None), float(f[-1])
h50 = {}
for c, g in A.groupby('city'):
    r = dict(htype=META[c][2])
    for v in (1, 2):
        y = 1 - g[f'miss{v}'].values.astype(float); h = g.height_m.values.astype(float)
        a, top = crossing(h, y, 0.5); b, _ = crossing(h, y, 0.9); r[f'h50_v{v}'] = a; r[f'h90_v{v}'] = b; r[f'max_v{v}'] = top
    h50[c] = r
H = pd.DataFrame(h50).T
num = H[H.htype == 'm']
def hs(col, D=H): s = D[col].dropna().astype(float); return dict(median=float(s.median()) if len(s) else None, min=float(s.min()) if len(s) else None, max=float(s.max()) if len(s) else None, n_reached=int(len(s)), n_not_reached=int(D[col].isna().sum()))
summ_c = dict(h50_v1=hs('h50_v1'), h50_v2=hs('h50_v2'), h90_v1=hs('h90_v1'), h90_v2=hs('h90_v2'),
              numeric=dict(h50_v1=hs('h50_v1', num), h50_v2=hs('h50_v2', num), h90_v1=hs('h90_v1', num), h90_v2=hs('h90_v2', num), n=int(len(num))),
              not_reached_50_v2=[c for c in H.index if H.loc[c, 'h50_v2'] is None or pd.isna(H.loc[c, 'h50_v2'])],
              not_reached_90_v2=[c for c in H.index if H.loc[c, 'h90_v2'] is None or pd.isna(H.loc[c, 'h90_v2'])])
fact('S21.height50', dict(per_city=h50, summary=summ_c),
     'isotonic regression of detection on inventory height per city and version; h50 / h90 = first height (0.1 m grid, 1-40 m) with a fitted detection rate >= 0.5 / 0.9, '
     'None when not reached; class-height cities have discrete heights (class midpoints)', 'canyon tables', 'B')
log(f"h50 v2 {summ_c['h50_v2']}  h90 v2 {summ_c['h90_v2']}")

# ---------------- (d)
N = A[A.city.map(lambda c: META[c][2] == 'm') & (A.miss2 == 0) & A.acq_year.notna()].copy(); N['bias'] = N.v2 - N.height_m
keep = []
for c, g in N.groupby('city'):
    vc = g.acq_year.value_counts()
    if (vc >= 3000).sum() >= 2: keep.append(c)
G = N[N.city.isin(keep)].copy(); G = G[G.groupby(['city', 'acq_year']).bias.transform('size') >= 3000]
G['yr'] = G.acq_year - 2018; G['cl'] = G.city + '_' + G.cell250.astype(str)
m = smf.ols('bias ~ yr + leafoff + C(city) + C(hc)', data=G).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(G.cl)[0]})
ci = m.conf_int().loc['yr']
tm = dict(cities=keep, n_cities=len(keep), n=int(len(G)), slope_m_per_year=float(m.params['yr']), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues['yr']),
          years={c: sorted(int(y) for y in G[G.city == c].acq_year.unique()) for c in keep},
          acq_year_all=dict(min=int(A.acq_year.min()), max=int(A.acq_year.max()), median=float(A.acq_year.median())))
fact('S21.time', tm, 'detected trees of numeric-height cities with >= 2 acquisition years of >= 3,000 detected trees: OLS of CHM v2 minus inventory height on acquisition year '
     'with city and height-class fixed effects and the leaf-off indicator, cluster-robust CI (city x 250-m cell)',
     'canyon tables', 'B')
log(f"time: slope {tm['slope_m_per_year']:.3f} m/yr ({tm['lo']:.3f}, {tm['hi']:.3f}), {len(keep)} cities {keep}, n {len(G)}")

# ---------------- (e)
pal = {}
for c, g in A.groupby('city'):
    p8 = g[(g.palm) & (g.height_m >= 8)]
    if len(p8) < 300: continue
    o8 = g[(~g.palm) & (g.height_m >= 8)]; e8 = o8[o8.lh == 'E']
    r = dict(n_palm=int(g.palm.sum()), share_palm=float(g.palm.mean()), n_palm_ge8=int(len(p8)), det_palm_ge8=float(1 - p8.miss2.mean()), det_other_ge8=float(1 - o8.miss2.mean()),
             det_evergreen_other_ge8=float(1 - e8.miss2.mean()) if len(e8) >= 100 else None, by_class={})
    for lab in HC_LAB:
        a = g[g.palm & (g.hc == lab)]; b = g[~g.palm & (g.hc == lab)]
        if len(a) >= 100 and len(b) >= 100: r['by_class'][lab] = dict(n_palm=int(len(a)), det_palm=float(1 - a.miss2.mean()), n_other=int(len(b)), det_other=float(1 - b.miss2.mean()))
    pal[c] = r
la = A[(A.city == 'lacounty') & A.lh.isin(['D', 'E'])].assign(D=lambda x: (x.lh == 'D').astype(int))
inter = {}
for lab, s in (('all', la), ('without_palms', la[~la.palm])):
    mi = smf.logit('miss2 ~ logH + leafoff * D + shaded + hw + lbd', data=s).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': s.cell250.values})
    cc = np.exp(mi.conf_int().loc['leafoff:D']); inter[lab] = dict(OR=float(np.exp(mi.params['leafoff:D'])), lo=float(cc[0]), hi=float(cc[1]), n=int(len(s)))
fact('S21.palms', dict(per_city=pal, lacounty_interaction=inter, n_cities=len(pal)),
     'palms (species field matching a list of Arecaceae genera or the word palm and its Chinese equivalents) against other trees in cities with >= 300 palms >= 8 m: '
     'v2 detection of trees >= 8 m and by height class (>= 100 trees each); Los Angeles County leaf-off x deciduous interaction OR with and without palms (model of stage 4)',
     'canyon tables', 'B')
log('palms: ' + '; '.join(f"{c} palm {v['det_palm_ge8']:.3f} other {v['det_other_ge8']:.3f} (n {v['n_palm_ge8']})" for c, v in pal.items()) + f"  LA interaction {inter}")
# ---------------- (f) deciduous against evergreen trees inside the same acquisition group
def scene(B2, label):
    Gp = []
    for (c, b), g in B2.groupby(['city', 'blk']):
        d = g[g.lh == 'D']; e = g[g.lh == 'E']
        if len(d) >= 300 and len(e) >= 300 and 0 < g.miss2.mean() < 1:
            try:
                mm = smf.logit('miss2 ~ logH + D', data=g.assign(D=(g.lh == 'D').astype(int))).fit(disp=0, maxiter=200)
                Gp.append(dict(city=c, blk=b, leafoff=int(g.leafoff.iloc[0]), n_d=int(len(d)), n_e=int(len(e)), om_d=float(d.miss2.mean()), om_e=float(e.miss2.mean()), contrast=float(mm.params['D'])))
            except Exception as ex: log(f'{label} {c} {b}: {ex}')
    GP = pd.DataFrame(Gp)
    mg = smf.ols('contrast ~ leafoff', data=GP).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(GP.city)[0]}); cg = mg.conf_int().loc['leafoff']
    both = [c for c, g in GP.groupby('city') if g.leafoff.nunique() == 2]
    within = {c: float(GP[(GP.city == c) & (GP.leafoff == 1)].contrast.mean() - GP[(GP.city == c) & (GP.leafoff == 0)].contrast.mean()) for c in both}
    return dict(n_groups=int(len(GP)), n_cities=int(GP.city.nunique()), n_leafoff_groups=int(GP.leafoff.sum()),
                ratio_of_odds=float(np.exp(mg.params['leafoff'])), lo=float(np.exp(cg[0])), hi=float(np.exp(cg[1])), p=float(mg.pvalues['leafoff']),
                ratio_ci=dict(ratio=float(np.exp(mg.params['leafoff'])), lo=float(np.exp(cg[0])), hi=float(np.exp(cg[1]))),
                median_or_leafoff=float(np.exp(GP[GP.leafoff == 1].contrast.median())), median_or_other=float(np.exp(GP[GP.leafoff == 0].contrast.median())),
                n_leafoff_groups_d_worse=int(((GP.leafoff == 1) & (GP.contrast > 0)).sum()), n_other_groups_d_worse=int(((GP.leafoff == 0) & (GP.contrast > 0)).sum()),
                n_other_groups=int((GP.leafoff == 0).sum()), cities_both_seasons=both, within_city_ratio={c: float(np.exp(v)) for c, v in within.items()},
                n_within_positive=int(sum(v > 0 for v in within.values())), groups=Gp)
base = A[(A.sun == 0) & A.lh.isin(['D', 'E'])]
sc = dict(no_palms=scene(base[~base.palm], 'no_palms'), all=scene(base, 'all'))
fact('S21.scene', sc, 'acquisition-month groups with >= 300 deciduous and >= 300 evergreen trees without a sun-side flag: contrast = coefficient of the deciduous indicator in a logistic model of v2 omission on ln height '
     'fitted inside the group (odds ratio of deciduous against evergreen trees of the same height in the same imagery); OLS of the contrast on the leaf-off indicator over groups with city-clustered standard errors, '
     'ratio_of_odds = exp(coefficient); within_city_ratio = the same ratio inside cities that have both kinds of group; no_palms = palms excluded, all = all trees', 'canyon tables; leafhabit.classify', 'B')
for k in sc: log(f"scene {k}: {sc[k]['n_groups']} groups / {sc[k]['n_cities']} cities, ratio {sc[k]['ratio_of_odds']:.2f} ({sc[k]['lo']:.2f}-{sc[k]['hi']:.2f}) p {sc[k]['p']:.3f}; median OR leaf-off {sc[k]['median_or_leafoff']:.2f} other {sc[k]['median_or_other']:.2f}; within {sc[k]['within_city_ratio']}")
del base

# ---------------- (g) sun-side against anti-solar coefficient, and omission attributable to the sun-side flag
sh = {}
for c, T in A.groupby('city'):
    if (T.shaded == 1).sum() < 100: continue
    T = T.assign(anti=T.shaded_anti.fillna(0).astype(int), sunf=(T.shaded == 1).astype(int))
    try:
        m2 = smf.logit('miss2 ~ logH + sunf + anti + hw + lbd', data=T).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': T.cell250.values})
    except Exception as ex:
        log(f'{c}: model failed {ex}'); continue
    V = m2.cov_params(); d = m2.params['sunf'] - m2.params['anti']; se = float(np.sqrt(V.loc['sunf', 'sunf'] + V.loc['anti', 'anti'] - 2 * V.loc['sunf', 'anti'])); z = d / se
    from scipy.stats import norm
    f1 = T[T.sunf == 1]; f0 = T[T.sunf == 0]
    sh[c] = dict(n_flag=int(len(f1)), share_flag=float(T.sunf.mean()), diff=float(d), se=se, z=float(z), p=float(2 * (1 - norm.cdf(abs(z)))), ratio=float(np.exp(d)),
                 ratio_lo=float(np.exp(d - 1.96 * se)), ratio_hi=float(np.exp(d + 1.96 * se)), ratio_ci=dict(ratio=float(np.exp(d)), lo=float(np.exp(d - 1.96 * se)), hi=float(np.exp(d + 1.96 * se))),
                 om_flag=float(f1.miss2.mean()), om_noflag=float(f0.miss2.mean()), om_all=float(T.miss2.mean()),
                 attributable_pp=float(T.sunf.mean() * (f1.miss2.mean() - f0.miss2.mean()) * 100))
SH = pd.DataFrame(sh).T
ssum = dict(n_cities=int(len(SH)), n_sun_gt_anti=int(((SH.z > 1.96)).sum()), cities_sun_gt_anti=list(SH.index[SH.z > 1.96]),
            n_anti_gt_sun=int((SH.z < -1.96).sum()), cities_anti_gt_sun=list(SH.index[SH.z < -1.96]),
            attributable_pp=dict(median=float(SH.attributable_pp.median()), min=float(SH.attributable_pp.min()), max=float(SH.attributable_pp.max()), city_max=str(SH.attributable_pp.astype(float).idxmax())),
            share_flag=dict(median=float(SH.share_flag.median()), max=float(SH.share_flag.max())))
fact('S21.shadow_test', dict(per_city=sh, summary=ssum), 'cities with >= 100 sun-side flagged trees: Wald test of the sun-side minus the anti-solar coefficient of Eq. 2 (cluster-robust covariance, 250-m cells), '
     'ratio = exp(difference); attributable_pp = share of flagged trees x (omission of flagged minus omission of unflagged trees), in percentage points of the city omission rate (unadjusted)', 'canyon tables', 'B')
log(f"shadow test: sun > anti in {ssum['n_sun_gt_anti']} of {ssum['n_cities']} cities {ssum['cities_sun_gt_anti']}; anti > sun {ssum['cities_anti_gt_sun']}; attributable {ssum['attributable_pp']}")

# ---------------- (h) a stricter rule: the window maximum must also reach half of the inventory height
hc_ = {}
for c, g in A.groupby('city'):
    if META[c][2] != 'm': continue
    b = g[g.height_m >= 8]
    hc_[c] = dict(n_ge8=int(len(b)), det_rule=float(1 - b.miss2.mean()), det_half=float(((b.v2 >= 2) & (b.v2 >= 0.5 * b.height_m)).mean()),
                  det_rule_ge12=float(1 - g[g.height_m >= 12].miss2.mean()), det_half_ge12=float(((g.v2 >= 0.5 * g.height_m) & (g.v2 >= 2))[g.height_m >= 12].mean()))
HH = pd.DataFrame(hc_).T
from scipy.stats import spearmanr
hsum = dict(n_cities=int(len(HH)), det_rule=float(HH.det_rule.median()), det_half=float(HH.det_half.median()), drop_pp=dict(median=float(((HH.det_rule - HH.det_half) * 100).median()), min=float(((HH.det_rule - HH.det_half) * 100).min()), max=float(((HH.det_rule - HH.det_half) * 100).max())),
            det_rule_ge12=float(HH.det_rule_ge12.median()), det_half_ge12=float(HH.det_half_ge12.median()), rho=float(spearmanr(HH.det_rule, HH.det_half).statistic))
fact('S21.half_height', dict(per_city=hc_, summary=hsum), 'numeric-height cities, trees >= 8 m (and >= 12 m): detection under the main rule (window maximum >= 2 m) and under a stricter rule that also requires the window maximum '
     'to reach half of the inventory height; rho = Spearman correlation of the two city rates', 'canyon tables', 'B')
log(f'half-height rule: {hsum}')
save()
