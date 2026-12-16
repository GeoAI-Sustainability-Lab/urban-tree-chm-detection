# -*- coding: utf-8 -*-
"""Stage 30 (v33): analyses added after the pre-submission review of manuscript v32 (facts S30.*).

S30.pooled       detection over all trees pooled (not the city median) and the trees whose inventory height or crown diameter sits
                 exactly on a class boundary (the height classes of vlib.HC_BINS and the crown classes of stage 20 include their
                 upper bound; the >= 8 m and >= 12 m subsets include 8 m and 12 m).
S30.season       leaf-off x deciduous interaction of the pooled model of stage 4 (M0, reproduced), with a city-specific
                 deciduous-versus-evergreen baseline (M1: city x leaf habit), M1 without palms, and M2 with acquisition-group fixed
                 effects in the cities that have both kinds of group. Hand-written sparse Newton-Raphson logistic regression with the
                 cluster sandwich of statsmodels (clusters = city x 250-m cell, factor G/(G-1) x (N-1)/(N-K)); M0 is checked against
                 S4.pooled. With the city x leaf-habit terms the interaction is identified only by cities imaged in both seasons.
S30.crown_loco   leave-one-city-out transfer of the crown-diameter detection function (14 cities with per-tree crown diameters):
                 the function of the other cities (mean of their per-city isotonic curves) predicts the detection rate of the held-out
                 city from its own crown diameters; the same with background-adjusted curves (Abbott) and the held-out city's own
                 gap-midpoint rate; compared with the mean rate of the other cities and with the same transfer on inventory height.
S30.count_local  number of registered trees >= 8 m recovered from the detected trees and the detection rate of a local random
                 sample (n = 50 to 1,000; 40 draws; evaluated on the trees outside the sample), against the uncorrected count and the
                 Horvitz-Thompson count with leave-one-city-out probabilities (S8.ht).
S30.fill         sun-side odds ratio of the main analysis (missing building heights filled with the median of the buildings within
                 150 m, all trees) against the base setting of the sensitivity run of stage 9 (10:30, +-35 deg; missing heights filled
                 with the city median; 100,000 trees), from the register.
usage: python3 code/run_stage.py verify/verify_30_review.py
"""
import os, sys, json, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import scipy.sparse as sps
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

SEED = 20261202
F = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
PALM = (r"(?i)\b(washingtonia|syagrus|arecastrum|archontophoenix|phoenix|trachycarpus|chamaerops|butia|brahea|livistona|roystonea|howea|"
        r"chamaedorea|caryota|sabal|dypsis|chrysalidocarpus|ravenea|wodyetia|jubaea|bismarckia|cocos|areca|rhopalostylis|ptychosperma|veitchia)\b"
        r"|\bpalm\b|椰|蒲葵|海棗|檳榔|棕櫚")
log('stage 30  analyses after the review of v32')

# ------------------------------------------------------------------ data
def cell250_of(c, T):
    """250-m cell of scripts/city_canyon.py (UTM zone of the mean position of the city table; Taipei: TWD97 TM2) for city tables that lack the column"""
    if 'cell250' in T: return T.cell250.values
    if c == 'taipei': tx, ty = T.x.values, T.y.values
    else:
        import pyproj
        L = pd.read_csv(table_path(c), usecols=['lon', 'lat'])
        epsg = (32600 if L.lat.mean() >= 0 else 32700) + int((L.lon.mean() + 180) // 6) + 1
        tx, ty = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(T.lon.values, T.lat.values)
    return np.floor(np.asarray(tx) / 250).astype(np.int64) * 100000 + np.floor(np.asarray(ty) / 250).astype(np.int64)


parts = []; bound = {}
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    T['lh'] = leaf(T); T['cell250'] = cell250_of(c, T)
    T['palm'] = T.species.astype(str).str.contains(PALM.replace('(washingtonia', '(?:washingtonia'), regex=True)
    bound[c] = dict(n=int(len(T)), detected=int((T.miss2 == 0).sum()),
                    **{f'h_eq_{k}': int((T.height_m == k).sum()) for k in (4, 8, 12, 16, 20)},
                    det_h_eq_8=(float(1 - T.miss2[T.height_m == 8].mean()) if (T.height_m == 8).sum() >= 100 else None))
    parts.append(T[['city', 'row', 'height_m', 'logH', 'hc', 'leafoff', 'lh', 'palm', 'shaded', 'hw', 'lbd', 'cell250', 'miss2', 'blk']])
A = pd.concat(parts, ignore_index=True); del parts
A['cl'] = A.city + '_' + A.cell250.astype(str)
n_all = int(len(A)); n_det = int((A.miss2 == 0).sum())
cityrate = (1 - A.groupby('city').miss2.mean())

# ------------------------------------------------------------------ S30.pooled
SP = pd.read_parquet(os.path.join(DATA, 'species_trees.parquet'))
CRW = SP[SP.crown_m.notna() & (SP.crown_m > 0) & (SP.crown_m <= 40)].copy()
cb_eq = {str(k): int((CRW.crown_m == k).sum()) for k in (2, 4, 6, 8, 10, 14)}
pooled = dict(n=n_all, detected=n_det, det_pooled=n_det / n_all, det_city_median=float(cityrate.median()), n_cities=int(cityrate.size),
              n_cities_pooled_below_own=int((cityrate < n_det / n_all).sum()),
              height_on_boundary={str(k): int(sum(b[f'h_eq_{k}'] for b in bound.values())) for k in (4, 8, 12, 16, 20)},
              det_h_eq_8_pooled=float(1 - A.miss2[A.height_m == 8].mean()), det_h_8_12_open=float(1 - A.miss2[(A.height_m > 8) & (A.height_m <= 12)].mean()),
              det_h_8_12_closed=float(1 - A.miss2[(A.height_m >= 8) & (A.height_m < 12)].mean()),
              crown_on_boundary=cb_eq, n_crown=int(len(CRW)), per_city=bound)
assert pooled['n'] == F['S1.summary']['value']['n_trees'] and abs(pooled['det_city_median'] - (1 - F['S1.summary']['value']['om_v2_all']['median'])) < 1e-9, pooled['det_city_median']
fact('S30.pooled', pooled, 'CHM v2 detection over all trees of the 25 cities pooled (detected / n) beside the city median; trees whose inventory height equals a class '
     'boundary (4, 8, 12, 16, 20 m) and whose crown diameter equals a class boundary (2, 4, 6, 8, 10, 14 m); height classes (1-4, 4-8, ...) and crown classes '
     '(0-2, 2-4, ...) include their upper bound and exclude their lower bound, the >= 8 m and >= 12 m subsets include 8 m and 12 m',
     'canyon tables (vlib.load), species_trees.parquet', 'A')
log(f"pooled detection {n_det}/{n_all} = {n_det / n_all:.4f}; height exactly 8 m: {pooled['height_on_boundary']['8']}")


# ------------------------------------------------------------------ sparse logistic regression with cluster sandwich
def onehot(codes, n_levels, drop=None):
    n = len(codes); keep = np.ones(n, bool) if drop is None else (codes != drop)
    M = sps.csr_matrix((np.ones(int(keep.sum())), (np.where(keep)[0], codes[keep])), shape=(n, n_levels))
    cols = [j for j in range(n_levels) if j != drop]
    return M[:, cols], cols


def fit_logit(X, y, groups, names, maxiter=100, tol=1e-9):
    X = sps.csr_matrix(X); n, k = X.shape; b = np.zeros(k)
    for it in range(maxiter):
        p = expit(X @ b); w = p * (1 - p)
        g = X.T @ (y - p); H = (X.T @ X.multiply(w[:, None])).toarray()
        step = np.linalg.solve(H, g); b = b + step
        if np.max(np.abs(step)) < tol: break
    else:
        raise RuntimeError('no convergence')
    p = expit(X @ b); w = p * (1 - p); H = (X.T @ X.multiply(w[:, None])).toarray(); Hi = np.linalg.inv(H)
    gi, G = pd.factorize(groups); G = len(G)
    S = sps.csr_matrix((np.ones(n), (gi, np.arange(n))), shape=(G, n)) @ X.multiply((y - p)[:, None])
    S = np.asarray(S.todense()); meat = S.T @ S
    V = Hi @ meat @ Hi * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    return dict(b=pd.Series(b, index=names), se=pd.Series(se, index=names), V=pd.DataFrame(V, index=names, columns=names), n=int(n), k=int(k), G=int(G), it=it + 1,
                llf=float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum()))


def orci(m, name):
    b, s = m['b'][name], m['se'][name]; z = b / s
    from scipy.stats import norm
    return dict(OR=float(np.exp(b)), lo=float(np.exp(b - 1.96 * s)), hi=float(np.exp(b + 1.96 * s)), p=float(2 * norm.sf(abs(z))))


def dense(P, cols):
    return sps.csr_matrix(P[cols].values.astype(float)), list(cols)


P = A[A.lh.isin(['D', 'E'])].copy(); P['D'] = (P.lh == 'D').astype(float); P['one'] = 1.0; P['lo_D'] = P.leafoff * P.D
P['ci'], cities = pd.factorize(P.city, sort=True); K = len(cities)
cell = P.groupby(['city', 'leafoff', 'D']).size().unstack(['leafoff', 'D']).fillna(0).astype(int)
both = sorted(c for c in cities if c in cell.index and (cell.loc[c] >= 300).all() and cell.shape[1] == 4)
log(f'cities with >= 300 trees in each leaf-off x leaf-habit cell: {both}')
y = P.miss2.values.astype(float)
Xb, nb = dense(P, ['one', 'logH', 'leafoff', 'D', 'lo_D', 'shaded', 'hw', 'lbd'])
Xc, cc = onehot(P.ci.values, K, drop=0)
m0 = fit_logit(sps.hstack([Xb, Xc]).tocsr(), y, P.cl.values, nb + [f'city[{cities[j]}]' for j in cc])
r0 = orci(m0, 'lo_D'); ref = F['S4.pooled']['value']['OR_interaction']
# the Taichung table of this workspace (archive of 2026-10-19) carries 613 sun-side flags, the registered table 940; the pooled estimate moves by 0.0003
assert abs(r0['OR'] - ref['OR']) < 1e-3 and abs(r0['lo'] - ref['lo']) < 1e-3 and abs(r0['hi'] - ref['hi']) < 1e-3, (r0, ref)
assert m0['n'] == F['S4.pooled']['value']['n'] and int(P.leafoff.sum()) == F['S4.pooled']['value']['n_leafoff']
log(f"M0 (stage 4 reproduced): interaction {r0['OR']:.4f} ({r0['lo']:.4f}-{r0['hi']:.4f}); register {ref['OR']:.4f} ({ref['lo']:.4f}-{ref['hi']:.4f})")


def m1(Q, tag):
    """city fixed effects and city x deciduous terms: every city keeps its own deciduous-versus-evergreen difference"""
    ci, cs = pd.factorize(Q.city, sort=True); k = len(cs)
    nD = Q.groupby('city').D.agg(['sum', 'size']); okD = [c for c in cs if nD.loc[c, 'sum'] >= 50 and nD.loc[c, 'size'] - nD.loc[c, 'sum'] >= 50]
    Xb, nb = dense(Q, ['one', 'logH', 'leafoff', 'D', 'lo_D', 'shaded', 'hw', 'lbd'])
    Xc, cc = onehot(ci, k, drop=0)
    refc = cs[0]; inter = [j for j in range(k) if cs[j] in okD and cs[j] != refc]
    assert refc in okD, refc
    XcD = sps.csr_matrix((Q.D.values[np.isin(ci, inter)], (np.where(np.isin(ci, inter))[0], ci[np.isin(ci, inter)])), shape=(len(Q), k))[:, inter]
    m = fit_logit(sps.hstack([Xb, Xc, XcD]).tocsr(), Q.miss2.values.astype(float), Q.cl.values,
                  nb + [f'city[{cs[j]}]' for j in cc] + [f'city[{cs[j]}]:D' for j in inter])
    r = orci(m, 'lo_D'); r.update(n=m['n'], n_cities=int(k), n_cities_with_cityD=len(inter) + 1, n_clusters=m['G'], llf=m['llf'], k=m['k'],
                                  OR_leafoff_E=orci(m, 'leafoff'))
    log(f"{tag}: interaction {r['OR']:.3f} ({r['lo']:.3f}-{r['hi']:.3f}) p {r['p']:.2g}; n {r['n']}, K {r['k']}, clusters {r['n_clusters']}")
    return r


r1 = m1(P, 'M1 city x leaf habit, 25 cities')
r1np = m1(P[~P.palm], 'M1 without palms')
r1b = m1(P[P.city.isin(both)], 'M1 cities with both seasons only')
r1bnp = m1(P[P.city.isin(both) & ~P.palm], 'M1 cities with both seasons only, without palms')
loo = {}
for c in both:
    loo[c] = m1(P[P.city.isin(both) & (P.city != c)], f'M1 both-season cities without {c}')
# M2: acquisition-month-group fixed effects (groups with < 300 D/E trees pooled per city and season) and city x deciduous terms
def m2(Q, tag, city_D=True):
    Q = Q.copy(); Q['g'] = Q.city + '|' + Q.blk.astype(str); sz = Q.groupby('g').size()
    small = (Q.g.map(sz) < 300).values
    Q.loc[small, 'g'] = Q.city[small] + '|small|' + Q.leafoff[small].astype(str)
    st = Q.groupby('g').miss2.agg(['size', 'mean']); bad = st.index[(st['size'] < 50) | (st['mean'] == 0) | (st['mean'] == 1)]
    n_drop = int(Q.g.isin(bad).sum()); Q = Q[~Q.g.isin(bad)].copy()             # pooled remainders too small or without variation in the outcome
    gi, gs = pd.factorize(Q.g, sort=True); ci, cs = pd.factorize(Q.city, sort=True)
    Xb, nb = dense(Q, ['logH', 'D', 'lo_D', 'shaded', 'hw', 'lbd'])
    Xg, _ = onehot(gi, len(gs)); mats = [Xb, Xg]; names = nb + [f'g[{g}]' for g in gs]
    if city_D and len(cs) > 1:
        nD = Q.groupby('city').D.agg(['sum', 'size']); okD = [c for c in cs if nD.loc[c, 'sum'] >= 50 and nD.loc[c, 'size'] - nD.loc[c, 'sum'] >= 50]
        assert cs[0] in okD
        inter = [j for j in range(1, len(cs)) if cs[j] in okD]; sel = np.isin(ci, inter)
        mats.append(sps.csr_matrix((Q.D.values[sel], (np.where(sel)[0], ci[sel])), shape=(len(Q), len(cs)))[:, inter]); names += [f'city[{cs[j]}]:D' for j in inter]
    m = fit_logit(sps.hstack(mats).tocsr(), Q.miss2.values.astype(float), Q.cl.values, names)
    r = orci(m, 'lo_D'); r.update(n=m['n'], n_dropped=n_drop, n_groups=int(len(gs)), n_leafoff_groups=int(sum(Q.leafoff[Q.g == g].iloc[0] == 1 for g in gs)), n_clusters=m['G'], n_cities=int(len(cs)), llf=m['llf'], k=m['k'])
    log(f"{tag}: interaction {r['OR']:.3f} ({r['lo']:.3f}-{r['hi']:.3f}) p {r['p']:.2g}; n {r['n']}, groups {len(gs)}, K {r['k']}")
    return r


r2all = m2(P, 'M2 group fixed effects, 25 cities')
r2allnp = m2(P[~P.palm], 'M2 group fixed effects, 25 cities, without palms')
r2 = m2(P[P.city.isin(both)], 'M2 group fixed effects, cities with both seasons'); r2['cities'] = both
r2np = m2(P[P.city.isin(both) & ~P.palm], 'M2 group fixed effects, cities with both seasons, without palms')
loo2 = {c: m2(P[P.city.isin(both) & (P.city != c)], f'M2 both-season cities without {c}') for c in both}
city2 = {c: m2(P[P.city == c], f'M2 within {c}', city_D=False) for c in both}
city2np = {c: m2(P[(P.city == c) & ~P.palm], f'M2 within {c}, without palms', city_D=False) for c in both}
wc = F['S4.within_city']['value']; pal = F['S21.palms']['value']
wci = {c: wc[c]['interaction'] for c in wc if 'interaction' in wc[c]}
season = dict(M0=dict(r0, n=m0['n'], n_cities=K, register=ref), M1=r1, M1_no_palms=r1np, M1_both=r1b, M1_both_no_palms=r1bnp, M1_both_leave_one_out=loo,
              M2=r2all, M2_no_palms=r2allnp, M2_both=r2, M2_both_no_palms=r2np, M2_both_leave_one_out=loo2, M2_city=city2, M2_city_no_palms=city2np,
              M2_city_n_positive=int(sum(v['OR'] > 1 for v in city2.values())), M2_city_n_ci_above_1=int(sum(v['lo'] > 1 for v in city2.values())),
              M2_city_n_ci_below_1=int(sum(v['hi'] < 1 for v in city2.values())), M2_city_range=[float(min(v['OR'] for v in city2.values())), float(max(v['OR'] for v in city2.values()))],
              M2_loo_range=[float(min(v['OR'] for v in loo2.values())), float(max(v['OR'] for v in loo2.values()))],
              cities_both_seasons=both, cells={c: {f'leafoff{int(a)}_D{int(b)}': int(cell.loc[c, (a, b)]) for a, b in cell.columns} for c in cell.index},
              within_city_interaction=wci, n_within_positive=int(sum(v['OR'] > 1 for v in wci.values())),
              n_within_ci_above_1=int(sum(v['lo'] > 1 for v in wci.values())), n_within_ci_below_1=int(sum(v['hi'] < 1 for v in wci.values())),
              loo_range=[float(min(v['OR'] for v in loo.values())), float(max(v['OR'] for v in loo.values()))])
fact('S30.season', season,
     'leaf-off x deciduous interaction odds ratio of CHM v2 non-detection on deciduous and evergreen trees: M0 = pooled model of stage 4 (city fixed effects), '
     'M1 = M0 plus city x deciduous terms (each city keeps its own deciduous-versus-evergreen difference; the interaction is then identified by the cities imaged '
     'in both seasons), M1_no_palms = palms excluded, M1_both = only the cities with >= 300 trees in each of the four leaf-off x leaf-habit cells, '
     'M1_both_leave_one_out = M1_both without one city at a time; M2 = acquisition-month-group fixed effects (each group keeps its own level; groups with < 300 trees '
     'pooled per city and season) and city x deciduous terms, on all cities, M2_both on the both-season cities, M2_city inside each of them (group fixed effects, no city terms), '
     '*_no_palms = palms excluded; '
     'cluster-robust 95% CI (city x 250-m cell); within_city_interaction = per-city estimates of S4.within_city',
     'canyon tables; leafhabit.classify; S4.pooled, S4.within_city', 'B',
     note='M0 reproduces S4.pooled to within 0.001 (Taichung building flags of the archived table differ from the registered table; Taichung has one season and 0.5% of the trees)')

# ------------------------------------------------------------------ S30.crown_loco
GAP = {c: v['gap_5px'] for c, v in F['S19.specificity']['value']['per_city'].items() if v.get('gap_5px') is not None and v.get('n_gap', 0) >= 100}
S26 = F['S26.crown_tree']['value']['per_city']
ccs = sorted(CRW.city.unique()); assert set(ccs) == set(S26), (ccs, sorted(S26))
for c in ccs: assert int((CRW.city == c).sum()) == S26[c]['n'], (c, int((CRW.city == c).sum()), S26[c]['n'])
GX = np.round(np.arange(0.1, 40.05, 0.1), 1); GH = np.round(np.arange(1.0, 40.05, 0.1), 1)
ISO = {}; ISOH = {}
for c in ccs:
    g = CRW[CRW.city == c]
    ISO[c] = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds='clip').fit(g.crown_m.values, g.det.values.astype(float)).predict(GX)
    ISOH[c] = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds='clip').fit(g.height_m.values, g.det.values.astype(float)).predict(GH)


def at(curve, grid, x): return np.interp(x, grid, curve)


per = {}
for c in ccs:
    g = CRW[CRW.city == c]; oth = [k for k in ccs if k != c]; obs = float(g.det.mean())
    f = np.mean([ISO[k] for k in oth], axis=0); fh = np.mean([ISOH[k] for k in oth], axis=0)
    pool = CRW[CRW.city != c]
    fp = IsotonicRegression(y_min=0, y_max=1, increasing=True, out_of_bounds='clip').fit(pool.crown_m.values, pool.det.values.astype(float)).predict(GX)
    pi = at(f, GX, g.crown_m.values); det = g.det.values == 1
    e = dict(n=int(len(g)), obs=obs, pred_crown=float(pi.mean()), pred_crown_pooled_trees=float(at(fp, GX, g.crown_m.values).mean()),
             pred_height=float(at(fh, GH, g.height_m.values).mean()), null=float(np.mean([CRW.det[CRW.city == k].mean() for k in oth])),
             g=GAP.get(c), count_ratio_detected=obs, count_ratio_ht=float((1 / np.clip(pi[det], 0.05, 1)).sum() / len(g)))
    if c in GAP:
        og = [k for k in oth if k in GAP]
        fa = np.mean([np.clip((ISO[k] - GAP[k]) / (1 - GAP[k]), 0, 1) for k in og], axis=0)
        pa = GAP[c] + (1 - GAP[c]) * at(fa, GX, g.crown_m.values)
        e['pred_crown_adj'] = float(pa.mean()); e['count_ratio_ht_adj'] = float((1 / np.clip(pa[det], 0.05, 1)).sum() / len(g))
    per[c] = e
    log(f"{c}: obs {obs:.3f} crown {e['pred_crown']:.3f} adj {e.get('pred_crown_adj', float('nan')):.3f} height {e['pred_height']:.3f} null {e['null']:.3f}")
R = pd.DataFrame(per).T


def errs(col, idx=None):
    d = R if idx is None else R.loc[idx]; e = (d[col].astype(float) - d.obs.astype(float)).abs().dropna()
    return dict(mae=float(e.mean()), median=float(e.median()), max=float(e.max()), argmax=str(e.idxmax()), n=int(len(e)),
                r=float(np.corrcoef(d.loc[e.index, col].astype(float), d.loc[e.index, 'obs'].astype(float))[0, 1]))


adjc = [c for c in ccs if c in GAP]
summ = dict(n_cities=len(ccs), cities=ccs, n_trees=int(len(CRW)), cities_adj=adjc, n_cities_adj=len(adjc),
            crown=errs('pred_crown'), crown_pooled_trees=errs('pred_crown_pooled_trees'), height=errs('pred_height'), null=errs('null'),
            crown_same13=errs('pred_crown', adjc), crown_adj=errs('pred_crown_adj', adjc), null_same13=errs('null', adjc), height_same13=errs('pred_height', adjc),
            n_crown_closer_than_null=int(((R.pred_crown - R.obs).abs() < (R.null - R.obs).abs()).sum()),
            n_adj_closer_than_null=int(((R.loc[adjc, 'pred_crown_adj'].astype(float) - R.loc[adjc, 'obs']).abs() < (R.loc[adjc, 'null'] - R.loc[adjc, 'obs']).abs()).sum()),
            n_adj_closer_than_raw=int(((R.loc[adjc, 'pred_crown_adj'].astype(float) - R.loc[adjc, 'obs']).abs() < (R.loc[adjc, 'pred_crown'] - R.loc[adjc, 'obs']).abs()).sum()),
            n_crown_closer_than_height=int(((R.pred_crown - R.obs).abs() < (R.pred_height - R.obs).abs()).sum()),
            count_mean_abs_dev=dict(detected=float((R.count_ratio_detected.astype(float) - 1).abs().mean()), ht=float((R.count_ratio_ht.astype(float) - 1).abs().mean()),
                                    ht_adj=float((R.loc[adjc, 'count_ratio_ht_adj'].astype(float) - 1).abs().mean()),
                                    detected_same13=float((R.loc[adjc, 'count_ratio_detected'].astype(float) - 1).abs().mean())),
            count_ratio_ht_range=[float(R.count_ratio_ht.min()), float(R.count_ratio_ht.max())],
            count_ratio_ht_adj_range=[float(R.loc[adjc, 'count_ratio_ht_adj'].astype(float).min()), float(R.loc[adjc, 'count_ratio_ht_adj'].astype(float).max())],
            sd_obs=float(R.obs.astype(float).std(ddof=1)))
S20 = F['S20.crown']['value']; BL = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-14', '14-40']; mono = {}
for c, v in S20['per_city'].items():
    d = [v['by_bin'][k]['det_v2'] for k in BL if k in v['by_bin']]
    mono[c] = dict(n_classes=len(d), increasing=bool(all(b > a for a, b in zip(d, d[1:]))), first=float(d[0]), last=float(d[-1]), n_drops=int(sum(b <= a for a, b in zip(d, d[1:]))))
summ['classes'] = dict(n_cities=len(mono), n_increasing=int(sum(v['increasing'] for v in mono.values())), not_increasing=sorted(c for c, v in mono.items() if not v['increasing']),
                       n_last_above_first=int(sum(v['last'] > v['first'] for v in mono.values())), per_city=mono,
                       range_by_class={k: dict(min=S20['summary']['by_bin'][k]['min'], max=S20['summary']['by_bin'][k]['max'], n=S20['summary']['by_bin'][k]['n_cities']) for k in BL if k in S20['summary']['by_bin']})
fact('S30.crown_loco', dict(per_city=per, summary=summ),
     'leave-one-city-out transfer of the crown-diameter detection function over the 14 cities with per-tree crown diameters: pred_crown = mean over the trees of the '
     'held-out city of the function of the other cities (mean of their per-city increasing isotonic curves of CHM v2 detection on crown diameter, 0.1 m grid); '
     'pred_crown_adj = g + (1 - g) x the mean background-adjusted curve of the other cities (Abbott), with the held-out city\'s own gap-midpoint rate g (13 cities); '
     'pred_height = the same transfer on inventory height; null = mean detection rate of the other cities; errors are absolute differences from the observed '
     'detection rate of the held-out city (mae = mean over cities); count_ratio_ht = sum over detected trees of 1 / predicted probability (>= 0.05) divided by the trees',
     'species_trees.parquet (crown diameters of stage 26), S19.specificity', 'B')
log(f"crown LOCO: MAE crown {summ['crown']['mae']:.3f} adj {summ['crown_adj']['mae']:.3f} (same 13: raw {summ['crown_same13']['mae']:.3f}, null {summ['null_same13']['mae']:.3f}) "
    f"height {summ['height']['mae']:.3f} null {summ['null']['mae']:.3f}")

# ------------------------------------------------------------------ S30.count_local
rng = np.random.default_rng(SEED); cl_rows = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    if len(T) > 150000: T = T.sample(150000, random_state=0)             # the trees of stage 8
    d = (T.miss2[T.height_m >= 8] == 0).values.astype(float); N = len(d)
    for n in (50, 100, 200, 500, 1000):
        rel, pe = [], []
        for rep in range(40):
            idx = rng.choice(N, min(n, N // 2), replace=False); mk = np.zeros(N, bool); mk[idx] = True
            ps = d[mk].mean(); rest = d[~mk]
            if ps == 0: continue
            rel.append(abs(rest.sum() / ps / len(rest) - 1)); pe.append(abs(ps - rest.mean()))
        cl_rows.append(dict(city=c, n=n, rel_err=float(np.mean(rel)), abs_err_rate=float(np.mean(pe)), n_ge8=int(N), det_ge8=float(d.mean())))
CL = pd.DataFrame(cl_rows)
rng2 = np.random.default_rng(SEED + 1); al = {}
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    if len(T) > 150000: T = T.sample(150000, random_state=0)
    d = (T.miss2 == 0).values.astype(float); N = len(d); e = []
    for rep in range(40):
        idx = rng2.choice(N, 200, replace=False); mk = np.zeros(N, bool); mk[idx] = True
        e.append(abs(d[mk].mean() - d[~mk].mean()))
    al[c] = float(np.mean(e))
AL = pd.Series(al)
HT = pd.DataFrame(F['S8.ht']['value']['per_city']).T.astype(float); HT['dr'] = HT.detected / HT.true; HT['cr'] = HT.corrected / HT.true
tab = {int(n): dict(rel_err_median=float(g.rel_err.median()), rel_err_mean=float(g.rel_err.mean()), rel_err_max=float(g.rel_err.max()), city_max=str(g.city[g.rel_err.idxmax()]),
                    abs_err_rate_median=float(g.abs_err_rate.median())) for n, g in CL.groupby('n')}
assert abs(tab[200]['abs_err_rate_median'] - F['S8.local']['value']['table']['200']['err_local']['median']) < 0.004, tab[200]
count = dict(table=tab, per_city_200={r.city: dict(rel_err=r.rel_err, n_ge8=r.n_ge8, det_ge8=r.det_ge8) for r in CL[CL.n == 200].itertuples()},
             uncorrected=dict(mean=float((HT.dr - 1).abs().mean()), median=float((HT.dr - 1).abs().median()), max=float((HT.dr - 1).abs().max()),
                              ratio_min=float(HT.dr.min()), ratio_max=float(HT.dr.max())),
             ht_loco=dict(mean=float((HT.cr - 1).abs().mean()), median=float((HT.cr - 1).abs().median()), max=float((HT.cr - 1).abs().max()),
                          ratio_min=float(HT.cr.min()), city_min=str(HT.cr.idxmin()), ratio_max=float(HT.cr.max()), city_max=str(HT.cr.idxmax()),
                          n_further=int(((HT.cr - 1).abs() > (HT.dr - 1).abs()).sum()), further=sorted(HT.index[(HT.cr - 1).abs() > (HT.dr - 1).abs()]),
                          n_closer=int(((HT.cr - 1).abs() < (HT.dr - 1).abs()).sum())),
             all_trees_200=dict(abs_err_rate_median=float(AL.median()), abs_err_rate_max=float(AL.max()), n_cities=int(AL.size),
                                crown_cities_median=float(AL[ccs].median()), crown_cities_mean=float(AL[ccs].mean()), crown_cities_max=float(AL[ccs].max())),
             draws=40, seed=SEED)
fact('S30.count_local', count,
     'all_trees_200 = absolute error of the detection rate of all trees (every height) from 200 local random trees, median over the 25 cities and over the 14 crown cities; '
     'registered trees >= 8 m recovered as detected trees / detection rate of a local random sample of n trees (trees of stage 8, 40 draws per city and n, evaluated on '
     'the trees outside the sample): rel_err = mean over draws of |estimated / registered - 1| per city, summarised over the 25 cities; uncorrected = detected / '
     'registered; ht_loco = Horvitz-Thompson count with leave-one-city-out probabilities (S8.ht); abs_err_rate = the detection-rate error of the same draws',
     'canyon tables; S8.ht', 'C', note='Monte Carlo means over 40 seeded draws')
log(f"count from 200 local trees: relative error median {tab[200]['rel_err_median']:.4f} mean {tab[200]['rel_err_mean']:.4f} max {tab[200]['rel_err_max']:.4f} ({tab[200]['city_max']}); "
    f"uncorrected mean {count['uncorrected']['mean']:.3f}, HT LOCO mean {count['ht_loco']['mean']:.3f}")

# ------------------------------------------------------------------ S30.fill
S2 = F['S2.shadow']['value']; S9 = F['S9.solar']['value']; fill = {}
for c in S9:
    if '10.5|35' in S9[c] and 'v2' in S2.get(c, {}):
        a, b = S2[c]['v2']['OR'], S9[c]['10.5|35']['OR']; ks = [k for k in S9[c] if '|' in k]
        fill[c] = dict(OR_main=float(a), OR_base=float(b), ratio=float(b / a), OR_min=float(min(S9[c][k]['OR'] for k in ks)), OR_max=float(max(S9[c][k]['OR'] for k in ks)),
                       n_settings=len(ks), range_ratio=float(max(S9[c][k]['OR'] for k in ks) / min(S9[c][k]['OR'] for k in ks)))
rr = np.array([v['ratio'] for v in fill.values()])
fact('S30.fill', dict(per_city=fill, n_cities=len(fill), ratio_min=float(rr.min()), ratio_max=float(rr.max()), ratio_median=float(np.median(rr)),
                      max_abs_log_ratio=float(np.abs(np.log(rr)).max()), city_max=str(list(fill)[int(np.abs(np.log(rr)).argmax())]),
                      n_same_side_of_1=int(sum((v['OR_main'] > 1) == (v['OR_base'] > 1) for v in fill.values()))),
     'sun-side odds ratio of the main analysis (S2.shadow: missing building heights filled with the median of the buildings within 150 m, all trees) against the base '
     'setting of the sensitivity run (S9.solar at 10:30 and +-35 deg: missing heights filled with the city median of the measured heights, 100,000 trees); '
     'ratio = base / main; OR_min, OR_max = range over the nine settings of solar time and azimuth tolerance of the sensitivity run',
     'S2.shadow, S9.solar', 'B')
log(f"fill rule: base / main sun-side OR {rr.min():.3f} to {rr.max():.3f} over {len(fill)} cities")
save()
