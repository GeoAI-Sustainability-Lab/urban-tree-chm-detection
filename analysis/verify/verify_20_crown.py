# -*- coding: utf-8 -*-
"""Stage 20  Detection against crown diameter (fact S20.crown, class B).

Crown diameter (m) comes from the raw inventories of the cities that record it (cities/<city>_crown.csv, built by
tools/crown/, sources and unit checks in cities/crown_SOURCES.md) and is joined to the analysis population by row position.
Per city with at least MIN_N trees with a valid crown diameter:
  * v1 and v2 detection by crown-diameter bin (BINS, at least 100 trees per bin)
  * crown diameter at which the v2 detection rate reaches 50% and 90% (isotonic regression, 0.1 m grid, None when not reached)
  * area under the ROC curve of crown diameter and of inventory height for v2 detection
  * logistic regression of omission on ln height, on ln crown diameter, and on both (coefficients, log-likelihood)
  * the same detection by bin for trees without an unfavourable acquisition condition (no sun-side flag, not a deciduous tree
    imaged leaf-off) and for deciduous trees imaged leaf-off
Summary over cities: medians of the per-bin detection, of the 50% / 90% crown diameters and of the coefficients."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import statsmodels.formula.api as smf
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import warnings; warnings.filterwarnings('ignore')

MIN_N = 3000; BINS = [0, 2, 4, 6, 8, 10, 14, 40]; BL = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-14', '14-40']; PX = 1.194328566955879
PALM = (r"(?i)\b(washingtonia|syagrus|arecastrum|archontophoenix|phoenix|trachycarpus|chamaerops|butia|brahea|livistona|roystonea|howea|"
        r"chamaedorea|caryota|sabal|dypsis|chrysalidocarpus|ravenea|wodyetia|jubaea|bismarckia|cocos|areca|rhopalostylis|ptychosperma|veitchia)\b"
        r"|\bpalm\b|椰|蒲葵|海棗|檳榔|棕櫚")
log('stage 20  detection against crown diameter')
def crossing(x, y, level, hi):
    o = np.argsort(x); iso = IsotonicRegression(y_min=0, y_max=1, increasing=True).fit(x[o], y[o])
    grid = np.arange(0.5, hi + 0.01, 0.1); f = iso.predict(grid); i = np.where(f >= level)[0]
    return float(grid[i[0]]) if len(i) else None
def bybin(S):
    out = {}
    for lab, g in S.groupby('cb', observed=True):
        if len(g) >= 100: out[str(lab)] = dict(n=int(len(g)), det_v2=float(1 - g.miss2.mean()), det_v1=float(1 - g.miss1.mean()), median_height=float(g.height_m.median()))
    return out
per = {}; skipped = {}
for c in CITIES:
    f = os.path.join(DATA, 'cities', f'{c}_crown.csv')
    if not os.path.exists(f): continue
    C = pd.read_csv(f, usecols=['row', 'crown_m', 'crown_kind']).dropna(subset=['crown_m']).drop_duplicates('row').set_index('row')
    T = load(c); T['lh'] = leaf(T); n_pop = len(T)
    T = T[T.row.isin(C.index)].copy(); T['crown_m'] = C.loc[T.row, 'crown_m'].values; kind = str(C.crown_kind.iloc[0])
    T = T[(T.crown_m > 0) & (T.crown_m <= 40)]
    if len(T) < MIN_N: skipped[c] = int(len(T)); log(f'{c}: only {len(T)} trees with a crown diameter, skipped'); continue
    T['cb'] = pd.cut(T.crown_m, BINS, labels=BL); T['lc'] = np.log(T.crown_m); y = 1 - T.miss2.values.astype(float)
    gsd = PX * np.cos(np.radians(T.lat.median()))
    lodec = (T.leafoff == 1) & (T.lh == 'D'); clean = (T.shaded != 1) & ~lodec
    m_h = smf.logit('miss2 ~ logH', data=T).fit(disp=0); m_c = smf.logit('miss2 ~ lc', data=T).fit(disp=0); m_b = smf.logit('miss2 ~ logH + lc', data=T).fit(disp=0)
    palm = T.species.astype(str).str.contains(PALM, regex=True)
    e = dict(kind=kind, n=int(len(T)), coverage=float(len(T) / n_pop), median_crown=float(T.crown_m.median()), gsd_m=float(gsd), share_leafoff=float(T.leafoff.mean()),
             r_crown_height=float(np.corrcoef(T.lc, T.logH)[0, 1]),
             det_v2=float(y.mean()), by_bin=bybin(T), by_bin_clean=bybin(T[clean]), by_bin_lodec=bybin(T[lodec]),
             c50=crossing(T.crown_m.values, y, 0.5, 25), c90=crossing(T.crown_m.values, y, 0.9, 25),
             c50_clean=crossing(T.crown_m.values[clean.values], y[clean.values], 0.5, 25) if clean.sum() >= MIN_N else None,
             c90_clean=crossing(T.crown_m.values[clean.values], y[clean.values], 0.9, 25) if clean.sum() >= MIN_N else None,
             auc_crown=float(roc_auc_score(y, T.crown_m)), auc_height=float(roc_auc_score(y, T.height_m)),
             b_logH_alone=float(m_h.params['logH']), b_lc_alone=float(m_c.params['lc']), b_logH_joint=float(m_b.params['logH']), b_lc_joint=float(m_b.params['lc']),
             llf_height=float(m_h.llf), llf_crown=float(m_c.llf), llf_joint=float(m_b.llf))
    if palm.sum() >= 300:
        P = T[palm]; O = T[~palm]
        e['palm'] = dict(n=int(len(P)), median_crown=float(P.crown_m.median()), median_height=float(P.height_m.median()),
                         median_crown_ge16=float(P.crown_m[P.height_m >= 16].median()) if (P.height_m >= 16).sum() >= 100 else None,
                         n_ge16=int((P.height_m >= 16).sum()), det_ge16=float(1 - P.miss2[P.height_m >= 16].mean()) if (P.height_m >= 16).sum() >= 100 else None,
                         other_median_crown_ge16=float(O.crown_m[O.height_m >= 16].median()) if (O.height_m >= 16).sum() >= 100 else None,
                         other_det_ge16=float(1 - O.miss2[O.height_m >= 16].mean()) if (O.height_m >= 16).sum() >= 100 else None, other_n_ge16=int((O.height_m >= 16).sum()),
                         by_bin=bybin(P), other_by_bin=bybin(O))
    per[c] = e
    log(f"{c} ({kind}): n {len(T)} cov {e['coverage']:.2f} median {e['median_crown']:.1f} m  c50 {e['c50']} c90 {e['c90']}  AUC crown {e['auc_crown']:.3f} height {e['auc_height']:.3f}  "
        f"b_logH {e['b_logH_alone']:.2f}->{e['b_logH_joint']:.2f}  bins { {k: round(v['det_v2'], 2) for k, v in e['by_bin'].items()} }")
R = pd.DataFrame(per).T
def med(s): s = pd.Series(s).dropna().astype(float); return dict(median=float(s.median()), min=float(s.min()), max=float(s.max()), n=int(len(s)))
def binmed(key, f='det_v2'):
    out = {}
    for lab in BL:
        v = [per[c][key][lab][f] for c in per if lab in per[c][key]]
        if len(v) >= 3: out[lab] = dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)), n_cities=len(v))
    return out
summ = dict(n_cities=int(len(R)), cities=list(R.index), n_trees=int(R.n.sum()), skipped=skipped, numeric=[c for c in per if per[c]['kind'] == 'numeric'],
            by_bin=binmed('by_bin'), by_bin_v1=binmed('by_bin', 'det_v1'), by_bin_clean=binmed('by_bin_clean'), by_bin_lodec=binmed('by_bin_lodec'),
            c50=med(R.c50), c90=med(R.c90), c90_not_reached=[c for c in per if per[c]['c90'] is None], c50_clean=med(R.c50_clean), c90_clean=med(R.c90_clean),
            auc_crown=med(R.auc_crown), auc_height=med(R.auc_height), n_auc_crown_higher=int((R.auc_crown.astype(float) > R.auc_height.astype(float)).sum()),
            b_logH_alone=med(R.b_logH_alone), b_logH_joint=med(R.b_logH_joint), b_lc_joint=med(R.b_lc_joint),
            n_crown_stronger=int((R.b_lc_joint.astype(float).abs() > R.b_logH_joint.astype(float).abs()).sum()))
log(f"summary: {summ['n_cities']} cities, {summ['n_trees']} trees; c50 {summ['c50']} c90 {summ['c90']}; AUC crown higher in {summ['n_auc_crown_higher']}; bins { {k: round(v['median'], 3) for k, v in summ['by_bin'].items()} }")
fact('S20.crown', dict(per_city=per, summary=summ),
     'cities whose inventory records crown diameter (>= 3,000 trees with a valid value): v1 / v2 detection by crown-diameter bin (m), crown diameter at 50% / 90% v2 detection '
     '(isotonic regression), AUC of crown diameter and of height for v2 detection, logistic coefficients of ln height and ln crown diameter fitted alone and jointly; '
     'clean = no sun-side flag and not a deciduous tree imaged leaf-off; lodec = deciduous tree imaged leaf-off; palm = palms against other trees where >= 300 palms',
     'cities/<city>_crown.csv (raw inventories, cities/crown_SOURCES.md), canyon tables', 'B')
save()
