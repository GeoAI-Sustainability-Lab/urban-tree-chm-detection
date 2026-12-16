# -*- coding: utf-8 -*-
"""Stage 34  CHM v1 against CHM v2 under the same rule at positions with and without trees (facts S34.gap_version,
S34.als_version, S34.version_gain; class C).

Both versions assign the same acquisition month to every tree (S13.union: share_month_differs_max = 0), so a difference between
them is a difference of the model. Detection of inventoried trees alone cannot separate a product that sees trees better from one
that marks more canopy everywhere; the rule (maximum of the 5 x 5 pixel window >= 2 m) is therefore applied with both versions to
positions without a registered tree and to positions without a LiDAR signal.

  gap_version   the between-tree midpoints and the 4,000 sampled trees per city of stage 19, regenerated from the archived raw
                inventories by tools/gap_points_v38.py (same rule and seed; the counts and the CHM v2 shares reproduce S19) and
                read from the public CHM v1 and CHM v2 tiles by tools/gap_v1_sample.py (data_root/ctrl_v38/<city>_gapv1.csv).
                Per city: share >= 2 m at the sampled trees (stored 5 x 5 maxima of the per-tree table) and at the midpoints for
                both versions, separation 100 (t - g) and background-adjusted share (t - g) / (1 - g) of Eq. (1); cities with
                >= 100 midpoints enter the summary (23). The first 200 sampled trees per city are re-read from the tiles and
                compared with the stored values of both versions.
  als_version   the airborne LiDAR runs of stage 25 and the Los Angeles County subset of stage 6 (as in S33.threshold): share of
                ALS-present trees (TPR) and of ALS-absent records (FPR) with a 5 x 5 maximum >= 2 m, J = TPR - FPR, per version.
  version_gain  relative reduction of non-detection 1 - om_v2 / om_v1 per city for all trees, trees >= 8 m and trees >= 12 m
                (S1.city), and the pooled detection of both versions."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

log('stage 34  CHM v1 against CHM v2 at trees, midpoints and LiDAR-absent positions')
F = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
CTRL = os.path.join(DATA, 'ctrl_v38'); MIN_GAP = 100; THR = 2.0
S19 = F['S19.specificity']['value']['per_city']
def st(a):
    a = np.asarray(a, float); return dict(median=float(np.median(a)), min=float(a.min()), max=float(a.max()), q1=float(np.percentile(a, 25)), q3=float(np.percentile(a, 75)), n=int(len(a)))

# ------------------------------------------------------------------ midpoints and sampled trees
per = {}; chk = {}
for c in CITIES:
    P = pd.read_csv(os.path.join(CTRL, f'{c}_points.csv')); G = pd.read_csv(os.path.join(CTRL, f'{c}_gapv1.csv'))
    T = load(c, keep_nontree=True).set_index('row')
    tr = P[P.kind == 'tree']; gp = G[G.kind == 'gap']; ck = G[G.kind == 'tree']
    assert len(tr) == S19[c]['n_tree'] and len(gp) == S19[c]['n_gap'] == int((P.kind == 'gap').sum()), c
    tv1 = T.loc[tr.row.values, 'v1'].values; tv2 = T.loc[tr.row.values, 'v2'].values
    e = dict(n_tree=int(len(tr)), n_gap=int(len(gp)), tree_v1=float((tv1 >= THR).mean()), tree_v2=float((tv2 >= THR).mean()))
    assert abs(e['tree_v2'] - S19[c]['tree_5px']) < 1e-12, (c, e['tree_v2'], S19[c]['tree_5px'])          # the same sampled trees as stage 19
    # reader check: stored 5 x 5 maxima of the per-tree table against the re-read values at the first sampled trees
    s1 = T.loc[ck.row.values, 'v1'].values; s2 = T.loc[ck.row.values, 'v2'].values
    chk[c] = dict(n=int(len(ck)), v1_identical=int((np.abs(ck.v1_m2.values - s1) < 1e-6).sum()), v2_identical=int((np.abs(ck.v2_m2.values - s2) < 1e-6).sum()),
                  v1_rule_agree=float(((ck.v1_m2.values >= THR) == (s1 >= THR)).mean()), v2_rule_agree=float(((ck.v2_m2.values >= THR) == (s2 >= THR)).mean()))
    if len(gp):
        e.update(gap_v1=float((gp.v1_m2 >= THR).mean()), gap_v2=float((gp.v2_m2 >= THR).mean()), gap_empty_v1=int(gp.v1_m2.isna().sum()), gap_empty_v2=int(gp.v2_m2.isna().sum()),
                 gap_both=float(((gp.v1_m2 >= THR) & (gp.v2_m2 >= THR)).mean()), gap_only_v1=float(((gp.v1_m2 >= THR) & ~(gp.v2_m2 >= THR)).mean()),
                 gap_only_v2=float((~(gp.v1_m2 >= THR) & (gp.v2_m2 >= THR)).mean()))
        if S19[c].get('gap_5px') is not None:
            e['gap_v2_minus_stage19'] = e['gap_v2'] - S19[c]['gap_5px']
        e['in_summary'] = bool(len(gp) >= MIN_GAP)
        for v in ('v1', 'v2'):
            e[f'sep_{v}'] = 100 * (e[f'tree_{v}'] - e[f'gap_{v}']); e[f'adj_{v}'] = (e[f'tree_{v}'] - e[f'gap_{v}']) / (1 - e[f'gap_{v}'])
            e[f'ratio_{v}'] = e[f'tree_{v}'] / e[f'gap_{v}'] if e[f'gap_{v}'] > 0 else None
        e['sep_gain'] = e['sep_v2'] - e['sep_v1']; e['gap_gain_pp'] = 100 * (e['gap_v2'] - e['gap_v1']); e['tree_gain_pp'] = 100 * (e['tree_v2'] - e['tree_v1'])
    per[c] = e
    log(f"{c}: trees v1 {e['tree_v1']:.3f} v2 {e['tree_v2']:.3f}" + (f", midpoints v1 {e['gap_v1']:.3f} v2 {e['gap_v2']:.3f} (n {e['n_gap']})" if len(gp) else ''))
IN = [c for c in CITIES if per[c].get('in_summary')]
assert len(IN) == F['S19.specificity']['value']['summary']['n_cities_gap']
d19 = [abs(per[c]['gap_v2_minus_stage19']) for c in IN]
summ = dict(n_cities=len(IN), cities=IN, n_gap_points=int(sum(per[c]['n_gap'] for c in IN)), n_tree_points=int(sum(per[c]['n_tree'] for c in IN)),
            max_abs_gap_v2_minus_stage19=float(max(d19)), n_cities_gap_v2_equal_stage19=int(sum(x < 1e-12 for x in d19)),
            tree_v1=st([per[c]['tree_v1'] for c in IN]), tree_v2=st([per[c]['tree_v2'] for c in IN]),
            gap_v1=st([per[c]['gap_v1'] for c in IN]), gap_v2=st([per[c]['gap_v2'] for c in IN]),
            sep_v1=st([per[c]['sep_v1'] for c in IN]), sep_v2=st([per[c]['sep_v2'] for c in IN]), sep_gain=st([per[c]['sep_gain'] for c in IN]),
            adj_v1=st([per[c]['adj_v1'] for c in IN]), adj_v2=st([per[c]['adj_v2'] for c in IN]),
            tree_gain_pp=st([per[c]['tree_gain_pp'] for c in IN]), gap_gain_pp=st([per[c]['gap_gain_pp'] for c in IN]),
            n_sep_v2_gt_v1=int(sum(per[c]['sep_gain'] > 0 for c in IN)), cities_sep_v2_le_v1=[c for c in IN if per[c]['sep_gain'] <= 0],
            n_gap_v2_gt_v1=int(sum(per[c]['gap_gain_pp'] > 0 for c in IN)), n_gap_v2_lt_v1=int(sum(per[c]['gap_gain_pp'] < 0 for c in IN)),
            n_adj_v2_gt_v1=int(sum(per[c]['adj_v2'] > per[c]['adj_v1'] for c in IN)),
            n_tree_gain_gt_gap_gain=int(sum(per[c]['tree_gain_pp'] > per[c]['gap_gain_pp'] for c in IN)),
            pooled=dict(gap_v1=float(sum(per[c]['gap_v1'] * per[c]['n_gap'] for c in IN) / sum(per[c]['n_gap'] for c in IN)),
                        gap_v2=float(sum(per[c]['gap_v2'] * per[c]['n_gap'] for c in IN) / sum(per[c]['n_gap'] for c in IN))),
            reader_check=dict(n=int(sum(chk[c]['n'] for c in chk)), v1_identical=int(sum(chk[c]['v1_identical'] for c in chk)), v2_identical=int(sum(chk[c]['v2_identical'] for c in chk)),
                              v1_rule_agree_min=float(min(chk[c]['v1_rule_agree'] for c in chk)), v2_rule_agree_min=float(min(chk[c]['v2_rule_agree'] for c in chk))))
fact('S34.gap_version', dict(per_city=per, reader_check=chk, summary=summ),
     'CHM v1 and CHM v2 under the rule (5 x 5 pixel maximum >= 2 m) at the 4,000 sampled trees per city (stored maxima) and at the between-tree midpoints of stage 19 '
     '(re-read from the public tiles of both versions); separation = 100 (tree share - midpoint share); adj = (t - g) / (1 - g); summary over the cities with >= 100 midpoints; '
     'reader_check = stored against re-read 5 x 5 maxima at the first 200 sampled trees per city',
     'data_root/ctrl_v38/<city>_points.csv and <city>_gapv1.csv (tools/gap_points_v38.py, tools/gap_v1_sample.py; public tiles forests/v1/alsgedi_global_v6_float and forests/v2/global/dinov3_global_chm_v2_ml3); per-tree tables', 'C')
log(f"midpoints: separation v1 {summ['sep_v1']['median']:.1f}, v2 {summ['sep_v2']['median']:.1f} points; v2 larger in {summ['n_sep_v2_gt_v1']} of {len(IN)} cities; "
    f"midpoint share v1 {summ['gap_v1']['median']:.3f}, v2 {summ['gap_v2']['median']:.3f}; reader check v1 {summ['reader_check']['v1_identical']}/{summ['reader_check']['n']}, v2 {summ['reader_check']['v2_identical']}/{summ['reader_check']['n']}")

# ------------------------------------------------------------------ airborne LiDAR: ALS-present trees and ALS-absent records
ALS = 'data_root/als_out'
RUNS = {'wellington': 'wellington', 'christchurch': 'christchurch', 'camden2018': 'camden', 'camden2020': 'camden', 'amsterdam': 'amsterdam',
        'paris': 'paris', 'lyon': 'lyon', 'bordeaux': 'bordeaux'}
S25 = F['S25.als']['value']['per_run']; S33 = F['S33.threshold']['value']['per_run']
al = {}
def score(v1, v2, present, run):
    r = dict(n=int(len(present)), n_present=int(present.sum()), n_absent=int((~present).sum()))
    for k, v in (('v1', v1), ('v2', v2)):
        r[f'tpr_{k}'] = float((v[present] >= THR).mean()); r[f'fpr_{k}'] = float((v[~present] >= THR).mean()); r[f'j_{k}'] = r[f'tpr_{k}'] - r[f'fpr_{k}']
    r['j_gain'] = r['j_v2'] - r['j_v1']; r['tpr_gain'] = r['tpr_v2'] - r['tpr_v1']; r['fpr_gain'] = r['fpr_v2'] - r['fpr_v1']
    assert abs(r['tpr_v2'] - S33[run]['tpr'][1]) < 1e-12 and abs(r['fpr_v2'] - S33[run]['fpr'][1]) < 1e-12, run          # the CHM v2 shares of S33.threshold at 2 m
    al[run] = r
for run, c in RUNS.items():
    P = pd.read_csv(os.path.join(ALS, f'{run}_parts.csv')).groupby('tree_idx')[['max6']].max()
    T = load(c).set_index('row'); J = T.join(P, how='inner'); pres = (J.max6 >= 2).values
    assert abs(pres.mean() - S25[run]['present6']) < 1e-9 and abs(1 - (J.v1[pres] >= THR).mean() - S25[run]['om_v1_confirmed']) < 1e-9, run
    score(J.v1.values, J.v2.values, pres, run)
LA = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv.gz'))
LA = LA[~nontree_mask(LA.species)]; LA = LA[LA.lid_max1.notna()].copy()
score(LA.v1_max5.values, LA.v2_max5.values, (LA.lid_max1 >= 2).values, 'lacounty')
R = list(al)
asum = dict(n_runs=len(R), tpr_v1=st([al[r]['tpr_v1'] for r in R]), tpr_v2=st([al[r]['tpr_v2'] for r in R]), fpr_v1=st([al[r]['fpr_v1'] for r in R]), fpr_v2=st([al[r]['fpr_v2'] for r in R]),
            j_v1=st([al[r]['j_v1'] for r in R]), j_v2=st([al[r]['j_v2'] for r in R]), j_gain=st([al[r]['j_gain'] for r in R]),
            tpr_gain=st([al[r]['tpr_gain'] for r in R]), fpr_gain=st([al[r]['fpr_gain'] for r in R]),
            n_j_v2_gt_v1=int(sum(al[r]['j_gain'] > 0 for r in R)), n_fpr_v2_gt_v1=int(sum(al[r]['fpr_gain'] > 0 for r in R)),
            n_tpr_gain_gt_fpr_gain=int(sum(al[r]['tpr_gain'] > al[r]['fpr_gain'] for r in R)),
            n_absent_total=int(sum(al[r]['n_absent'] for r in R if r != 'camden2020')), n_trees=int(sum(al[r]['n'] for r in R if r != 'camden2020')))
fact('S34.als_version', dict(per_run=al, summary=asum),
     'CHM v1 and CHM v2 under the rule (5 x 5 pixel maximum >= 2 m) at the airborne LiDAR runs: share among ALS-present trees (TPR; 6 m maximum of height above ground >= 2 m) '
     'and among ALS-absent records (FPR), J = TPR - FPR; gains = v2 minus v1; n_trees and n_absent_total count Camden once',
     'als_out/<run>_parts.csv joined on the row of the analysis population; data_root/lidar_la_trees.csv.gz (v1_max5, v2_max5)', 'C')
log(f"LiDAR: J v1 {asum['j_v1']['median']:.3f}, v2 {asum['j_v2']['median']:.3f}; v2 larger in {asum['n_j_v2_gt_v1']} of {len(R)} runs; TPR gain {asum['tpr_gain']['median']:.3f}, FPR gain {asum['fpr_gain']['median']:.3f}")

# ------------------------------------------------------------------ relative reduction of non-detection between the versions
C1 = F['S1.city']['value']; ks = sorted(C1); g = {}
for s, a, b in (('all', 'om_v1', 'om_v2'), ('ge8', 'om_v1_ge8', 'om_v2_ge8'), ('ge12', 'om_v1_ge12', 'om_v2_ge12')):
    rr = {c: 1 - C1[c][b] / C1[c][a] for c in ks if C1[c].get(a) is not None and C1[c].get(b) is not None and C1[c][a] > 0}
    g[s] = dict(rel_reduction=st(list(rr.values())), om_v1=st([C1[c][a] for c in rr]), om_v2=st([C1[c][b] for c in rr]), n_cities=len(rr),
                n_half_or_more=int(sum(v >= 0.5 for v in rr.values())), argmin=min(rr, key=rr.get), argmax=max(rr, key=rr.get), per_city=rr)
ntot = sum(C1[c]['n'] for c in ks)
g['pooled'] = dict(n=int(ntot), det_v1=float(1 - sum(C1[c]['n'] * C1[c]['om_v1'] for c in ks) / ntot), det_v2=float(1 - sum(C1[c]['n'] * C1[c]['om_v2'] for c in ks) / ntot))
assert abs(g['pooled']['det_v2'] - F['S30.pooled']['value']['det_pooled']) < 1e-9 and ntot == F['S30.pooled']['value']['n']
fact('S34.version_gain', g,
     'relative reduction of non-detection from CHM v1 to CHM v2, 1 - om_v2 / om_v1, per city for all trees, trees >= 8 m and trees >= 12 m (summary over the cities), '
     'and the detection of both versions over all trees pooled', 'S1.city', 'C')
log(f"relative reduction: all {g['all']['rel_reduction']['median']:.3f}, >=8 m {g['ge8']['rel_reduction']['median']:.3f}, >=12 m {g['ge12']['rel_reduction']['median']:.3f}; pooled detection v1 {g['pooled']['det_v1']:.4f} v2 {g['pooled']['det_v2']:.4f}")
save()
