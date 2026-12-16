# -*- coding: utf-8 -*-
"""Stage 19  Specificity of the detection rule and ground size of the sampling window (fact S19.specificity, class C).

Input: cities/<city>_ctrl.csv written by tools/gap_sample.py (CHM v2 window maxima m0..m8 for half-widths 0..8 pixels) at
  tree    : fixed-seed random sample of trees of the analysis population
  gap     : midpoints between a tree and its nearest registered tree 24-60 m away, no registered tree within 12 m
  nontree : inventory records labelled vacant planting site, stump or dead tree (vlib.NONTREE_LABELS)
  vacant  : Los Angeles County records with Status = 'Vacant' (dropped when the inventory was harvested)
The CHM grid is EPSG:3857 with 1.194 m Web Mercator pixels, so the ground pixel size is 1.194 * cos(latitude) and the
5 x 5 pixel window of the main analysis covers a different ground distance in every city.

Reported per city: ground pixel size and ground width of the 5-pixel window, the share of points with a window maximum >= 2 m
(the detection rule) for each window size and kind, the same share for a window of fixed ground width 5 m (linear interpolation
between the two neighbouring odd pixel widths), and the agreement of the re-read 5-pixel values with the stored ones.
Non-tree records: share meeting the rule, against trees of the same city standardised to the height-class mix of the records."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
from scipy.stats import spearmanr

PX = 1.194328566955879; K = 8; THR = 2.0; MIN_GAP = 100; MIN_NT = 100
log('stage 19  specificity of the detection rule')
per = {}; pooled = []
for c in CITIES:
    f = os.path.join(DATA, 'cities', f'{c}_ctrl.csv')
    D = pd.read_csv(f); T = load(c, keep_nontree=True).set_index('row'); P = T[~T.nontree]
    lat = float(P.lat.median()); gsd = PX * np.cos(np.radians(lat)); widths = (2 * np.arange(K + 1) + 1) * gsd
    tr = D[D.kind == 'tree']; gp = D[D.kind == 'gap']; nt = D[D.kind == 'nontree']; vc = D[D.kind == 'vacant']
    chk = D[D.kind.isin(['tree', 'nontree'])]
    same = float((chk.m2.values == T.loc[chk.row, 'v2'].values).mean())
    def rates(S): return [float((S[f'm{k}'] >= THR).mean()) for k in range(K + 1)] if len(S) else None
    def at_width(r, w):                       # share at a ground window of w metres, interpolated on the pixel-width grid
        return float(np.interp(w, widths, r)) if r is not None else None
    rt, rg = rates(tr), rates(gp)
    h = T.loc[tr.row, 'height_m'].values
    e = dict(lat=lat, gsd_m=float(gsd), window5px_m=float(5 * gsd), n_tree=int(len(tr)), n_gap=int(len(gp)), n_nontree=int(len(nt)), n_vacant=int(len(vc)),
             reread_equal=same, det_pop=float(1 - P.miss2.mean()),
             tree=rt, gap=rg if len(gp) >= MIN_GAP else None,
             tree_5px=rt[2], gap_5px=rg[2] if len(gp) >= MIN_GAP else None, tree_1px=rt[0], gap_1px=rg[0] if len(gp) >= MIN_GAP else None,
             tree_5m=at_width(rt, 5.0), gap_5m=at_width(rg, 5.0) if len(gp) >= MIN_GAP else None,
             tree_ge8_5px=float((tr.m2[h >= 8] >= THR).mean()) if (h >= 8).sum() >= 100 else None,
             tree_lt8_5px=float((tr.m2[h < 8] >= THR).mean()) if (h < 8).sum() >= 100 else None,
             tree_ge8_5m=float(np.interp(5.0, widths, [(tr[f'm{k}'][h >= 8] >= THR).mean() for k in range(K + 1)])) if (h >= 8).sum() >= 100 else None)
    if len(nt) >= MIN_NT:
        N = T[T.nontree]; share = N.hc.value_counts(normalize=True)
        det_cls = (1 - P.groupby('hc', observed=True).miss2.mean())
        e['nontree'] = dict(n=int(len(N)), det_5px=float(1 - N.miss2.mean()), det_1px=float((N.v2_pt >= THR).mean()), median_height=float(N.height_m.median()),
                            n_ge8=int((N.height_m >= 8).sum()),
                            tree_same_height_mix=float(sum(share.get(k, 0) * det_cls.get(k, np.nan) for k in share.index if share.get(k, 0) > 0)),
                            labels={str(k): int(v) for k, v in N.species.astype(str).str.strip().value_counts().items()})
    if len(vc):
        e['vacant'] = dict(n=int(len(vc)), n_valid=int(vc.m2.notna().sum()), det_5px=float((vc.m2.dropna() >= THR).mean()), det_1px=float((vc.m0.dropna() >= THR).mean()))
    # co-registration: 5 x 5 pixel detection of the sampled trees with the window moved by (dx, dy) pixels (tools/shift_sample.py)
    SF = pd.read_csv(os.path.join(DATA, 'cities', f'{c}_shift.csv')); assert (SF.row.values == tr.row.values).all()
    OFF = list(range(-8, 9, 2)); hs = T.loc[SF.row, 'height_m'].values >= 8
    G8 = np.array([[float((SF[f's_{dx}_{dy}'][hs] >= THR).mean()) for dx in OFF] for dy in OFF])
    iy, ix = np.unravel_index(G8.argmax(), G8.shape); far = np.array([[max(abs(dx), abs(dy)) >= 6 for dx in OFF] for dy in OFF])
    e['shift'] = dict(n_ge8=int(hs.sum()), zero=float(G8[4, 4]), best=float(G8.max()), best_dx_px=int(OFF[ix]), best_dy_px=int(OFF[iy]),
                      best_shift_m=float(np.hypot(OFF[ix], OFF[iy]) * gsd), far=float(G8[far].mean()), zero_equal_m2=float((SF['s_0_0'].values == tr.m2.values).mean()), grid=G8.round(4).tolist())
    per[c] = e
    pooled.append(pd.DataFrame(dict(city=c, kind=D.kind, **{f'w{k}': (2 * k + 1) * gsd for k in range(K + 1)}, **{f'd{k}': (D[f'm{k}'] >= THR).astype(float) for k in range(K + 1)})))
    log(f"{c}: gsd {gsd:.2f} m, 5 px = {5 * gsd:.2f} m, tree 5px {rt[2]:.3f} 5m {e['tree_5m']:.3f}, gap n {len(gp)} 5px {rg[2] if rg else float('nan'):.3f}, re-read equal {same:.4f}")
R = pd.DataFrame(per).T
G = R[R.gap_5px.notna()]
d5 = (R.tree_5m.astype(float) - R.tree_5px.astype(float)) * 100
rho = spearmanr(R.tree_5px.astype(float), R.tree_5m.astype(float)).statistic
rho8 = spearmanr(R.tree_ge8_5px.astype(float), R.tree_ge8_5m.astype(float)).statistic
def med(s): s = pd.Series(s).dropna().astype(float); return dict(median=float(s.median()), min=float(s.min()), max=float(s.max()), n=int(len(s)))
summ = dict(n_cities=int(len(R)), pixel_3857_m=PX, gsd=med(R.gsd_m), window5px=med(R.window5px_m),
            reread_equal_min=float(R.reread_equal.astype(float).min()),
            n_tree_points=int(R.n_tree.sum()), n_gap_points=int(G.n_gap.sum()), n_cities_gap=int(len(G)), min_gap=MIN_GAP,
            tree_5px=med(R.tree_5px), gap_5px=med(G.gap_5px), tree_1px=med(R.tree_1px), gap_1px=med(G.gap_1px),
            tree_minus_gap_5px=med((G.tree_5px.astype(float) - G.gap_5px.astype(float)) * 100),
            tree_ge8_minus_gap_5px=med((G.tree_ge8_5px.astype(float) - G.gap_5px.astype(float)) * 100),
            tree_lt8_minus_gap_5px=med((G.tree_lt8_5px.astype(float) - G.gap_5px.astype(float)) * 100),
            n_cities_tree_gt_gap=int((G.tree_5px.astype(float) > G.gap_5px.astype(float)).sum()),
            ratio_tree_gap_5px=med(G.tree_5px.astype(float) / G.gap_5px.astype(float)),
            by_width_median={str(k): dict(px=2 * k + 1, tree=float(np.median([per[c]['tree'][k] for c in per])),
                                          gap=float(np.median([per[c]['gap'][k] for c in G.index]))) for k in range(K + 1)},
            fixed5m=dict(tree_5m=med(R.tree_5m), diff_pp=med(d5), max_abs_diff_pp=float(d5.abs().max()), city_max_abs=str(d5.abs().idxmax()),
                         n_abs_gt2=int((d5.abs() > 2).sum()), rho_5px_5m=float(rho), rho_ge8_5px_5m=float(rho8),
                         gap_5m=med(G.gap_5m)),
            shift=dict(offsets_px=list(range(-8, 9, 2)), n_zero_is_best=int(sum(per[c]['shift']['best_dx_px'] == 0 and per[c]['shift']['best_dy_px'] == 0 for c in per)),
                       n_within_1pp=int(sum(per[c]['shift']['best'] - per[c]['shift']['zero'] <= 0.01 for c in per)),
                       gain_pp=med([(per[c]['shift']['best'] - per[c]['shift']['zero']) * 100 for c in per]), best_shift_m=med([per[c]['shift']['best_shift_m'] for c in per]),
                       zero_minus_far_pp=med([(per[c]['shift']['zero'] - per[c]['shift']['far']) * 100 for c in per]),
                       cities_gain_gt2=[c for c in per if per[c]['shift']['best'] - per[c]['shift']['zero'] > 0.02]),
            nontree_total=int(sum(per[c]['n_nontree'] for c in per)), nontree_by_city={c: per[c]['n_nontree'] for c in per if per[c]['n_nontree']})
log(f"gap 5px median {summ['gap_5px']['median']:.3f} ({summ['n_cities_gap']} cities), tree {summ['tree_5px']['median']:.3f}; fixed 5 m: rho {rho:.3f}, max |diff| {summ['fixed5m']['max_abs_diff_pp']:.1f} pp in {summ['fixed5m']['city_max_abs']}")
log(f"shift: {summ['shift']}")
for c in per:
    if 'nontree' in per[c]: log(f"{c} non-tree: {per[c]['nontree']}")
    if 'vacant' in per[c]: log(f"{c} vacant: {per[c]['vacant']}")
fact('S19.specificity', dict(per_city=per, summary=summ),
     'CHM v2 at control positions: share with window maximum >= 2 m for square windows of 1 to 17 pixels at sampled trees, at gap midpoints '
     '(tree pairs 24-60 m apart, no registered tree within 12 m), at inventory records labelled as non-tree and at Los Angeles County vacant planting sites; '
     'ground pixel size 1.194 m x cos(latitude); *_5m = share for a window of 5 m ground width by linear interpolation over the pixel widths; '
     'tree_same_height_mix = detection of the trees of the same city standardised to the height-class mix of the non-tree records',
     'cities/<city>_ctrl.csv (tools/gap_sample.py; public CHM v2 tiles), canyon tables, dl/cities/lacounty_raw', 'C',
     note='tree and gap points are fixed-seed random samples (seed 20261111, up to 4,000 per city); gap statistics only for cities with >= 100 gap points')
save()
