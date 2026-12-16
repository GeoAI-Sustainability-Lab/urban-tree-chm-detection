# -*- coding: utf-8 -*-
"""Stage 24 (v22, 2026-11-18): crown-size detection function revisited from the stage-19 and stage-20 facts.

All inputs are register facts (S19.specificity per-city window curves and gap-midpoint rates, S20.crown per-city crown-bin
detection rates); no new imagery or inventory data are read.

(a) S24.crown_gsd   Spearman correlation between the per-city crown diameter at 50% CHM v2 detection (isotonic, S20) and the
                    ground sampling distance of the Web-Mercator tiles (S19/S20), plus the correlation of the gap-midpoint rate
                    with detection in the smallest crown class.
(b) S24.crown_adj   Background-adjusted crown-bin detection p' = (p - g) / (1 - g), with g the city's gap-midpoint rate (the
                    control-rate correction of Abbott 1925, doi:10.1093/jee/18.2.265a). Per city, bin rates are made monotone
                    with weighted isotonic regression on the bin midpoints and the crown diameter at 50% (and 90%) detection
                    is found by linear interpolation, for the raw and the adjusted rates with the same procedure.
(c) S24.crown_gain  CHM v2 minus v1 detection by crown class (percentage points), city medians.
(d) S24.crown_area  Share of CHM v2 undetected trees among all trees and among the summed crown area, crown area per class
                    taken as a circle with the class midpoint diameter (14-40 m class at 14 m, sensitivity at 20 m).
(e) S24.window      Per-city window-width curves: cities where trees exceed gap midpoints at every width, best width.
"""
import json, os
import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = {}
for f in ('verify_19_specificity.json', 'verify_20_crown.json'):
    F.update(json.load(open(os.path.join(MS, 'outputs', 'facts', f), encoding='utf-8'))['facts'])
SP = F['S19.specificity']['value']['per_city']
CR = F['S20.crown']['value']['per_city']
BINS = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-14', '14-40']
MID = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 12.0, 14.0])          # class midpoints; the open 14-40 m class at its lower edge
MID_ALT = MID.copy(); MID_ALT[-1] = 20.0
log = []

def med(v): return float(np.median(v))
def summ(v):
    v = np.asarray([x for x in v if x is not None], float)
    return dict(n=int(len(v)), median=med(v), min=float(v.min()), max=float(v.max()), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None)

def crossing(x, p, w, level):
    """smallest crown diameter where the weighted isotonic fit of p on x reaches level (linear interpolation between midpoints)"""
    q = IsotonicRegression(increasing=True).fit(x, p, sample_weight=w).predict(x)
    if q[0] >= level: return float(x[0]), True, q.tolist()               # already above the level in the first class (left-censored)
    for i in range(1, len(x)):
        if q[i] >= level:
            return float(x[i - 1] + (level - q[i - 1]) * (x[i] - x[i - 1]) / (q[i] - q[i - 1])), False, q.tolist()
    return None, False, q.tolist()                                        # not reached within the classes

# ---------------- (a) crown diameter at 50% detection against ground sampling distance
cities = sorted(c for c in CR if CR[c].get('c50') is not None)
c50 = np.array([CR[c]['c50'] for c in cities]); gsd = np.array([CR[c]['gsd_m'] for c in cities])
rho, p = spearmanr(gsd, c50)
gc = [c for c in cities if SP[c]['gap_5px'] is not None]
g = np.array([SP[c]['gap_5px'] for c in gc]); d02 = np.array([CR[c]['by_bin']['0-2']['det_v2'] for c in gc])
rho_g, p_g = spearmanr(g, d02); rho_gc, p_gc = spearmanr(g, [CR[c]['c50'] for c in gc])
crown_gsd = dict(n=len(cities), cities=cities, rho=float(rho), p=float(p), gsd_min=float(gsd.min()), gsd_max=float(gsd.max()),
                 window_min=float(5 * gsd.min()), window_max=float(5 * gsd.max()),
                 gap_vs_det02=dict(n=len(gc), rho=float(rho_g), p=float(p_g)), gap_vs_c50=dict(n=len(gc), rho=float(rho_gc), p=float(p_gc)),
                 per_city={c: dict(gsd_m=CR[c]['gsd_m'], window5px_m=5 * CR[c]['gsd_m'], c50=CR[c]['c50'], gap_5px=SP[c]['gap_5px']) for c in cities})
log.append(f"S24.crown_gsd: Spearman c50 vs GSD rho {rho:.3f} p {p:.3f} (n {len(cities)}); gap rate vs 0-2 m detection rho {rho_g:.3f} p {p_g:.3f} (n {len(gc)})")

# ---------------- (b) background-adjusted detection function
per = {}
for c in gc:
    b = CR[c]['by_bin']; gg = SP[c]['gap_5px']
    ks = [k for k in BINS if k in b and b[k]['n'] >= 100]
    x = np.array([MID[BINS.index(k)] for k in ks]); w = np.array([b[k]['n'] for k in ks], float)
    pr = np.array([b[k]['det_v2'] for k in ks]); pa = (pr - gg) / (1 - gg)
    r50, cens_r, qr = crossing(x, pr, w, 0.5); a50, cens_a, qa = crossing(x, pa, w, 0.5)
    r90, _, _ = crossing(x, pr, w, 0.9); a90, _, _ = crossing(x, pa, w, 0.9)
    per[c] = dict(gap_5px=gg, bins=ks, raw=pr.tolist(), adj=pa.tolist(), raw_iso=qr, adj_iso=qa,
                  c50_raw=r50, c50_raw_left_censored=cens_r, c50_adj=a50, c50_adj_left_censored=cens_a, c90_raw=r90, c90_adj=a90,
                  c50_isotonic_tree_level=CR[c]['c50'])
def bin_median(key):
    out = {}
    for k in BINS:
        v = [per[c][key][per[c]['bins'].index(k)] for c in per if k in per[c]['bins']]
        if v: out[k] = dict(n=len(v), median=med(v), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))
    return out
r50s = [per[c]['c50_raw'] for c in per]; a50s = [per[c]['c50_adj'] for c in per]
diff_iso = [abs(per[c]['c50_raw'] - per[c]['c50_isotonic_tree_level']) for c in per]
crown_adj = dict(n_cities=len(per), cities=sorted(per), per_city=per, by_bin_raw=bin_median('raw'), by_bin_adj=bin_median('adj'),
                 c50_raw=summ(r50s), c50_adj=summ(a50s),
                 cv_raw=float(np.std(r50s, ddof=1) / np.mean(r50s)), cv_adj=float(np.std(a50s, ddof=1) / np.mean(a50s)),
                 c50_shift=summ([a - r for a, r in zip(a50s, r50s)]),
                 n_left_censored_raw=sum(per[c]['c50_raw_left_censored'] for c in per), n_left_censored_adj=sum(per[c]['c50_adj_left_censored'] for c in per),
                 c90_adj_not_reached=sorted(c for c in per if per[c]['c90_adj'] is None),
                 c90_adj=summ([per[c]['c90_adj'] for c in per if per[c]['c90_adj'] is not None]),
                 max_abs_diff_bin_vs_isotonic=float(max(diff_iso)), median_abs_diff_bin_vs_isotonic=med(diff_iso),
                 largest_shift=max(per, key=lambda c: per[c]['c50_adj'] - per[c]['c50_raw']))
log.append(f"S24.crown_adj: {len(per)} cities; c50 raw (bin interpolation) median {np.median(r50s):.2f} m, adjusted {np.median(a50s):.2f} m; "
           f"CV {crown_adj['cv_raw']:.2f} -> {crown_adj['cv_adj']:.2f}; bin vs tree-level isotonic c50 median |diff| {med(diff_iso):.2f} m")

# ---------------- (c) v2 minus v1 by crown class
gain = {}
for k in BINS:
    v = [(CR[c]['by_bin'][k]['det_v2'] - CR[c]['by_bin'][k]['det_v1']) * 100 for c in cities if k in CR[c]['by_bin'] and CR[c]['by_bin'][k]['n'] >= 100]
    if v: gain[k] = dict(n=len(v), median=med(v), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), min=float(min(v)), max=float(max(v)))
kmax = max(gain, key=lambda k: gain[k]['median'])
crown_gain = dict(by_bin=gain, bin_max=kmax, n_cities=len(cities),
                  per_city={c: {k: (CR[c]['by_bin'][k]['det_v2'] - CR[c]['by_bin'][k]['det_v1']) * 100 for k in BINS if k in CR[c]['by_bin'] and CR[c]['by_bin'][k]['n'] >= 100} for c in cities},
                  n_cities_peak_2_6=sum(1 for c in cities if max((k for k in BINS if k in CR[c]['by_bin'] and CR[c]['by_bin'][k]['n'] >= 100),
                                                               key=lambda k: CR[c]['by_bin'][k]['det_v2'] - CR[c]['by_bin'][k]['det_v1']) in ('2-4', '4-6')))
log.append(f"S24.crown_gain: v2-v1 by crown class, largest city-median gain in {kmax} ({gain[kmax]['median']:.1f} pp)")

# ---------------- (d) crown-area share of undetected trees
area = {}
for c in cities:
    b = CR[c]['by_bin']; ks = [k for k in BINS if k in b]
    nn = np.array([b[k]['n'] for k in ks], float); un = np.array([1 - b[k]['det_v2'] for k in ks])
    def share(mid): a = np.pi * (np.array([mid[BINS.index(k)] for k in ks]) / 2) ** 2; return float((nn * un * a).sum() / (nn * a).sum())
    area[c] = dict(n=int(nn.sum()), share_count=float((nn * un).sum() / nn.sum()), share_area=share(MID), share_area_alt20=share(MID_ALT),
                   share_undetected_lt4=float((nn * un)[[ks.index(k) for k in ('0-2', '2-4') if k in ks]].sum() / (nn * un).sum()))
sc = [area[c]['share_count'] for c in cities]; sa = [area[c]['share_area'] for c in cities]; sa20 = [area[c]['share_area_alt20'] for c in cities]
crown_area = dict(n_cities=len(cities), per_city=area, share_count=summ(sc), share_area=summ(sa), share_area_alt20=summ(sa20),
                  n_area_lt_count=sum(1 for c in cities if area[c]['share_area'] < area[c]['share_count']),
                  ratio_area_to_count=summ([a / b for a, b in zip(sa, sc)]), share_undetected_lt4=summ([area[c]['share_undetected_lt4'] for c in cities]),
                  city_max_area=max(cities, key=lambda c: area[c]['share_area']), city_max_count=max(cities, key=lambda c: area[c]['share_count']))
log.append(f"S24.crown_area: undetected share median {np.median(sc):.3f} of trees, {np.median(sa):.3f} of crown area (20 m open class {np.median(sa20):.3f})")

# ---------------- (e) window-width curves
px = [2 * k + 1 for k in range(9)]
wc = [c for c in SP if SP[c]['gap'] is not None]
best = {c: px[int(np.argmax(np.array(SP[c]['tree']) - np.array(SP[c]['gap'])))] for c in wc}
window = dict(n_cities=len(wc), n_tree_gt_gap_all_widths=sum(1 for c in wc if all(t > s for t, s in zip(SP[c]['tree'], SP[c]['gap']))),
              best_width_px=dict(median=med(list(best.values())), min=min(best.values()), max=max(best.values()),
                                 counts={str(k): sum(1 for v in best.values() if v == k) for k in px}), per_city_best_px=best)
log.append(f"S24.window: trees above gap midpoints at all nine widths in {window['n_tree_gt_gap_all_widths']}/{len(wc)} cities; best width median {window['best_width_px']['median']} px")

out = {'S24.crown_gsd': dict(value=crown_gsd, source='S19.specificity, S20.crown'),
       'S24.crown_adj': dict(value=crown_adj, source='S19.specificity, S20.crown; Abbott (1925) control-rate correction'),
       'S24.crown_gain': dict(value=crown_gain, source='S20.crown'),
       'S24.crown_area': dict(value=crown_area, source='S20.crown'),
       'S24.window': dict(value=window, source='S19.specificity')}
json.dump({'facts': out, 'log': log}, open(os.path.join(MS, 'outputs', 'facts', 'verify_24_v22.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n'.join(log))
