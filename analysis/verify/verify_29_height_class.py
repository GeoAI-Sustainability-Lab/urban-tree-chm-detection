# -*- coding: utf-8 -*-
"""Stage 29  CHM v2 detection by inventory height class across the cities (fact S29.height_class, class B; Fig. 7c, Results 3.7).

Detection = CHM v2 maximum in the 5 x 5 pixel window >= 2 m (miss2 == 0), per city and inventory height class
(1-4, 4-8, 8-12, 12-16, 16-20, 20-40 m; vlib.HC_BINS). Each per-city value is recomputed from the city table and checked
against S1.height_curves of stage 01 (same population, same classes). Cross-city summaries use the cities with at least
100 trees in the class: number of cities, median, quartiles, minimum and maximum, with the cities at the extremes.
usage: python3 code/run_stage.py verify/verify_29_height_class.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

MIN_N = 100
log('stage 29  CHM v2 detection by inventory height class across cities')
S1 = json.load(open(os.path.join(os.path.dirname(REGISTER), 'verify_01_omission.json'), encoding='utf-8'))['facts']['S1.height_curves']['value']

per = {}
for c in CITIES:
    T = load(c)
    g = T.groupby('hc', observed=True)
    per[c] = {str(k): dict(n=int(len(x)), det_v2=float(1 - x.miss2.mean())) for k, x in g}
    for k, e in per[c].items():
        ref = S1[c][k]
        assert e['n'] == ref['n'] and abs((1 - e['det_v2']) - ref['om_v2']) < 1e-12, (c, k, e, ref)
    log(f"{c}: " + ', '.join(f"{k} {e['det_v2']:.3f} (n={e['n']})" for k, e in per[c].items()))

summary = {}
for k in HC_LAB:
    cs = [c for c in CITIES if k in per[c] and per[c][k]['n'] >= MIN_N]
    v = np.array([per[c][k]['det_v2'] for c in cs])
    summary[k] = dict(n_cities=len(cs), median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                      min=float(v.min()), max=float(v.max()), argmin=cs[int(v.argmin())], argmax=cs[int(v.argmax())])
    log(f"class {k}: {len(cs)} cities, median {summary[k]['median']:.4f} (IQR {summary[k]['q1']:.4f}-{summary[k]['q3']:.4f}), "
        f"min {summary[k]['min']:.4f} {summary[k]['argmin']}, max {summary[k]['max']:.4f} {summary[k]['argmax']}")
med = [summary[k]['median'] for k in HC_LAB]
assert all(a < b for a, b in zip(med, med[1:])), med          # the median rises over the six classes

fact('S29.height_class', dict(per_city=per, summary=summary, min_trees=MIN_N),
     'CHM v2 detection (window maximum >= 2 m) by inventory height class (1-4, 4-8, 8-12, 12-16, 16-20, 20-40 m) per city; summary over the cities '
     f'with >= {MIN_N} trees in the class (median, quartiles, extremes); per-city values equal 1 - om_v2 of S1.height_curves',
     'cities/<city>_canyon.csv (vlib.load), S1.height_curves', 'B')
save()
