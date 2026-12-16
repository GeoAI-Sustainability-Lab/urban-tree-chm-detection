# -*- coding: utf-8 -*-
"""Stage 18  Height composition and city-level height bias (fact S18.heightmix, class C: the point values are deterministic
functions of register facts, the confidence intervals come from a seeded percentile bootstrap over cities).

Derived only from register facts already verified in stages 1 and 7:
  S7.city  per-city CHM v1 / v2 height errors of detected trees (bias, r, slope bounds, bias by inventory height class)
  S1.city  per-city inventory composition (median inventory height, share of trees >= 12 m)
for the cities whose inventory records numeric heights (htype == 'm').

Computed:
  * sign of the v2 bias in the 1-4 m and 20-40 m classes, city by city
  * v2 minus v1 mean bias, city by city
  * Spearman rank correlation of the city v2 mean bias with the share of trees >= 12 m and with the median inventory
    height, with a percentile bootstrap over cities (fixed seed)
  * for each city, the number of height classes in which its v2 bias lies above / below the median of that class
    across cities (classes with a value for at least 10 cities)
Used in Section 4.4 and Table 1 (bold values)."""
import os, sys, json
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

SEED = 20261108; B = 4000; MIN_CITIES = 10
R = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
S7 = R['S7.city']['value']; S1 = R['S1.city']['value']
num = sorted(c for c in S7 if S7[c]['htype'] == 'm')
CL = ['1-4', '4-8', '8-12', '12-16', '16-20', '20-40']
bias2 = np.array([S7[c]['v2']['bias'] for c in num]); bias1 = np.array([S7[c]['v1']['bias'] for c in num])
s12 = np.array([S1[c]['share_ge12'] for c in num]); mh = np.array([S1[c]['median_height'] for c in num], float)
shift = bias2 - bias1

def boot_rho(x, y):
    rng = np.random.default_rng(SEED); n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.unique(x[i]).size < 3 or np.unique(y[i]).size < 3: continue
        out.append(spearmanr(x[i], y[i]).statistic)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), len(out)

rho12 = spearmanr(bias2, s12); lo12, hi12, nb12 = boot_rho(bias2, s12)
rhom = spearmanr(bias2, mh); lom, him, nbm = boot_rho(bias2, mh)

cls = {k: {c: S7[c]['v2']['by_class'].get(k) for c in num if S7[c]['v2']['by_class'].get(k) is not None} for k in CL}
med = {k: float(np.median(list(v.values()))) for k, v in cls.items() if len(v) >= MIN_CITIES}
rel = {c: dict(above=sum(1 for k in med if c in cls[k] and cls[k][c] > med[k]),
               below=sum(1 for k in med if c in cls[k] and cls[k][c] < med[k]),
               n_classes=sum(1 for k in med if c in cls[k])) for c in num}

summ = dict(
    n_cities=len(num), cities=num, min_cities_class=MIN_CITIES, boot_seed=SEED, boot_draws=B,
    pos_1_4=sum(1 for c in num if (cls['1-4'].get(c) or 0) > 0), n_1_4=len(cls['1-4']),
    neg_20_40=sum(1 for c in cls['20-40'] if cls['20-40'][c] < 0), n_20_40=len(cls['20-40']),
    shift_min=float(shift.min()), shift_max=float(shift.max()), shift_positive=int((shift > 0).sum()),
    rho_share12=dict(rho=float(rho12.statistic), p=float(rho12.pvalue), lo=lo12, hi=hi12, draws=nb12),
    rho_median_height=dict(rho=float(rhom.statistic), p=float(rhom.pvalue), lo=lom, hi=him, draws=nbm),
    class_median=med, class_position=rel,
    per_city={c: dict(bias_v2=float(S7[c]['v2']['bias']), bias_v1=float(S7[c]['v1']['bias']), shift=float(S7[c]['v2']['bias'] - S7[c]['v1']['bias']),
                      r_v2=float(S7[c]['v2']['r']), slope_upper=float(S7[c]['v2']['slope_upper']),
                      share_ge12=float(S1[c]['share_ge12']), median_height=float(S1[c]['median_height']),
                      by_class=S7[c]['v2']['by_class']) for c in num},
    low_r=[c for c in num if S7[c]['v2']['r'] < 0.2],
    extreme_bias=dict(most_negative=[c for c in sorted(num, key=lambda c: S7[c]['v2']['bias'])[:3]],
                      positive_above_2=[c for c in num if S7[c]['v2']['bias'] > 2]))
for k in ('pos_1_4', 'neg_20_40', 'shift_positive'): log(f'{k}: {summ[k]}')
log(f"rho(bias_v2, share>=12 m) = {summ['rho_share12']['rho']:.3f} ({lo12:.3f}-{hi12:.3f}), p = {summ['rho_share12']['p']:.4f}")
log(f"rho(bias_v2, median height) = {summ['rho_median_height']['rho']:.3f} ({lom:.3f}-{him:.3f})")
log(f"low r: {summ['low_r']}  extremes: {summ['extreme_bias']}")
log(json.dumps({c: rel[c] for c in ('hongkong', 'lyon', 'berlin', 'camden', 'bogota')}))
fact('S18.heightmix', dict(summary=summ),
     'City-level CHM v2 height bias of detected trees against the inventory height composition (numeric-height cities): '
     'sign of the class biases, v2 minus v1 shift, Spearman correlation of the city bias with the share of trees >= 12 m and with the '
     'median inventory height (percentile bootstrap over cities), and the position of each city relative to the cross-city median in each height class.',
     'outputs/verified_facts.json (S7.city, S1.city)', 'C', note=f'point values deterministic; percentile bootstrap over cities, seed {SEED}, {B} draws; classes with >= {MIN_CITIES} cities')
save()
