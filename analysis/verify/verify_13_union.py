# -*- coding: utf-8 -*-
"""Stage 13  Can the two CHM versions compensate for each other? (fact S13.union, class A)
For every city: omission under v1, under v2, under the union (tree counted as omitted only when both window maxima < 2 m),
for all trees and for trees >= 8 m and >= 12 m; and the share of trees whose v1 and v2 acquisition months differ
(both versions are derived from the same Maxar scenes, so the dates are expected to coincide)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

per = {}
for c in CITIES:
    T = load(c, cols_extra=('v2_acq',))
    e = {}
    for lab, sel in (('all', np.ones(len(T), bool)), ('ge8', (T.height_m >= 8).values), ('ge12', (T.height_m >= 12).values)):
        S = T[sel]
        if len(S) == 0: continue
        both = ((S.v1 < 2) & (S.v2 < 2)).mean()
        e[lab] = dict(n=int(len(S)), om_v1=float((S.v1 < 2).mean()), om_v2=float((S.v2 < 2).mean()), om_union=float(both),
                      gain_pp=float(((S.v2 < 2).mean() - both) * 100), gain_rel=float(((S.v2 < 2).mean() - both) / (S.v2 < 2).mean()) if (S.v2 < 2).mean() > 0 else None)
    if 'v2_acq' in T:
        m1 = pd.to_datetime(T.acq, errors='coerce').dt.to_period('M'); m2 = pd.to_datetime(T.v2_acq, errors='coerce').dt.to_period('M')
        e['share_month_differs'] = float((m1 != m2).mean())
    per[c] = e
    log(f'{c}: v2 {e["all"]["om_v2"]:.3f} union {e["all"]["om_union"]:.3f} gain {e["all"]["gain_pp"]:.1f} pp; month differs {e.get("share_month_differs", float("nan")):.3f}')
g_all = [per[c]['all']['gain_pp'] for c in per]; g_rel = [per[c]['all']['gain_rel'] for c in per]
g8 = [per[c]['ge8']['gain_pp'] for c in per if 'ge8' in per[c]]
summ = dict(n_cities=len(per), gain_pp_all=dict(median=float(np.median(g_all)), min=float(np.min(g_all)), max=float(np.max(g_all)), argmax=max(per, key=lambda c: per[c]['all']['gain_pp'])),
            gain_rel_all=dict(median=float(np.median(g_rel)), min=float(np.min(g_rel)), max=float(np.max(g_rel))),
            gain_pp_ge8=dict(median=float(np.median(g8)), min=float(np.min(g8)), max=float(np.max(g8))),
            share_month_differs_max=float(max(per[c].get('share_month_differs', 0) for c in per)))
fact('S13.union', dict(summary=summ, per_city=per),
     'Omission (window maximum < 2 m) under v1, v2 and their union per city and height stratum; gain = v2 omission minus union omission; '
     'share of trees whose v1 and v2 acquisition months differ.', 'city tables via vlib.load (cities/*_canyon.csv + *_trees_chm.csv)', 'A',
     note='Taipei: v2_acq is not carried by vlib.load; checked directly in cities/taipei_trees_chm.csv, v1 and v2 acquisition months differ for 0.0 of trees.')
save(); log(str(summ))
