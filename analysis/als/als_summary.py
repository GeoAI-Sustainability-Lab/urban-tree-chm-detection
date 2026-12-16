"""Summarise the per-tree ALS sampling: presence (ALS max >= 2 m in 6 x 6 m and 10 x 10 m windows), CHM v1/v2 non-detection among
ALS-confirmed and ALS-unconfirmed trees, by inventory height class, with and without trees within 5 m of a building (nDSM includes
buildings); same definitions as the Los Angeles County 3DEP analysis (register S6.lidar)."""
import json, os, sys, gzip, io
import numpy as np, pandas as pd
sys.path.insert(0, './verify')
from vlib import nontree_mask  # noqa
CAN = 'project/results/cities'
OUT = 'data_root/als_out'
CITY = {'wellington': 'wellington', 'christchurch': 'christchurch', 'camden2018': 'camden', 'camden2020': 'camden', 'amsterdam': 'amsterdam',
        'bordeaux': 'bordeaux', 'paris': 'paris', 'lyon': 'lyon'}


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def summarise(run):
    city = CITY[run]; fn = f'{OUT}/{run}_parts.csv'
    if not os.path.exists(fn): return None
    P = pd.read_csv(fn).groupby('tree_idx').agg(max6=('max6', 'max'), max10=('max10', 'max')).reset_index()
    T = pd.read_csv(f'{CAN}/{city}_canyon.csv.gz', low_memory=False).reset_index().rename(columns={'index': 'tree_idx'})
    T = T.merge(P, on='tree_idx', how='left')
    T = T[T.height_m.between(1, 40) & T.v1_max5.notna() & T.v2_max5.notna()]
    if 'species' in T: T = T[~nontree_mask(T.species)]
    man = [json.loads(l) for l in open(f'{OUT}/{run}_manifest.jsonl')]
    S = T[T.max6.notna()].copy()
    S['pres6'] = S.max6 >= 2; S['pres10'] = S.max10 >= 2; S['m1'] = S.v1_max5 < 2; S['m2'] = S.v2_max5 < 2
    far = S.bld_dist > 5 if 'bld_dist' in S else pd.Series(True, index=S.index)
    r = dict(run=run, n_trees=int(len(T)), n_sampled=int(len(S)), n_tiles=len(man),
             present6=float(S.pres6.mean()), present10=float(S.pres10.mean()), present6_far5=float(S.pres6[far].mean()), n_far5=int(far.sum()),
             om_v1_all=float(S.m1.mean()), om_v2_all=float(S.m2.mean()),
             om_v1_confirmed=float(S.m1[S.pres6].mean()), om_v2_confirmed=float(S.m2[S.pres6].mean()),
             om_v2_unconfirmed=float(S.m2[~S.pres6].mean()) if (~S.pres6).any() else None,
             om_v2_confirmed_far5=float(S.m2[S.pres6 & far].mean()),
             r_inv_als=float(S[['height_m', 'max6']].corr().iloc[0, 1]))
    acq = [m.get('acq_start') for m in man if m.get('acq_start')]
    if acq: r['acq_range'] = [min(acq), max(m.get('acq_end') for m in man if m.get('acq_end'))]
    hc = pd.cut(S.height_m, [1, 4, 8, 12, 16, 40], right=False)
    r['by_height'] = {str(k): dict(n=int(len(g)), present6=float(g.pres6.mean()), om_v2_confirmed=float(g.m2[g.pres6].mean()) if g.pres6.any() else None,
                                   als_median=float(g.max6.median())) for k, g in S.groupby(hc, observed=True)}
    k = int(S.pres6.sum()); p, lo, hi = wilson(k, len(S)); r['present6_ci'] = [p, lo, hi]
    return r


if __name__ == '__main__':
    runs = sys.argv[1:] or list(CITY)
    res = [x for x in (summarise(r) for r in runs) if x]
    json.dump(res, open(f'{OUT}/als_summary.json', 'w'), indent=1)
    for x in res:
        print(f"{x['run']:12s} n={x['n_sampled']:>7,d}/{x['n_trees']:>7,d} tiles={x['n_tiles']:>4d} present6={x['present6']:.3f} (far5 {x['present6_far5']:.3f}) "
              f"om_v2 all={x['om_v2_all']:.3f} conf={x['om_v2_confirmed']:.3f} unconf={x['om_v2_unconfirmed'] if x['om_v2_unconfirmed'] is None else round(x['om_v2_unconfirmed'], 3)} "
              f"om_v1 conf={x['om_v1_confirmed']:.3f} r={x['r_inv_als']:.2f} {x.get('acq_range', '')}")
