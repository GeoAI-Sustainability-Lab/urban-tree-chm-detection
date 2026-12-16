# -*- coding: utf-8 -*-
"""Stage 1: analysis population and omission by city, CHM version and height class (deterministic, class B).
Also writes outputs/city_long.parquet-like CSV caches used by later stages and figures."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *

log('stage 1  omission by city')
rows = {}; curves = {}; ntot = 0
for c in CITIES:
    T = load(c); n = len(T)
    if n < 5000:
        log(f'{c} excluded n={n}'); continue
    ntot += n
    T['lh'] = leaf(T)
    big8, big12 = T.height_m >= 8, T.height_m >= 12
    vc = T.blk.value_counts()
    r = dict(name=META[c][0], region=META[c][1], height_type=META[c][2], scope=META[c][3], n=n,
             lat=float(T.lat.median()), lon=float(T.lon.median()), median_height=float(T.height_m.median()),
             share_ge8=float(big8.mean()), share_ge12=float(big12.mean()),
             acq_main=str(vc.index[0]), acq_main_share=float(vc.iloc[0] / n),
             acq_months=sorted(int(m) for m in T.acq_month.dropna().unique()),
             acq_years=[int(T.acq_year.min()), int(T.acq_year.max())],
             blocks_ge3000={k: int(v) for k, v in vc[vc >= 3000].items()},
             leafoff_share=float(T.leafoff.mean()), sun_el_median=float(T.sun_el.median()),
             leaf_share={k: float((T.lh == k).mean()) for k in 'DESU'},
             decid_share_classified=float((T.lh == 'D').sum() / max(T.lh.isin(['D', 'E']).sum(), 1)),
             shaded_share=float(T.shaded.mean()), anti_share=float(T.shaded_anti.mean()),
             median_hw=float(T.hw.median()))
    for v in ('1', '2'):
        m = T[f'miss{v}']
        r[f'om_v{v}'] = float(m.mean()); r[f'om_v{v}_ge8'] = float(m[big8].mean()); r[f'om_v{v}_ge12'] = float(m[big12].mean()) if big12.sum() >= 100 else None
        r[f'n_ge8'] = int(big8.sum()); r['n_ge12'] = int(big12.sum())
    g = T.groupby('hc', observed=True)
    curves[c] = {str(k): dict(n=int(len(x)), om_v1=float(x.miss1.mean()), om_v2=float(x.miss2.mean())) for k, x in g}
    rows[c] = r
    log(f"{c}: n={n} v1 {r['om_v1']:.3f} v2 {r['om_v2']:.3f} v2>=12 {r['om_v2_ge12']}")

fact('S1.city', rows, 'per-city analysis population and omission; om_vK = share of trees with CHM vK max(5x5 m) < 2 m; _ge8/_ge12 restrict to inventory height >= 8/12 m (ge12 reported when >= 100 trees); leaf_share over leafhabit classes D/E/S/U; decid_share_classified = D/(D+E)',
     'cities/<city>_canyon.csv, trees_canyon.csv', 'B')
fact('S1.height_curves', curves, 'omission by inventory height class (1-4,4-8,8-12,12-16,16-20,20-40 m) per city and CHM version', 'same', 'B')
C = pd.DataFrame(rows).T
lo = C.leafoff_share.astype(float) > 0.5
street = C.scope == 'street'
def rng(s): s = s.astype(float).dropna(); return dict(min=float(s.min()), max=float(s.max()), median=float(s.median()), n=int(len(s)), argmin=str(s.idxmin()), argmax=str(s.idxmax()))
summ = dict(n_trees=int(ntot), n_cities=int(len(C)), n_street_cities=int(street.sum()),
            om_v1_all=rng(C.om_v1), om_v2_all=rng(C.om_v2), om_v2_ge12_all=rng(C.om_v2_ge12),
            om_v2_ge12_street=rng(C.om_v2_ge12[street]), om_v2_ge8_street=rng(C.om_v2_ge8[street]),
            om_v2_ge12_leafoff=rng(C.om_v2_ge12[lo]), om_v2_ge12_leafon=rng(C.om_v2_ge12[~lo]),
            om_v2_ge12_leafon_street=rng(C.om_v2_ge12[~lo & street]),
            leafoff_cities=sorted(C.index[lo]), v2_lower_than_v1_all=bool((C.om_v2 < C.om_v1).all()),
            v2_minus_v1_median=float((C.om_v2 - C.om_v1).astype(float).median()),
            n_years=[int(min(r['acq_years'][0] for r in rows.values())), int(max(r['acq_years'][1] for r in rows.values()))])
fact('S1.summary', summ, 'cross-city summaries of S1.city; leaf-off city = more than half of its trees in leaf-off blocks (calendar rule); street = inventory restricted to street trees', 'S1.city', 'B')
# monotonicity of v2 curves
mono = {}
for c, cu in curves.items():
    s = [cu[k]['om_v2'] for k in HC_LAB if k in cu and cu[k]['n'] >= 100]
    mono[c] = dict(monotone_decreasing=bool(all(a >= b for a, b in zip(s, s[1:]))), first=s[0], last=s[-1], min=min(s))
fact('S1.curve_shape', mono, 'whether v2 omission decreases over consecutive height classes with >= 100 trees', 'S1.height_curves', 'B')
save()
