#!/usr/bin/env python3 -I
"""Step 1 - evidence for the meaning and unit of every crown field, taken from the raw data themselves.

Usage (from tools/crown):   python3 -I 01_profile_crown.py > profile_crown.log
Read-only apart from tools/crown/crown_profile.json (numbers quoted in cities/crown_SOURCES.md).

For each field the profile is computed on the raw records the std script kept (the population the canyon
table was drawn from).  Heights are the std heights in metres.  The tests are:
  * value range and percentiles in the native unit; zeros, negatives, blanks, values above 40 m
  * crown / height ratio and Spearman correlation with height under the stated unit, and - where another
    unit or another meaning is conceivable - under that alternative, so that the alternative can be
    rejected on the numbers
  * city-specific checks (Lyon diameter = 2 x radius, Camden spread vs crown, Wien code vs label,
    Tokyo 23-ku vs Tama, Taichung area vs diameter, Los Angeles feet vs metres, Wellington csr)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import crown_lib as L

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)
pd.set_option('display.max_rows', 200)
OUT = {}


def tonum(s):
    return pd.to_numeric(s.astype(str).str.strip().replace('', np.nan), errors='coerce')


def spearman(a, b):
    m = a.notna() & b.notna()
    return float(a[m].rank().corr(b[m].rank())) if m.sum() > 2 else None


def numeric_profile(label, raw, h, factor=1.0, unit='m'):
    """raw: strings in the native unit; h: height in m; factor: native unit -> metres."""
    v = tonum(raw)
    blank = raw.astype(str).str.strip() == ''
    cm = v * factor
    ok = (cm > 0) & (cm <= L.MAX_CROWN_M) & (h > 0)
    q = (cm / h)[ok]
    vc = v[v.notna()].value_counts()
    d = dict(
        n=int(len(v)), blank=int(blank.sum()), unparsable=int((v.isna() & ~blank).sum()), zero=int((v == 0).sum()),
        negative=int((v < 0).sum()), gt40m=int((cm > L.MAX_CROWN_M).sum()),
        valid=int(((cm > 0) & (cm <= L.MAX_CROWN_M)).sum()),
        native_unit=unit,
        pct={k: float(v[v > 0].quantile(p)) for k, p in [('p01', .01), ('p05', .05), ('p25', .25), ('p50', .5),
                                                         ('p75', .75), ('p95', .95), ('p99', .99)]},
        max=float(v.max()), share_integer=float((v[v > 0] % 1 == 0).mean()),
        share_mult5=float((v[v > 0] % 5 == 0).mean()),
        top=[[float(i), int(c), round(c / max(int((v > 0).sum()), 1), 4)] for i, c in vc[vc.index > 0].head(6).items()],
        ratio_median=float(q.median()), ratio_q25=float(q.quantile(.25)), ratio_q75=float(q.quantile(.75)),
        share_crown_gt_height=float((cm[ok] > h[ok]).mean()), spearman_height=spearman(cm.where(ok), h.where(ok)),
        n_ratio=int(ok.sum()),
    )
    print(f"\n--- {label}  [native unit: {unit}, factor to m: {factor}]")
    print(f"    records {d['n']}: blank {d['blank']}, unparsable {d['unparsable']}, zero {d['zero']}, negative {d['negative']}, "
          f">40 m {d['gt40m']}, valid {d['valid']}")
    print(f"    native percentiles (values > 0): {d['pct']}  max {d['max']}")
    print(f"    share integer {d['share_integer']:.3f}, share multiple of 5 {d['share_mult5']:.3f}; most frequent {d['top']}")
    print(f"    crown_m / height_m: median {d['ratio_median']:.3f} (IQR {d['ratio_q25']:.3f}-{d['ratio_q75']:.3f}), "
          f"crown > height in {d['share_crown_gt_height']:.3%}; Spearman(crown, height) {d['spearman_height']:.3f} (n={d['n_ratio']})")
    return d


def class_profile(label, raw, h, mapping):
    vc = raw.value_counts(dropna=False)
    cm = raw.map(mapping).astype(float)
    ok = cm.notna() & (h > 0)
    med_h = pd.DataFrame({'c': raw, 'h': h}).groupby('c').h.agg(['size', 'median'])
    d = dict(n=int(len(raw)), labels={str(k): int(v) for k, v in vc.items()},
             mapped=int(cm.notna().sum()), ratio_median=float((cm / h)[ok].median()),
             spearman_height=spearman(cm.where(ok), h.where(ok)),
             median_height_by_class={str(k): [int(r['size']), None if r['median'] != r['median'] else float(r['median'])]
                                     for k, r in med_h.iterrows()})
    print(f"\n--- {label}")
    print(f"    labels: {d['labels']}")
    print(f"    mapping used: {mapping}")
    print(f"    median std height (m) per label [n, median]: {d['median_height_by_class']}")
    print(f"    midpoint / height: median {d['ratio_median']:.3f}; Spearman(midpoint, height) {d['spearman_height']:.3f}")
    return d


def std(city):
    R = L.CITIES[city]['load']()
    print(f"\n==================== {city}: raw records {len(R)}, kept by the std script {int(R.in_std.sum())}")
    return R[R.in_std].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ cities
R = std('berlin')
OUT['berlin'] = {'all': numeric_profile('berlin kronedurch (all)', R.crown_raw, R.h_std)}
for lay in ('strassenbaeume', 'anlagenbaeume'):
    s = R[R.layer == lay]
    OUT['berlin'][lay] = numeric_profile(f'berlin kronedurch ({lay})', s.crown_raw, s.h_std)
v = tonum(R.crown_raw)
cov = R.assign(pos=v > 0)[R.layer == 'strassenbaeume'].groupby('bezirk').pos.agg(['size', 'mean'])
OUT['berlin']['coverage_street_by_bezirk'] = {k: [int(r['size']), round(float(r['mean']), 4)] for k, r in cov.iterrows()}
print("    street trees: share with kronedurch > 0 per Bezirk [n, share]:", OUT['berlin']['coverage_street_by_bezirk'])
del R

R = std('bordeaux')
OUT['bordeaux'] = numeric_profile('bordeaux diametre_couronne', R.crown_raw, R.h_std)

R = std('camden')
OUT['camden'] = {'spread_in_metres': numeric_profile('camden spread_in_metres', R.crown_raw, R.h_std),
                 'crown_in_metres': numeric_profile('camden crown_in_metres', R.crown_in_metres_raw, R.h_std)}
sp, cr, dbh = tonum(R.crown_raw), tonum(R.crown_in_metres_raw), tonum(R.dbh_raw)
m = (sp > 0) & (cr > 0) & (R.h_std > 0)
x = dict(spearman_spread_dbh=spearman(sp.where(m), dbh.where(m)), spearman_crown_dbh=spearman(cr.where(m), dbh.where(m)),
         spearman_spread_crown=spearman(sp.where(m), cr.where(m)),
         partial_note='rank correlation with height after removing DBH',
         crown_ge_height=float((cr[m] >= R.h_std[m]).mean()), crown_gt_height=float((cr[m] > R.h_std[m]).mean()),
         spread_gt_height=float((sp[m] > R.h_std[m]).mean()), n=int(m.sum()))


def partial(a, b, c):           # Spearman partial correlation of a and b given c
    r = pd.DataFrame({'a': a, 'b': b, 'c': c}).dropna().rank()
    rab, rac, rbc = r.a.corr(r.b), r.a.corr(r.c), r.b.corr(r.c)
    return float((rab - rac * rbc) / math.sqrt((1 - rac ** 2) * (1 - rbc ** 2)))


x['partial_spread_height_given_dbh'] = partial(sp.where(m), R.h_std.where(m), dbh.where(m))
x['partial_crown_height_given_dbh'] = partial(cr.where(m), R.h_std.where(m), dbh.where(m))
tab = pd.DataFrame({'h': R.h_std, 'spread': sp.where(sp > 0), 'crown': cr.where(cr > 0)})
tab['hbin'] = pd.cut(tab.h, [0, 3, 5, 8, 12, 16, 20, 25, 40])
g = tab.groupby('hbin', observed=True).agg(n=('h', 'size'), spread_med=('spread', 'median'), crown_med=('crown', 'median'))
x['median_by_height_bin'] = {str(k): [int(r.n), float(r.spread_med), float(r.crown_med)] for k, r in g.iterrows()}
OUT['camden']['compare'] = x
print("    spread vs crown:", json.dumps(x, indent=1))

R = std('christchurch')
OUT['christchurch'] = numeric_profile('christchurch CrownSpread', R.crown_raw, R.h_std)
v = tonum(R.crown_raw)
OUT['christchurch']['lt_0p5m'] = int(((v > 0) & (v < 0.5)).sum())
print("    values in (0, 0.5) m:", OUT['christchurch']['lt_0p5m'])
CHC = R[['crown_raw', 'h_std']].copy()

R = std('dublin')
OUT['dublin'] = class_profile('dublin Spread', R.crown_raw, R.h_std, L.DUBLIN_C)

R = std('edinburgh')
OUT['edinburgh'] = class_profile('edinburgh Spread', R.crown_raw, R.h_std, L.EDI_C)

R = std('hongkong')
OUT['hongkong'] = {'all': numeric_profile('hongkong (3 layers)', R.crown_raw, R.h_std)}
for lay, fld in (('archsd', 'CROWN'), ('afcd', 'Crown_Spread_m'), ('dsd', 'Crown_Spread_M')):
    s = R[R.layer == lay]
    OUT['hongkong'][lay] = numeric_profile(f'hongkong {lay} {fld}', s.crown_raw, s.h_std)

R = std('lacounty')
hft = tonum(R.h_raw_ft)
print("\n    EXACT_HEIG (native):", hft[hft > 0].describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_dict(),
      " share multiple of 5:", round(float((hft[hft > 0] % 5 == 0).mean()), 3))
OUT['lacounty'] = {'feet': numeric_profile('lacounty CROWN read as FEET', R.crown_raw, R.h_std, L.FT, 'ft'),
                   'metres': numeric_profile('lacounty CROWN read as METRES (alternative, to be rejected)', R.crown_raw,
                                             R.h_std, 1.0, 'm'),
                   'height_native_median': float(hft[hft > 0].median()),
                   'height_share_mult5': float((hft[hft > 0] % 5 == 0).mean())}

R = std('lyon')
OUT['lyon'] = numeric_profile('lyon diametrecouronne_m', R.crown_raw, R.h_std)
d, r = tonum(R.crown_raw), tonum(R.rayon_raw)
both = d.notna() & r.notna()
OUT['lyon']['diam_eq_2radius'] = float(((d - 2 * r).abs() < 1e-9)[both].mean())
OUT['lyon']['n_both'] = int(both.sum())
OUT['lyon']['h6_d2'] = int(((R.h_std == 6) & (d == 2)).sum())
OUT['lyon']['zero_crown_and_no_height'] = int(((d == 0) & R.h_std.isna()).sum())
print(f"    diametrecouronne_m == 2 x rayoncouronne_m in {OUT['lyon']['diam_eq_2radius']:.4%} of {both.sum()} records; "
      f"records with height 6 m and crown 2 m: {OUT['lyon']['h6_d2']}; crown 0 with height 0/blank: {OUT['lyon']['zero_crown_and_no_height']}")

R = std('milano')
OUT['milano'] = numeric_profile('milano diam_chiom', R.crown_raw, R.h_std)
d, tr = tonum(R.crown_raw), tonum(R.diam_tronc_raw)
OUT['milano']['h5_c2'] = int(((R.h_std == 5) & (d == 2)).sum())
OUT['milano']['h5_c2_t8'] = int(((R.h_std == 5) & (d == 2) & (tr == 8)).sum())
print(f"    records with h_m 5 and diam_chiom 2: {OUT['milano']['h5_c2']} (of which diam_tronc 8: {OUT['milano']['h5_c2_t8']})")

R = std('saopaulo')
OUT['saopaulo'] = numeric_profile('saopaulo qt_diametro_copa', R.crown_raw, R.h_std)

R = std('sydney')
OUT['sydney'] = numeric_profile('sydney TreeCanopyNS', R.crown_raw, R.h_std)

R = std('taichung')
a = tonum(R.crown_raw)
dia = np.sqrt(4 * a.where(a > 0) / math.pi)
okk = (a > 0) & (R.h_std > 0)
OUT['taichung'] = dict(
    n=int(len(a)), zero=int((a == 0).sum()), blank=int((R.crown_raw == '').sum()),
    area_pct={k: float(a[a > 0].quantile(p)) for k, p in [('p05', .05), ('p25', .25), ('p50', .5), ('p75', .75), ('p95', .95)]},
    area_max=float(a.max()),
    as_area_m2=dict(diam_median=float(dia.median()), diam_p95=float(dia.quantile(.95)), diam_max=float(dia.max()),
                    ratio_median=float((dia / R.h_std)[okk].median()),
                    share_gt_height=float((dia[okk] > R.h_std[okk]).mean()),
                    spearman_height=spearman(dia.where(okk), R.h_std.where(okk))),
    as_diameter_m=dict(ratio_median=float((a / R.h_std)[okk].median()), share_gt_height=float((a[okk] > R.h_std[okk]).mean()),
                       share_gt40=float((a[okk] > 40).mean())),
    decimals_6=float((R.crown_raw.str.split('.').str[1].str.len() >= 5).mean()), n_distinct=int(a.nunique()))
print("\n--- taichung 樹冠投影面數值:", json.dumps(OUT['taichung'], indent=1, ensure_ascii=False))

R = std('tokyo')
OUT['tokyo'] = {'all': numeric_profile('tokyo (both files)', R.crown_raw, R.h_std)}
for lay, fld in (('ku', '枝張(m)'), ('tama', 'width')):
    for kb in ('高木', '中木'):
        s = R[(R.layer == lay) & (R.kubun == kb)]
        OUT['tokyo'][f'{lay}_{kb}'] = numeric_profile(f'tokyo {lay} {fld} [{kb}]', s.crown_raw, s.h_std)

R = std('wien')
code = R.crown_raw.str.split('|').str[0]
txt = R.crown_raw.str.split('|').str[1]
ct = pd.crosstab(code, txt)
print("\n--- wien KRONENDURCHMESSER (rows) x KRONENDURCHMESSER_TXT (columns), std-kept records\n", ct)
OUT['wien'] = class_profile('wien code|label', R.crown_raw, R.h_std, L.WIEN_C)
OUT['wien']['inconsistent'] = int((~R.crown_raw.isin(L.WIEN_C) & ~R.crown_raw.isin(L.WIEN_UNKNOWN)).sum())
print("    records whose code and label disagree:", OUT['wien']['inconsistent'])

# ------------------------------------------------------------------------- candidate that is NOT used
print("\n==================== wellington csr (flagged, not used)")
rows = []
for f in L.jsonl(os.path.join(L.RAW, 'wellington_raw', 'wellington_trees.jsonl')):
    p = f['properties']
    rows.append((L.jstr(p.get('csr')), L.hclean(L.num(p.get('height'))), L.num(p.get('girth'))))
W = pd.DataFrame(rows, columns=['csr', 'h', 'girth'])
W['h'] = pd.to_numeric(W.h, errors='coerce')
OUT['wellington_csr'] = numeric_profile('wellington csr (unit and meaning undocumented)', W.csr, W.h)
c = tonum(W.csr)
cc = tonum(CHC.crown_raw)
cmp_ = {}
for lo, hi in [(2, 4), (4, 6), (6, 9), (9, 14)]:
    a_, b_ = c[(W.h >= lo) & (W.h < hi) & (c > 0)], cc[(CHC.h_std >= lo) & (CHC.h_std < hi) & (cc > 0)]
    cmp_[f'{lo}-{hi} m'] = [float(a_.median()), int(len(a_)), float(b_.median()), int(len(b_))]
OUT['wellington_csr']['median_vs_christchurch_by_height'] = cmp_
print("    median csr (Wellington) vs median CrownSpread (Christchurch) by height band [csr, n, CrownSpread, n]:", cmp_)

json.dump(OUT, open(os.path.join(HERE, 'crown_profile.json'), 'w'), indent=1, ensure_ascii=False)
print("\nwrote crown_profile.json")
