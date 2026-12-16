#!/usr/bin/env python3 -I
"""Step 2 - build cities/<city>_crown.csv for every city with a usable crown field.

Usage (from tools/crown):   python3 -I 02_build_crown.py [city ...]      (no argument = all cities)

For each city
  1. read the canyon table (row position, id, lon, lat, height_m)                - never modified
  2. re-read the raw download and reproduce the std-file record filter / id / coordinates / height
  3. match canyon rows to raw records one-to-one (crown_lib.match_rows)
  4. confirm the join: raw height (converted as the std script did) against canyon height_m, and raw
     coordinates against canyon lon/lat after rounding to the std precision
  5. convert the raw crown value to metres (class midpoint / unit conversion / equal-area diameter),
     blank out unknown, zero, negative and > 40 m values
  6. write row, lon, lat, crown_m, crown_kind, crown_raw  (one line per matched canyon row)
A city is written only if the height agreement of the join is at least MIN_AGREE.

Outputs: <ROOT>/cities/<city>_crown.csv, tools/crown/crown_stats.json (numbers used by 03_write_sources_md.py).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)            # needed because the script is run with -I (isolated mode)
import numpy as np
import pandas as pd
import crown_lib as L

MIN_AGREE = 0.99                    # minimum share of matched rows whose raw height equals canyon height_m
H_TOL = 0.005 + 1e-9                # std files store heights with 2 decimals
STATS = os.path.join(HERE, 'crown_stats.json')


def spearman(a, b):
    m = a.notna() & b.notna()
    if m.sum() < 3 or a[m].nunique() < 2 or b[m].nunique() < 2:
        return None
    return float(a[m].rank().corr(b[m].rank()))


def top_share(s, k=3):
    vc = s.value_counts()
    return [[str(i), int(v), round(float(v) / len(s), 4)] for i, v in vc.head(k).items()] if len(s) else []


def build(city):
    t0 = time.time()
    cfg = L.CITIES[city]
    K = L.load_canyon(city)
    Rall = cfg['load']()
    R = Rall[Rall.in_std]
    M, info = L.match_rows(K, R, cfg['nd'])

    J = M.merge(K, on='row', validate='one_to_one').merge(
        Rall[['rid', 'id', 'lon', 'lat', 'h_std', 'crown_raw']], on='rid', validate='one_to_one',
        suffixes=('', '_raw'))
    J = J.sort_values('row').reset_index(drop=True)

    # ---- join confirmation
    h_ok = (J.height_m - J.h_std).abs() <= H_TOL
    xy_ok = pd.Series(L._ckey(J.lon.values, J.lat.values, cfg['nd'])) == pd.Series(
        L._ckey(J.lon_raw.values, J.lat_raw.values, cfg['nd']))
    indep = J.method.isin(['id', 'xy'])          # methods that did not use the height to match
    dist_m = np.hypot((J.lon - J.lon_raw) * 111320 * np.cos(np.radians(J.lat)), (J.lat - J.lat_raw) * 110540)

    # ---- crown conversion
    raw = J.crown_raw.astype(object)
    cm = L.crown_m(city, raw)
    conv = cfg['conv']
    unconv = conv(raw)                           # before the validity rule
    is_empty = raw.astype(str).str.strip() == ''
    if cfg['kind'] == 'class':
        known_unknown = raw.isin(conv.unknown) | is_empty
        unmapped = ~raw.isin(conv.mapping) & ~known_unknown
        n_unknown = int(known_unknown.sum())
        n_unmapped = int(unmapped.sum())
        unmapped_labels = top_share(raw[unmapped], 20)
        n_zero = n_neg = n_gt40 = n_unpars = 0
    else:
        vnum = pd.to_numeric(raw.astype(str).str.strip().replace('', np.nan), errors='coerce')
        n_unknown = int(is_empty.sum())
        n_unpars = int((vnum.isna() & ~is_empty).sum())
        n_zero = int((vnum == 0).sum())
        n_neg = int((vnum < 0).sum())
        n_gt40 = int((unconv > L.MAX_CROWN_M).sum())
        n_unmapped = 0
        unmapped_labels = []

    out = pd.DataFrame({'row': J.row, 'lon': J.lon_txt, 'lat': J.lat_txt, 'crown_m': cm,
                        'crown_kind': cfg['kind'], 'crown_raw': raw})
    assert out.row.is_unique and out.row.is_monotonic_increasing

    valid = cm.notna()
    ratio = (cm / J.height_m)[valid]
    st = dict(
        city=city, kind=cfg['kind'], n_canyon=int(len(K)), n_raw=int(len(Rall)), n_raw_std=int(len(R)),
        n_matched=int(len(J)), by_method={k: int(v) for k, v in info['by_method'].items()},
        n_unmatched=info['unmatched'], n_ambiguous=info['ambiguous'], n_not_found=info['not_found'],
        h_agree=float(h_ok.mean()) if len(J) else None,
        h_agree_indep=float(h_ok[indep].mean()) if indep.any() else None, n_indep=int(indep.sum()),
        n_h_disagree=int((~h_ok).sum()),
        xy_agree=float(xy_ok.mean()) if len(J) else None, n_xy_disagree=int((~xy_ok).sum()),
        max_dist_m=float(dist_m.max()) if len(J) else None,
        n_valid=int(valid.sum()), n_blank_raw=n_unknown, n_unparsable=n_unpars, n_zero=n_zero, n_neg=n_neg,
        n_gt40=n_gt40, n_unmapped=n_unmapped, unmapped_labels=unmapped_labels,
        median_crown=float(cm.median()) if valid.any() else None,
        p05=float(cm.quantile(.05)) if valid.any() else None, p95=float(cm.quantile(.95)) if valid.any() else None,
        min_crown=float(cm.min()) if valid.any() else None, max_crown=float(cm.max()) if valid.any() else None,
        spearman_h=spearman(cm, J.height_m),
        ratio_median=float(ratio.median()) if valid.any() else None,
        ratio_q25=float(ratio.quantile(.25)) if valid.any() else None,
        ratio_q75=float(ratio.quantile(.75)) if valid.any() else None,
        share_crown_gt_height=float((cm[valid] > J.height_m[valid]).mean()) if valid.any() else None,
        top_values=top_share(cm[valid].round(4), 5), n_distinct=int(cm[valid].nunique()),
        share_integer=float((cm[valid] % 1 == 0).mean()) if valid.any() else None,
        top_raw=top_share(raw[~is_empty], 5),
        seconds=round(time.time() - t0, 1),
    )
    # most frequent (height, crown) pair: reveals default value combinations
    if valid.any():
        pair = (J.height_m[valid].round(2).astype(str) + ' m / ' + cm[valid].astype(str) + ' m')
        st['top_pairs'] = top_share(pair, 3)

    ok = st['h_agree'] is not None and st['h_agree'] >= MIN_AGREE
    st['written'] = bool(ok)
    path = os.path.join(L.CIT, f'{city}_crown.csv')
    if ok:
        out.to_csv(path, index=False)
    print(f"[{city}] canyon {st['n_canyon']}  matched {st['n_matched']} {st['by_method']}  unmatched "
          f"{st['n_unmatched']} (ambiguous {st['n_ambiguous']}, not found {st['n_not_found']})")
    print(f"    join check: height agrees {st['h_agree']:.5f} (independent of the key: "
          f"{st['h_agree_indep'] if st['h_agree_indep'] is None else round(st['h_agree_indep'], 5)} on {st['n_indep']} rows), "
          f"coordinates agree {st['xy_agree']:.5f}, max offset {st['max_dist_m']:.3f} m")
    print(f"    crown: valid {st['n_valid']}  blank/unknown {st['n_blank_raw']}  zero {st['n_zero']}  negative {st['n_neg']}  "
          f">40 m {st['n_gt40']}  unparsable {st['n_unparsable']}  unmapped class {st['n_unmapped']} {st['unmapped_labels']}")
    print(f"    median {st['median_crown']}  p05-p95 {st['p05']}-{st['p95']}  max {st['max_crown']}  "
          f"Spearman(crown, height) {st['spearman_h']}  crown/height median {st['ratio_median']}")
    print(f"    top crown_m values {st['top_values']}  top (height, crown) pairs {st.get('top_pairs')}")
    print(f"    -> {'written ' + path if ok else 'NOT WRITTEN (height agreement below ' + str(MIN_AGREE) + ')'}  [{st['seconds']} s]",
          flush=True)
    return st


if __name__ == '__main__':
    cities = sys.argv[1:] or sorted(L.CITIES)
    stats = json.load(open(STATS)) if os.path.exists(STATS) else {}
    for c in cities:
        stats[c] = build(c)
        json.dump(stats, open(STATS, 'w'), indent=1, ensure_ascii=False)
