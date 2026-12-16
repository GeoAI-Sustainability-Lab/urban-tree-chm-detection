# -*- coding: utf-8 -*-
"""Stage 6: reference-data error.
(a) planting year (Berlin, Vienna, Amsterdam from the raw inventory downloads joined by coordinates rounded to 1e-6 deg;
    Lyon from the standardised inventory): share planted after the acquisition year, omission by planting year relative to
    acquisition, and omission after excluding post-acquisition plantings.
(b) airborne LiDAR in Los Angeles County: USGS 3DEP height above ground (2 m, project USGS_LPC_CA_LosAngeles_2016_LAS_2018)
    sampled by lidar_check.py (maximum within 1, 2, 4 pixels; values > 60 m set to missing as residual noise)."""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *

log('stage 6  reference error')
def raw_py(c):
    if c == 'wien':
        r = pd.read_csv(os.path.join(DATA, 'dl/cities/wien_baum.csv'), usecols=['lon', 'lat', 'PFLANZJAHR']).rename(columns={'PFLANZJAHR': 'py'})
    else:
        rows = []
        pat = {'berlin': 'dl/cities/berlin_raw/*.json', 'amsterdam': 'dl/cities/amsterdam_raw/page_*.json'}[c]
        fld = {'berlin': 'pflanzjahr', 'amsterdam': 'jaarVanAanleg'}[c]
        for f in glob.glob(os.path.join(DATA, pat)):
            for ft in json.load(open(f))['features']:
                g = ft.get('geometry'); co = g['coordinates'] if g else [np.nan, np.nan]
                rows.append((co[0], co[1], ft['properties'].get(fld)))
        r = pd.DataFrame(rows, columns=['lon', 'lat', 'py'])
    r['py'] = pd.to_numeric(r.py, errors='coerce'); r.loc[~r.py.between(1800, 2026), 'py'] = np.nan
    r['k'] = r.lon.round(6).astype(str) + '_' + r.lat.round(6).astype(str)
    return r.drop_duplicates('k')[['k', 'py']]
PY = {}; CURVE = {}
bins = [-200, -30, -15, -8, -3, 0, 1, 3, 10]; lab = ['>30', '15-30', '8-15', '3-8', '0-3', 'acq', '1-3 after', '>3 after']
for c in ['berlin', 'wien', 'amsterdam', 'lyon']:
    T = load(c)
    if c == 'lyon':
        T['py'] = pd.to_numeric(T.plant_year, errors='coerce').where(lambda v: v.between(1800, 2026))
    else:
        T['k'] = T.lon.round(6).astype(str) + '_' + T.lat.round(6).astype(str); T = T.merge(raw_py(c), on='k', how='left')
    T['dy'] = T.py - T.acq_year
    g = T[T.py.notna()]; post = g.dy > 0
    PY[c] = dict(n=int(len(T)), n_matched=int(len(g)), matched_share=float(len(g) / len(T)), share_post=float(post.mean()),
                 om_all=float(g.miss2.mean()), om_post=float(g.miss2[post].mean()), om_pre=float(g.miss2[~post].mean()),
                 om_ge8_all=float(g.miss2[g.height_m >= 8].mean()), om_ge8_pre=float(g.miss2[(~post) & (g.height_m >= 8)].mean()),
                 om_ge12_all=float(g.miss2[g.height_m >= 12].mean()), om_ge12_pre=float(g.miss2[(~post) & (g.height_m >= 12)].mean()),
                 share_of_omissions_post=float(g.miss2[post].sum() / g.miss2.sum()), detected_post=float(1 - g.miss2[post].mean()))
    cls = pd.cut(g.dy, bins, labels=lab, right=False)
    CURVE[c] = {str(k): dict(n=int(len(x)), om_v2=float(x.miss2.mean()), median_h=float(x.height_m.median())) for k, x in g.groupby(cls, observed=True)}
    log(f"{c}: post {PY[c]['share_post']:.3f} of omissions {PY[c]['share_of_omissions_post']:.2f} ge8 {PY[c]['om_ge8_all']:.3f}->{PY[c]['om_ge8_pre']:.3f}")
fact('S6.planting', PY, 'planting-year join: share planted after the acquisition year (post), v2 omission of all / post / pre trees, >= 8 m and >= 12 m before and after excluding post trees, share of all omissions that are post trees, detected_post = share of post trees with CHM >= 2 m',
     'dl/cities raw inventories (Berlin WFS JSON, Vienna CSV, Amsterdam API JSON), cities/lyon_canyon.csv', 'B')
fact('S6.planting_curve', CURVE, 'v2 omission by planting year minus acquisition year (classes of planting year minus acquisition year, in whole years: < -30, -30 to -16, -15 to -9, -8 to -4, -3 to -1, 0, 1 to 2, 3 to 9)', 'same', 'B')
# LiDAR
L = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv'), low_memory=False)
L = L[~nontree_mask(L.species)]                                # v21: vacant planting sites and stumps are not trees
L = L[L.lid_max1.notna()].copy()
L['present'] = L.lid_max1 >= 2; L['m2'] = L.v2_max5 < 2
d = L[L.present]; dd = d[d.v2_max5 >= 2]
def ols(x, y): b = np.polyfit(x, y, 1); return float(b[0]), float(b[1])
lb = {}
for lo_, hi_ in [(2, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 40)]:
    s = dd[(dd.lid_max1 > lo_) & (dd.lid_max1 <= hi_)]
    lb[f'{lo_}-{hi_}'] = dict(n=int(len(s)), bias_v2=float((s.v2_max5 - s.lid_max1).mean()), bias_v1=float((s.v1_max5 - s.lid_max1).mean()),
                             om_v2_confirmed=float(L[L.present & (L.lid_max1 > lo_) & (L.lid_max1 <= hi_)].m2.mean()))
ih = {}
for lo_, hi_ in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 40)]:
    s = d[(d.height_m > lo_) & (d.height_m <= hi_)]
    ih[f'{lo_}-{hi_}'] = dict(n=int(len(s)), lidar_mean=float(s.lid_max1.mean()), inv_mean=float(s.height_m.mean()), chm_mean=float(s.v2_max5.mean()))
off = np.where(L.lid_pt >= 3, 0, np.where(L.lid_max1 >= 3, 1, np.where(L.lid_max2 >= 3, 2, np.where(L.lid_max4 >= 3, 4, 9))))
fact('S6.lidar', dict(n_trees=int(len(L)), present_6m=float(L.present.mean()), present_6m_ge8=float(L.present[L.height_m >= 8].mean()),
                      present_10m=float((L.lid_max2 >= 2).mean()), present_18m=float((L.lid_max4 >= 2).mean()),
                      offset_share={'on_pixel': float(np.mean(off == 0)), 'le1px': float(np.mean(off == 1)), 'le2px': float(np.mean(off == 2)), 'le4px': float(np.mean(off == 4)), 'none_9m': float(np.mean(off == 9))},
                      inv_vs_lidar=dict(n=int(len(d)), bias=float((d.height_m - d.lid_max1).mean()), mae=float((d.height_m - d.lid_max1).abs().mean()), r=float(d[['height_m', 'lid_max1']].corr().iloc[0, 1]),
                                        slope_inv_on_lidar=ols(d.lid_max1, d.height_m)[0], slope_lidar_on_inv=ols(d.height_m, d.lid_max1)[0]),
                      chm_vs_lidar=dict(n=int(len(dd)), bias=float((dd.v2_max5 - dd.lid_max1).mean()), r=float(dd[['v2_max5', 'lid_max1']].corr().iloc[0, 1]), slope=ols(dd.lid_max1, dd.v2_max5)[0]),
                      chm_vs_inv_same=dict(bias=float((dd.v2_max5 - dd.height_m).mean()), r=float(dd[['v2_max5', 'height_m']].corr().iloc[0, 1]), slope=ols(dd.height_m, dd.v2_max5)[0]),
                      bias_by_lidar_class=lb, by_inventory_class=ih,
                      om_v2=dict(all=float(L.m2.mean()), confirmed=float(L.m2[L.present].mean()), absent=float(L.m2[~L.present].mean()),
                                 all_ge8=float(L.m2[L.height_m >= 8].mean()), confirmed_ge8=float(L.m2[L.present & (L.height_m >= 8)].mean()))),
     'Los Angeles County trees inside the 3DEP project: LiDAR presence (HAG max >= 2 m within 6x6, 10x10, 18x18 m), nearest canopy (HAG >= 3 m) offset in 2-m pixels, inventory and CHM v2 against LiDAR max within 6x6 m (detected trees for CHM), v2 omission of all / LiDAR-confirmed / LiDAR-absent trees',
     'lidar_la_trees.csv (lidar_check.py; USGS 3DEP hag-2m via Planetary Computer)', 'B',
     note='LiDAR 2016, imagery 2020, inventory date not recorded')
save()
