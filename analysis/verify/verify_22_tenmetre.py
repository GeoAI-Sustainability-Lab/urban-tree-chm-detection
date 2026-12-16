# -*- coding: utf-8 -*-
"""Stage 22  A 10 m global product at the registered trees and at the control positions (fact S22.eth10, class B / C).

Product: ETH Global Canopy Height 2020 (Lang et al., 2023), 10 m, read from the public 3 x 3 degree tiles by tools/eth_sample.py.
Pixels without a height (value 255) are counted as not mapped as canopy.
Per city, for the trees of the analysis population: share of trees in pixels without a height, share whose pixel has a height
>= 3 m (mapped_pt), the same for the 3 x 3 pixel block, CHM v2 with the same 3 m threshold on the 5 x 5 pixel window, all also for
trees >= 12 m, and the correlation and bias of the pixel height against inventory height (numeric-height cities, mapped pixels).
Control positions (stage 19): the same shares at gap midpoints for the 10 m product and for CHM v2 (3 m threshold), and the tree-minus-gap difference of each product
on the sampled trees of stage 19 (cities with >= 100 gap points)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'; os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif'
os.environ['GDAL_HTTP_MAX_RETRY'] = '5'; os.environ['GDAL_HTTP_RETRY_DELAY'] = '5'
GL = 'https://glad.geog.umd.edu/Potapov/Forest_height_2019'; MOS = ['NAM', 'SAM', 'NAFR', 'SAFR', 'NASIA', 'SASIA', 'AUS']; MIN_GAP = 100
log('stage 22  10 m product (ETH Global Canopy Height 2020)')
per = {}
for c in CITIES:
    T = load(c); E = pd.read_csv(os.path.join(DATA, 'cities', f'{c}_eth10.csv')).set_index('row')
    T['eth_pt'] = E.loc[T.row, 'eth_pt'].values; T['eth_max3'] = E.loc[T.row, 'eth_max3'].values
    big = T.height_m >= 12; mp = T.eth_pt >= 3
    det = T[mp & (META[c][2] == 'm')]
    e = dict(n=int(len(T)), htype=META[c][2], share_nodata=float(T.eth_pt.isna().mean()), mapped_pt=float(mp.mean()), mapped_max3=float((T.eth_max3 >= 3).mean()),
             chm2_ge3=float((T.v2 >= 3).mean()), n_ge12=int(big.sum()),
             mapped_pt_ge12=float(mp[big].mean()) if big.sum() >= 100 else None, chm2_ge3_ge12=float((T.v2[big] >= 3).mean()) if big.sum() >= 100 else None,
             share_nodata_ge12=float(T.eth_pt[big].isna().mean()) if big.sum() >= 100 else None,
             median_height_mapped=float(T.eth_pt[mp].median()) if mp.sum() else None,
             r_pt=float(det[['eth_pt', 'height_m']].corr().iloc[0, 1]) if len(det) >= 100 else None, bias_pt=float((det.eth_pt - det.height_m).mean()) if len(det) >= 100 else None,
             r_chm2=float(T.loc[(T.v2 >= 2), ['v2', 'height_m']].corr().iloc[0, 1]) if META[c][2] == 'm' else None)
    D = pd.read_csv(os.path.join(DATA, 'cities', f'{c}_ctrl.csv')); CE = pd.read_csv(os.path.join(DATA, 'cities', f'{c}_ctrl_eth.csv'))
    assert len(D) == len(CE) and (D.kind.values == CE.kind.values).all()
    D['eth_pt'] = CE.eth_pt.values; tr = D[D.kind == 'tree']; gp = D[D.kind == 'gap']
    if len(gp) >= MIN_GAP:
        e['ctrl'] = dict(n_tree=int(len(tr)), n_gap=int(len(gp)),
                         eth_tree=float((tr.eth_pt >= 3).mean()), eth_gap=float((gp.eth_pt >= 3).mean()), eth_gap_nodata=float(gp.eth_pt.isna().mean()),
                         chm2_tree=float((tr.m2 >= 3).mean()), chm2_gap=float((gp.m2 >= 3).mean()))
    per[c] = e
    log(f"{c}: nodata {e['share_nodata']:.3f} mapped {e['mapped_pt']:.3f} chm2>=3 {e['chm2_ge3']:.3f} r {e['r_pt']} ctrl {e.get('ctrl')}")
R = pd.DataFrame(per).T
def med(s): s = pd.Series(s).dropna().astype(float); return dict(median=float(s.median()), min=float(s.min()), max=float(s.max()), n=int(len(s)))
C = {c: per[c]['ctrl'] for c in per if 'ctrl' in per[c]}
CD = pd.DataFrame(C).T
summ = dict(n_cities=int(len(R)), n_trees=int(R.n.sum()), share_nodata=med(R.share_nodata), mapped_pt=med(R.mapped_pt), mapped_max3=med(R.mapped_max3), chm2_ge3=med(R.chm2_ge3),
            mapped_pt_ge12=med(R.mapped_pt_ge12), chm2_ge3_ge12=med(R.chm2_ge3_ge12), share_nodata_ge12=med(R.share_nodata_ge12),
            r_pt=med(R.r_pt), bias_pt=med(R.bias_pt), r_chm2=med(R.r_chm2), median_height_mapped=med(R.median_height_mapped),
            n_cities_chm_higher=int((R.chm2_ge3.astype(float) > R.mapped_pt.astype(float)).sum()),
            ctrl=dict(n_cities=int(len(CD)), eth_tree=med(CD.eth_tree), eth_gap=med(CD.eth_gap), chm2_tree=med(CD.chm2_tree), chm2_gap=med(CD.chm2_gap),
                      eth_diff_pp=med((CD.eth_tree.astype(float) - CD.eth_gap.astype(float)) * 100), chm2_diff_pp=med((CD.chm2_tree.astype(float) - CD.chm2_gap.astype(float)) * 100),
                      n_chm2_diff_larger=int(((CD.chm2_tree.astype(float) - CD.chm2_gap.astype(float)) > (CD.eth_tree.astype(float) - CD.eth_gap.astype(float))).sum())))
log(f"summary: nodata {summ['share_nodata']['median']:.3f} mapped {summ['mapped_pt']['median']:.3f} chm2 {summ['chm2_ge3']['median']:.3f} r {summ['r_pt']['median']:.2f}; ctrl diff eth {summ['ctrl']['eth_diff_pp']['median']:.1f} chm2 {summ['ctrl']['chm2_diff_pp']['median']:.1f} pp")
fact('S22.eth10', dict(per_city=per, summary=summ),
     'ETH Global Canopy Height 2020 (10 m) at the registered trees: share of trees in pixels without a height (share_nodata), with a pixel height >= 3 m (mapped_pt; no-data pixels count as not mapped), '
     'the same for the 3 x 3 block, CHM v2 5 x 5 pixel window >= 3 m, the same for trees >= 12 m, correlation and bias of the pixel height against inventory height (numeric-height cities); '
     'ctrl = shares >= 3 m at the sampled trees and gap midpoints of stage 19 for the 10 m product and CHM v2 (cities with >= 100 gap points)',
     'cities/<city>_eth10.csv, cities/<city>_ctrl_eth.csv (tools/eth_sample.py; libdrive.ethz.ch 3deg_cogs), cities/<city>_ctrl.csv', 'C',
     note='tree-level shares are deterministic; the control comparison uses the fixed-seed samples of stage 19')
save()
