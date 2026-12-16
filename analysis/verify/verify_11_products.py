# -*- coding: utf-8 -*-
"""Stage 11: resolution context with a coarser global canopy height product.
Product: GLAD Global Forest Canopy Height 2019 (Potapov et al., 2021), 30 m (0.00025 deg), continental GeoTIFF mosaics read by
windowed HTTPS requests (rasterio /vsicurl/). Values 0 = canopy height below 3 m or no tree cover, 3-? = height in m,
>= 100 = water / snow / no data (set to missing).
For every tree of the analysis population: the value of the pixel containing the registered point (pt) and the maximum of the
3 x 3 pixel block (90 x 90 m) around it (max3).
Reported per city: share of trees whose containing pixel is mapped as canopy (pt >= 3 m), the same for the 3 x 3 block,
and for comparison CHM v2 with the same 3 m threshold on the 5 x 5 m window maximum; all three also for trees >= 12 m;
height error (product - inventory) for trees in mapped pixels (numeric-height cities).
Pooled: tree-weighted and city-median summaries. Deterministic (class B)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import rasterio
from rasterio.windows import Window
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'; os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif'
os.environ['GDAL_HTTP_MAX_RETRY'] = '5'; os.environ['GDAL_HTTP_RETRY_DELAY'] = '5'
BASE = 'https://glad.geog.umd.edu/Potapov/Forest_height_2019'
MOS = ['NAM', 'SAM', 'NAFR', 'SAFR', 'NASIA', 'SASIA', 'AUS']
log('stage 11  coarser global product (GLAD GFCH 2019, 30 m)')
bounds = {}
for m in MOS:
    with rasterio.open(f'/vsicurl/{BASE}/Forest_height_2019_{m}.tif') as s: bounds[m] = s.bounds
    log(f'{m}: {tuple(round(b, 2) for b in bounds[m])}')
def mosaic_for(lon, lat):
    for m in MOS:
        b = bounds[m]
        if b.left <= lon <= b.right and b.bottom <= lat <= b.top: return m
    return None
res = {}; parts = []; nocov = []
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    T['mosaic'] = [mosaic_for(lo, la) for lo, la in zip(T.lon, T.lat)]
    if T.mosaic.isna().all():
        nocov.append(c); log(f'{c}: outside the product extent (lat {T.lat.median():.2f})'); continue
    pt = np.full(len(T), np.nan); mx3 = np.full(len(T), np.nan)
    from rasterio.transform import rowcol
    from scipy.ndimage import maximum_filter
    for m, g in T.groupby('mosaic'):
        with rasterio.open(f'/vsicurl/{BASE}/Forest_height_2019_{m}.tif') as s:
            r0, c0 = s.index(g.lon.min(), g.lat.max()); r1, c1 = s.index(g.lon.max(), g.lat.min())
            r0 = max(r0 - 2, 0); c0 = max(c0 - 2, 0); r1 = min(r1 + 3, s.height); c1 = min(c1 + 3, s.width)
            A = s.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
            rr, cc = rowcol(s.transform, g.lon.values, g.lat.values); rr = np.asarray(rr).astype(int) - r0; cc = np.asarray(cc).astype(int) - c0
        A[A >= 100] = np.nan
        A3 = maximum_filter(np.nan_to_num(A, nan=-1), size=3)
        idx = T.index.get_indexer(g.index)
        pt[idx] = A[rr, cc]; v = A3[rr, cc]; v[v < 0] = np.nan; mx3[idx] = v
    m = '+'.join(sorted(T.mosaic.dropna().unique()))
    T['gl_pt'] = pt; T['gl_max3'] = mx3; T['mosaic'] = m
    ok = T.gl_pt.notna(); t = T[ok]; big = t.height_m >= 12
    det = t[(t.gl_pt >= 3) & (META[c][2] == 'm')]
    res[c] = dict(mosaic=m, n=int(ok.sum()), n_missing=int((~ok).sum()), htype=META[c][2],
                  mapped_pt=float((t.gl_pt >= 3).mean()), mapped_max3=float((t.gl_max3 >= 3).mean()), chm2_ge3=float((t.v2 >= 3).mean()),
                  mapped_pt_ge12=float((t.gl_pt[big] >= 3).mean()) if big.sum() >= 100 else None,
                  mapped_max3_ge12=float((t.gl_max3[big] >= 3).mean()) if big.sum() >= 100 else None,
                  chm2_ge3_ge12=float((t.v2[big] >= 3).mean()) if big.sum() >= 100 else None, n_ge12=int(big.sum()),
                  bias_pt=float((det.gl_pt - det.height_m).mean()) if len(det) >= 100 else None, n_det=int(len(det)),
                  r_pt=float(det[['gl_pt', 'height_m']].corr().iloc[0, 1]) if len(det) >= 100 else None,
                  by_class={lab: dict(n=int((t.hc == lab).sum()), mapped_pt=float((t.gl_pt[t.hc == lab] >= 3).mean()), chm2_ge3=float((t.v2[t.hc == lab] >= 3).mean()))
                            for lab in HC_LAB if (t.hc == lab).sum() >= 100})
    parts.append(t[['city', 'height_m', 'hc', 'v2', 'gl_pt', 'gl_max3']])
    log(f"{c}: {m} n {ok.sum()} mapped pt {res[c]['mapped_pt']:.3f} max3 {res[c]['mapped_max3']:.3f} chm2>=3 {res[c]['chm2_ge3']:.3f} ge12 pt {res[c]['mapped_pt_ge12']}")
D = pd.concat(parts, ignore_index=True)
R = pd.DataFrame(res).T
num = R[R.htype == 'm']
summ = dict(n_cities=int(len(R)), n_trees=int(len(D)), cities_outside_extent=nocov, n_outside=len(nocov),
            mapped_pt=dict(median=float(R.mapped_pt.median()), min=float(R.mapped_pt.min()), max=float(R.mapped_pt.max())),
            mapped_max3=dict(median=float(R.mapped_max3.median()), min=float(R.mapped_max3.min()), max=float(R.mapped_max3.max())),
            chm2_ge3=dict(median=float(R.chm2_ge3.median()), min=float(R.chm2_ge3.min()), max=float(R.chm2_ge3.max())),
            mapped_pt_ge12=dict(median=float(R.mapped_pt_ge12.dropna().median()), min=float(R.mapped_pt_ge12.dropna().min()), max=float(R.mapped_pt_ge12.dropna().max()), n=int(R.mapped_pt_ge12.notna().sum())),
            chm2_ge3_ge12=dict(median=float(R.chm2_ge3_ge12.dropna().median()), min=float(R.chm2_ge3_ge12.dropna().min()), max=float(R.chm2_ge3_ge12.dropna().max())),
            pooled_mapped_pt=float((D.gl_pt >= 3).mean()), pooled_mapped_max3=float((D.gl_max3 >= 3).mean()), pooled_chm2_ge3=float((D.v2 >= 3).mean()),
            pooled_by_class={lab: dict(n=int((D.hc == lab).sum()), mapped_pt=float((D.gl_pt[D.hc == lab] >= 3).mean()), mapped_max3=float((D.gl_max3[D.hc == lab] >= 3).mean()), chm2_ge3=float((D.v2[D.hc == lab] >= 3).mean())) for lab in HC_LAB},
            bias_pt_mean=float(num.bias_pt.dropna().astype(float).mean()), r_pt_median=float(num.r_pt.dropna().astype(float).median()),
            n_cities_chm_higher=int((R.chm2_ge3 > R.mapped_pt).sum()))
fact('S11.gfch', dict(per_city=res, summary=summ),
     'GLAD GFCH 2019 (30 m; mosaics cover 52 S to 52 N) at the registered tree points; cities_outside_extent = cities north of the product extent: mapped_pt = share of trees whose containing pixel has height >= 3 m, mapped_max3 = same for the 3x3 block maximum, chm2_ge3 = share with CHM v2 5x5 m maximum >= 3 m; *_ge12 for trees >= 12 m (>= 100 trees); bias_pt = mean(GFCH - inventory) for trees in mapped pixels, numeric-height cities; pooled = tree-weighted',
     'glad.geog.umd.edu Forest_height_2019_<mosaic>.tif (windowed reads); canyon tables', 'B')
D.to_csv(os.path.join(MS, 'outputs', 'gfch_trees.csv.gz'), index=False)
save()
