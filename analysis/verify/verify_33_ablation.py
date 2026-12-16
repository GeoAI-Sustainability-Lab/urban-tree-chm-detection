# -*- coding: utf-8 -*-
"""Stage 33  Ablation of the detection rule (facts S33.window, S33.threshold, S33.shift, S33.example; class C).

The rule of 2.2 has four parts: the CHM v2 window around the registered position (5 x 5 pixels), the statistic (window
maximum), the height threshold (2 m) and the position of the window (centred on the pixel that holds the registered point).
Each part is varied with the others held, and each variant is scored against references that do not use the rule:
  window size     from the window maxima of stage 19 (4,000 sampled trees per city and the between-tree midpoints of the 23
                  cities with >= 100 midpoints; windows of 1 to 17 pixels): share >= 2 m at trees (t) and midpoints (g), their
                  difference t - g (separation, percentage points) and the background-adjusted share (t - g) / (1 - g) of Eq. (1);
                  per city the window of largest separation.
  threshold       at the airborne LiDAR runs of stage 25 (eight runs in seven cities, per-tree maxima of height above ground in
                  the 6 m square, als_out/<run>_parts.csv joined on the row of the analysis population) and the Los Angeles
                  County 3DEP subset of stage 6 (data_root/lidar_la_trees.csv.gz): CHM v2 5 x 5 maximum >= h for h = 1 to 5 m,
                  share among ALS-present trees (6 m maximum >= 2 m; TPR), among ALS-absent records (FPR), J = TPR - FPR; the
                  single registered pixel at 2 m as the window variant scored against the same reference.
  position        stage-19 window shifts (trees >= 8 m, offsets -8 to 8 pixels in steps of 2): median over cities per offset.
  example         a Taipei block of 500 m x 300 m (TWD97 E 308200-308700, N 2770500-2770800): the trees of the population and
                  the between-tree midpoints of the block (rule of tools/gap_sample.py on every registered Taipei record, street and
                  park inventories; the city total reproduces stage 19), CHM v2 5 x 5 maxima read from a window of the public tile
                  (data_root/fig1_v37/v2_chm_fig1.tif); the points are written to outputs/fig1_example_points.csv for the figure."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import rasterio, pyproj
from scipy.spatial import cKDTree

log('stage 33  ablation of the detection rule')
F = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
PX = [1, 3, 5, 7, 9, 11, 13, 15, 17]
q = lambda a, p: float(np.nanpercentile(a, p))
def jl(o):
    """arrays to lists, recursively (the register stores JSON)"""
    if isinstance(o, np.ndarray): return [jl(x) for x in o.tolist()]
    if isinstance(o, dict): return {k: jl(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jl(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o

# ------------------------------------------------------------------ window size (stage-19 window maxima)
S19 = F['S19.specificity']['value']['per_city']
per = {}
for c, e in S19.items():
    if e.get('gap') is None:
        continue
    t = np.array(e['tree'], float); g = np.array(e['gap'], float)
    sep = 100 * (t - g); adj = 100 * (t - g) / (1 - g)
    per[c] = dict(tree=t, gap=g, sep=sep, adj=adj, best_px=PX[int(np.argmax(sep))], sep5_minus_best=float(sep[2] - sep.max()),
                  window5px_m=e['window5px_m'], n_tree=e['n_tree'], n_gap=e['n_gap'])
SEP = np.array([per[c]['sep'] for c in per]); ADJ = np.array([per[c]['adj'] for c in per])
TT = np.array([per[c]['tree'] for c in per]); GG = np.array([per[c]['gap'] for c in per])
best = pd.Series([per[c]['best_px'] for c in per]).value_counts()
summ = dict(px=PX, n_cities=len(per), n_gap_points=int(sum(per[c]['n_gap'] for c in per)), n_tree_points=int(sum(per[c]['n_tree'] for c in per)),
            tree=dict(median=np.median(TT, 0), q25=np.percentile(TT, 25, 0), q75=np.percentile(TT, 75, 0)),
            gap=dict(median=np.median(GG, 0), q25=np.percentile(GG, 25, 0), q75=np.percentile(GG, 75, 0)),
            sep=dict(median=np.median(SEP, 0), q25=np.percentile(SEP, 25, 0), q75=np.percentile(SEP, 75, 0)),
            adj=dict(median=np.median(ADJ, 0), q25=np.percentile(ADJ, 25, 0), q75=np.percentile(ADJ, 75, 0)),
            best_px_counts={int(k): int(v) for k, v in best.sort_index().items()},
            n_sep_tree_gt_gap_all=int((SEP > 0).all(1).sum()),
            sep5_minus_best=dict(median=float(np.median([per[c]['sep5_minus_best'] for c in per])), min=float(min(per[c]['sep5_minus_best'] for c in per))),
            n_sep5_within2=int(sum(per[c]['sep5_minus_best'] >= -2 for c in per)),
            window5px_m=dict(min=float(min(per[c]['window5px_m'] for c in per)), max=float(max(per[c]['window5px_m'] for c in per))))
# plateau of the median separation: windows whose median separation is within 2 points of its maximum
ms = summ['sep']['median']; summ['plateau_px'] = [PX[i] for i in range(len(PX)) if ms[i] >= ms.max() - 2]
fact('S33.window', jl(dict(per_city=per, summary=summ)),
     'window-size ablation: share of window maxima >= 2 m at sampled trees (t) and between-tree midpoints (g) for windows of 1-17 px; separation 100(t-g); background-adjusted 100(t-g)/(1-g) (Eq. 1); window of largest separation per city; plateau = windows whose city-median separation is within 2 points of its maximum',
     'S19.specificity (stage-19 window maxima m0..m8)', 'C')
log(f"window: median separation {np.round(ms, 1).tolist()}, best windows {summ['best_px_counts']}, plateau {summ['plateau_px']}")

# ------------------------------------------------------------------ threshold against airborne LiDAR
ALS = 'data_root/als_out'
RUNS = {'wellington': 'wellington', 'christchurch': 'christchurch', 'camden2018': 'camden', 'camden2020': 'camden', 'amsterdam': 'amsterdam',
        'paris': 'paris', 'lyon': 'lyon', 'bordeaux': 'bordeaux'}
H = [1.0, 2.0, 3.0, 4.0, 5.0]          # CHM v2 heights are whole metres, so 1.5 and 2.5 m equal 2 and 3 m
S25 = F['S25.als']['value']['per_run']
th = {}
def score(v2, v2pt, present, run):
    r = dict(n=int(len(present)), n_present=int(present.sum()), n_absent=int((~present).sum()), h=H)
    r['tpr'] = [float((v2[present] >= h).mean()) for h in H]
    r['fpr'] = [float((v2[~present] >= h).mean()) for h in H]
    r['j'] = [a - b for a, b in zip(r['tpr'], r['fpr'])]
    r['best_h'] = H[int(np.argmax(r['j']))]
    r['pt2'] = dict(tpr=float((v2pt[present] >= 2).mean()), fpr=float((v2pt[~present] >= 2).mean()))
    r['pt2']['j'] = r['pt2']['tpr'] - r['pt2']['fpr']
    th[run] = r
for run, c in RUNS.items():
    P = pd.read_csv(os.path.join(ALS, f'{run}_parts.csv')).groupby('tree_idx')[['max6']].max()
    T = load(c).set_index('row'); J = T.join(P, how='inner'); pres = (J.max6 >= 2).values
    assert abs(pres.mean() - S25[run]['present6']) < 1e-9 and abs(J.miss2.mean() - S25[run]['om_v2_all']) < 1e-9, run
    score(J.v2.values, (J.v2_pt if 'v2_pt' in J else J.v2).values, pres, run)
    assert 'v2_pt' in J, run
LA = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv.gz'))
LA = LA[~nontree_mask(LA.species)]; LA = LA[LA.lid_max1.notna()].copy(); LA['present'] = LA.lid_max1 >= 2      # the rule of stage 6
la_ref = F['S6.lidar']['value']
assert len(LA) == la_ref['n_trees'] and abs(LA.present.mean() - la_ref['present_6m']) < 1e-9, (len(LA), la_ref['n_trees'])
score(LA.v2_max5.values, LA.v2_pt.values, LA.present.values.astype(bool), 'lacounty')
Jm = np.median([th[r]['j'] for r in th], 0)
tsum = dict(n_runs=len(th), h=H, tpr_median=np.median([th[r]['tpr'] for r in th], 0), fpr_median=np.median([th[r]['fpr'] for r in th], 0), j_median=Jm,
            best_h_counts={str(k): int(v) for k, v in pd.Series([th[r]['best_h'] for r in th]).value_counts().sort_index().items()},
            pt2_j_minus_5px=dict(median=float(np.median([th[r]['pt2']['j'] - th[r]['j'][H.index(2.0)] for r in th])),
                                 n_lower=int(sum(th[r]['pt2']['j'] < th[r]['j'][H.index(2.0)] for r in th))),
            n_trees=int(sum(th[r]['n'] for r in th if r != 'camden2020')) )
fact('S33.threshold', jl(dict(per_run=th, summary=tsum)),
     'height-threshold ablation at the ALS runs: CHM v2 5x5 maximum >= h among ALS-present trees (TPR) and ALS-absent records (FPR), J = TPR - FPR, h = 1-5 m; single registered pixel at 2 m',
     'als_out/<run>_parts.csv joined to the analysis population on row (reproduces S25.als); data_root/lidar_la_trees.csv.gz (reproduces S6.lidar)', 'C')
log(f"threshold: median J {np.round(Jm, 3).tolist()} best h {tsum['best_h_counts']}")

# ------------------------------------------------------------------ position of the window (stage-19 shifts)
G = np.array([S19[c]['shift']['grid'] for c in S19])
fact('S33.shift', jl(dict(offsets_px=list(range(-8, 9, 2)), median_grid=np.median(G, 0), n_cities=int(len(G)))),
     'median over cities of the detection of sampled trees >= 8 m with the 5x5 window moved by (dx, dy) pixels', 'S19.specificity (shift grids)', 'C')

# ------------------------------------------------------------------ the Taipei example block of Fig. 1
# Block: the 500 m x 300 m Taipei window (100 m grid, >= 150 population trees) that holds the most between-tree midpoints with at
# least 200 trees (TWD97 E 308200-308700, N 2770500-2770800); the CHM v2 window (40 m margin) is read once from the public tile
# and kept in data_root/fig1_v37/v2_chm_fig1.tif.
BX0, BY0 = 308200.0, 2770500.0; BX1, BY1 = BX0 + 500, BY0 + 300
TPE = load('taipei')
RAW = 'project/taipei_src/raw'
A = pd.concat([pd.read_csv(os.path.join(RAW, n), usecols=['TWD97X', 'TWD97Y']) for n in ('TaipeiTree.csv', 'TaipeiParkTree.csv')]).dropna()
axy = np.unique(np.r_[A[['TWD97X', 'TWD97Y']].values.astype(float), TPE[['x', 'y']].values.astype(float)], axis=0)
kd = cKDTree(axy); pall = TPE[['x', 'y']].values.astype(float)
d, j = kd.query(pall, k=2)
ok = (d[:, 1] >= 24) & (d[:, 1] <= 60) & (d[:, 0] < 1e-6)
mid = (pall[ok] + axy[j[ok, 1]]) / 2; dm, _ = kd.query(mid, k=1); mid = np.unique(np.round(mid[dm >= 12], 1), axis=0)
assert len(mid) == S19['taipei']['n_gap'], (len(mid), S19['taipei']['n_gap'])          # the rule reproduces the stage-19 midpoints
mid = mid[(mid[:, 0] >= BX0) & (mid[:, 0] < BX1) & (mid[:, 1] >= BY0) & (mid[:, 1] < BY1)]
P = TPE[TPE.x.between(BX0, BX1, inclusive='left') & TPE.y.between(BY0, BY1, inclusive='left')].copy()
FIG1 = 'data_root/fig1_v37'; os.makedirs(FIG1, exist_ok=True); CHMF = os.path.join(FIG1, 'v2_chm_fig1.tif')
t2m = pyproj.Transformer.from_crs(3826, 3857, always_xy=True)
if not os.path.exists(CHMF):
    import fsspec
    from rasterio.windows import from_bounds
    R0 = 20037508.342789244; z, N = 10, 32768; res = 2 * R0 / (2 ** z * N)
    xs, ys = t2m.transform([BX0 - 40, BX1 + 40, BX0 - 40, BX1 + 40], [BY0 - 40, BY0 - 40, BY1 + 40, BY1 + 40])
    X0, X1, Y0, Y1 = min(xs), max(xs), min(ys), max(ys)
    tx, ty = int((X0 + R0) // (N * res)), int((R0 - Y1) // (N * res))
    assert (tx, ty) == (int((X1 + R0) // (N * res)), int((R0 - Y0) // (N * res)))
    qk = ''.join(str((1 if tx & (1 << (i - 1)) else 0) + (2 if ty & (1 << (i - 1)) else 0)) for i in range(z, 0, -1))
    url = f'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{qk}.tif'
    fs = fsspec.filesystem('https', client_kwargs={'trust_env': True})
    with rasterio.open(url, opener=fs.open) as src:
        w = from_bounds(X0, Y0, X1, Y1, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=w); prof = dict(driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1, dtype=arr.dtype,
                                                  crs=src.crs, transform=src.window_transform(w), compress='deflate')
    with rasterio.open(CHMF, 'w', **prof) as dst:
        dst.write(arr, 1); dst.update_tags(source=url, window='EPSG:3857 bounds of the TWD97 block with a 40 m margin')
def win5(xy):
    X, Y = t2m.transform(xy[:, 0], xy[:, 1]); out = np.full(len(X), np.nan)
    with rasterio.open(CHMF) as src:
        a = src.read(1).astype(float); a[a > 250] = np.nan; inv = ~src.transform
        for i, (x, y) in enumerate(zip(X, Y)):
            cc, rr = inv * (x, y); cc, rr = int(math.floor(cc)), int(math.floor(rr))
            w = a[rr - 2:rr + 3, cc - 2:cc + 3]
            if w.shape == (5, 5) and np.isfinite(w).any(): out[i] = np.nanmax(w)
    return out
P['v2_reread'] = win5(P[['x', 'y']].values.astype(float)); gm = win5(mid)
same = float((P.v2_reread == P.v2).mean())
pts = pd.concat([pd.DataFrame(dict(kind='tree', x=P.x.values, y=P.y.values, v2=P.v2.values, height_m=P.height_m.values)),
                 pd.DataFrame(dict(kind='midpoint', x=mid[:, 0], y=mid[:, 1], v2=gm, height_m=np.nan))], ignore_index=True)
pts['detected'] = pts.v2 >= 2
# zoom box of the figure: 60 m x 40 m centred on a midpoint of the block, the one whose box holds most trees of both outcomes
best_box, best_key = None, None
for mx_, my_ in mid:
    b = (mx_ - 30, mx_ + 30, my_ - 20, my_ + 20); m = pts.kind.eq('tree') & pts.x.between(b[0], b[1]) & pts.y.between(b[2], b[3])
    key = (min(int(pts.detected[m].sum()), int((~pts.detected[m]).sum())), int(m.sum()))
    if best_key is None or key > best_key: best_box, best_key = b, key
pts.to_csv(os.path.join(MS, 'outputs', 'fig1_example_points.csv'), index=False)
ex = dict(box_twd97=[BX0, BX1, BY0, BY1], zoom_twd97=[float(v) for v in best_box], n_trees=int(len(P)), n_detected=int((P.v2 >= 2).sum()),
          reread_equal=same, n_midpoints=int(len(mid)), n_midpoints_detected=int((gm >= 2).sum()), n_registered_records=int(len(axy)),
          n_ge8=int((P.height_m >= 8).sum()), n_ge8_detected=int(((P.height_m >= 8) & (P.v2 >= 2)).sum()), n_midpoints_city=int(S19['taipei']['n_gap']))
assert same == 1.0
fact('S33.example', ex, 'Taipei example block of Fig. 1: population trees and between-tree midpoints with CHM v2 5x5 maxima >= 2 m; zoom box of panel c',
     'Taipei table; TaipeiTree.csv and TaipeiParkTree.csv (all registered records); data_root/fig1_v37/v2_chm_fig1.tif (window of the public CHM v2 tile)', 'C')
log(f"example: {ex}")
save()
