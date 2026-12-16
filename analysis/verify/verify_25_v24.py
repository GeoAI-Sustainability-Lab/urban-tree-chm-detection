# -*- coding: utf-8 -*-
"""Stage 25 (v24): facts added for manuscript v24.

S25.als          inventory trees checked against airborne LiDAR in seven cities (eight acquisitions) and the Los Angeles County
                 3DEP subset recomputed with the same definitions: share of trees with a LiDAR return >= 2 m within 6 x 6 m of the
                 recorded position (ALS-confirmed), CHM v1/v2 non-detection among all, ALS-confirmed and unconfirmed trees, the same
                 for trees more than 5 m from the nearest building, CHM v2 non-detection by ALS height class, and the correlation of
                 inventory height with ALS height. Inputs: als_out/als_summary.json, lacounty_als_summary.json (pipeline in
                 manuscript/v23_work/als), acquisition windows from the LINZ STAC collections, Environment Agency tile file names,
                 IGN LiDAR HD WFS metadata and AHN4 point-cloud GPS times.
S26.crown_tree   crown diameter at 50 % and 90 % CHM detection from per-tree isotonic regression on the crown diameters of the raw
                 inventories (re-read 2026-11-19), raw and background-adjusted with the city's gap-midpoint rate g (Abbott), with the
                 comparison to the crown-class interpolation of S24.crown_adj and the rank correlation with the ground sampling distance.
S16a.author      street-level presence check with the author as the single rater: the author's blind pass-1 labels (Y counted as P,
                 A as N) on the 600 stage-16 images, share labelled present among judged images by city and stratum (Wilson 95 %),
                 within-city ratios of undetected to detected trees (bootstrap over trees, 4,000 resamples), and the author's repeat
                 agreement (60 re-coded images).
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MS_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlib import fact, save, log
from scipy.stats import spearmanr

MS = os.environ['MS_ROOT']
F = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
ALS = 'data_root/als_out'
SV = 'project/manuscript/v16_2026-11-07/ms6_v16_package/streetview16'
SEED = 20261104


def rng_(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return dict(min=float(min(v)), max=float(max(v)), median=float(np.median(v)), n=len(v))


def wilson(k, n, z=1.96):
    if n == 0: return None, None, None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


# ------------------------------------------------------------------ S25.als
S = {r['run']: r for r in json.load(open(f'{ALS}/als_summary.json'))}
LA = json.load(open(f'{ALS}/lacounty_als_summary.json'))
EA = json.load(open(f'{ALS}/ea_tile_filenames.json'))
AHN = json.load(open(f'{ALS}/ahn4_gpstime_probe.json'))
RUNS = ['wellington', 'christchurch', 'camden2018', 'camden2020', 'amsterdam', 'paris', 'lyon', 'bordeaux']
CITY = {'camden2018': 'camden', 'camden2020': 'camden'}
PROD = {'wellington': ('LINZ', 'Wellington City LiDAR (2019–2020), 1 m DSM and DEM', 'CC BY 4.0', '2019-03-20', '2020-03-14', 'LINZ STAC collection temporal extent (NZ local dates)'),
        'christchurch': ('LINZ', 'Canterbury – Christchurch and Ashley River LiDAR (2018–2019), 1 m DSM and DEM', 'CC BY 4.0', '2018-07-20', '2019-03-01', 'LINZ STAC collection temporal extent (NZ local dates)'),
        'camden2018': ('Environment Agency', 'National LIDAR Programme 2018, 1 m first-return DSM and DTM', 'Open Government Licence', None, None, 'survey dates in the tile file names'),
        'camden2020': ('Environment Agency', 'National LIDAR Programme 2020, 1 m first-return DSM and DTM', 'Open Government Licence', None, None, 'survey dates in the tile file names'),
        'amsterdam': ('Rijkswaterstaat / PDOK', 'AHN4, 0.5 m DSM and DTM', 'CC0 1.0', None, None, 'GPS time of the first point of three AHN4 point-cloud sub-tiles per map sheet'),
        'paris': ('IGN', 'LiDAR HD, 0.5 m MNH', 'Licence Ouverte 2.0', None, None, 'IGN LiDAR HD WFS tile metadata'),
        'lyon': ('IGN', 'LiDAR HD, 0.5 m MNH', 'Licence Ouverte 2.0', None, None, 'IGN LiDAR HD WFS tile metadata'),
        'bordeaux': ('IGN', 'LiDAR HD, 0.5 m MNH', 'Licence Ouverte 2.0', None, None, 'IGN LiDAR HD WFS tile metadata')}
per = {}
for r in RUNS:
    x = S[r]; prov, prod, lic, a, b, src = PROD[r]
    if a is None: a, b = x['acq_range'][0][:10], x['acq_range'][1][:10]
    tiles = sum(1 for _ in open(f'{ALS}/{r}_manifest.jsonl'))
    nbytes = sum(v['bytes'] for l in open(f'{ALS}/{r}_manifest.jsonl') for v in json.loads(l)['files'].values())
    bh = {k: v for k, v in x['by_als_height'].items()}
    per[r] = dict(city=CITY.get(r, r), provider=prov, product=prod, licence=lic, acq_start=a, acq_end=b, acq_source=src, n_tiles=tiles, gbytes=nbytes / 1e9,
                  n_trees=x['n_trees'], n_sampled=x['n_sampled'], present6=x['present6'], present6_ci=x['present6_ci'], present10=x['present10'],
                  present6_far5=x['present6_far5'], n_far5=x['n_far5'], om_v1_all=x['om_v1_all'], om_v2_all=x['om_v2_all'],
                  om_v1_confirmed=x['om_v1_confirmed'], om_v2_confirmed=x['om_v2_confirmed'], om_v2_unconfirmed=x['om_v2_unconfirmed'],
                  om_v2_confirmed_far5=x['om_v2_confirmed_far5'], diff_all_confirmed=x['om_v2_all'] - x['om_v2_confirmed'],
                  r_inv_als=x['r_inv_als'], n_confirmed=x['n_confirmed'], n_unconfirmed=x['n_unconfirmed'], by_als_height=bh,
                  leafoff_als=r in ('camden2018', 'camden2020', 'paris'))
assert per['camden2018']['acq_start'] == '2017-12-07' and per['camden2020']['acq_start'] == '2020-12-12' and per['amsterdam']['acq_start'] == '2020-04-04'
la = dict(city='lacounty', provider='USGS', product='3DEP USGS_LPC_CA_LosAngeles_2016, height above ground 2 m (Planetary Computer)', licence='public domain',
          acq_start='2016', acq_end='2016', n_tiles=None, n_trees=LA['n_trees'], n_sampled=LA['n_sampled'], present6=LA['present6'], present6_ci=LA['present6_ci'],
          present10=LA['present10'], present6_far5=LA['present6_far5'], n_far5=LA['n_far5'], om_v1_all=LA['om_v1_all'], om_v2_all=LA['om_v2_all'],
          om_v1_confirmed=LA['om_v1_confirmed'], om_v2_confirmed=LA['om_v2_confirmed'], om_v2_unconfirmed=LA['om_v2_unconfirmed'],
          om_v2_confirmed_far5=LA['om_v2_confirmed_far5'], diff_all_confirmed=LA['om_v2_all'] - LA['om_v2_confirmed'], r_inv_als=LA['r_inv_als'],
          n_confirmed=LA['n_confirmed'], n_unconfirmed=LA['n_unconfirmed'], by_als_height=LA['by_als_height'], leafoff_als=False,
          chm_acq_months=LA['chm_acq_months'])
# consistency with the register (stage 06, LA County)
L6 = F['S6.lidar']['value']
assert abs(la['present6'] - L6['present_6m']) < 1e-9 and abs(la['om_v2_confirmed'] - L6['om_v2']['confirmed']) < 1e-9 and la['n_sampled'] == L6['n_trees']
per['lacounty'] = la
ALLR = RUNS + ['lacounty']
CLS = ['[2, 4)', '[4, 8)', '[8, 12)', '[12, 16)', '[16, 20)', '[20, 40)']
by_cls = {}
for c in CLS:
    v = [per[r]['by_als_height'][c]['om_v2_far5'] for r in ALLR if c in per[r]['by_als_height'] and per[r]['by_als_height'][c]['n_far5'] >= 50]
    by_cls[c] = rng_(v)
v16 = [per[r]['by_als_height'][c]['om_v2_far5'] for r in ALLR for c in CLS[4:] if c in per[r]['by_als_height'] and per[r]['by_als_height'][c]['n_far5'] >= 50]
mono = [r for r in ALLR if all(per[r]['by_als_height'][a]['om_v2_far5'] >= per[r]['by_als_height'][b]['om_v2_far5'] for a, b in zip(CLS[:4], CLS[1:4]))]
new = [r for r in RUNS if r != 'camden2020']
# v24: derived quantities reported in the text (share of undetected trees that LiDAR confirms; ALS minus CHM acquisition in years)
CITY1 = F['S1.city']['value']
def _yr(s): return int(s[:4]) + ((int(s[5:7]) - 0.5) / 12 if len(s) >= 7 else 0.5)
for r in ALLR:
    q = per[r]; q['share_undetected_confirmed'] = q['present6'] * q['om_v2_confirmed'] / q['om_v2_all']
    q['chm_acq_main'] = CITY1[q['city']]['acq_main']
    q['als_minus_chm_years'] = [_yr(q['acq_start']) - _yr(q['chm_acq_main']), _yr(q['acq_end']) - _yr(q['chm_acq_main'])]
GAPY = [g for r in RUNS for g in per[r]['als_minus_chm_years']]
summ = dict(present10=rng_([per[r]['present10'] for r in ALLR]), share_undetected_confirmed=rng_([per[r]['share_undetected_confirmed'] for r in ALLR]),
            als_minus_chm_years=dict(min=float(min(GAPY)), max=float(max(GAPY)), lacounty=float(per['lacounty']['als_minus_chm_years'][0])),
            om_v1_all=rng_([per[r]['om_v1_all'] for r in ALLR]),n_cities_new=len({per[r]['city'] for r in RUNS}), n_acquisitions_new=len(RUNS), n_trees_new=sum(per[r]['n_sampled'] for r in new),
            n_sites_total=len({per[r]['city'] for r in ALLR}), n_trees_total=sum(per[r]['n_sampled'] for r in new) + la['n_sampled'],
            n_tiles_new=sum(per[r]['n_tiles'] for r in RUNS), gbytes_new=sum(per[r]['gbytes'] for r in RUNS),
            present6=rng_([per[r]['present6'] for r in ALLR]), present6_far5=rng_([per[r]['present6_far5'] for r in ALLR]),
            om_v2_all=rng_([per[r]['om_v2_all'] for r in ALLR]), om_v2_confirmed=rng_([per[r]['om_v2_confirmed'] for r in ALLR]),
            om_v1_confirmed=rng_([per[r]['om_v1_confirmed'] for r in ALLR]), diff_all_confirmed=rng_([per[r]['diff_all_confirmed'] for r in ALLR]),
            om_v2_unconfirmed=rng_([per[r]['om_v2_unconfirmed'] for r in ALLR]), om_v2_confirmed_far5=rng_([per[r]['om_v2_confirmed_far5'] for r in ALLR]),
            r_inv_als=rng_([per[r]['r_inv_als'] for r in ALLR]), by_als_height_far5=by_cls, ge16_far5=rng_(v16),
            n_runs_monotone_2_to_16=len(mono), runs_monotone_2_to_16=mono, argmin_present6=min(ALLR, key=lambda r: per[r]['present6']),
            v1_above_v2_confirmed_all=all(per[r]['om_v1_confirmed'] > per[r]['om_v2_confirmed'] for r in ALLR),
            confirmed_below_all=all(per[r]['om_v2_confirmed'] < per[r]['om_v2_all'] for r in ALLR),
            unconfirmed_above_confirmed=all(per[r]['om_v2_unconfirmed'] > per[r]['om_v2_confirmed'] for r in ALLR))
log(f"ALS: {summ['n_cities_new']} cities, {summ['n_trees_new']:,} trees, confirmed {summ['present6']}, v2 non-detection among confirmed {summ['om_v2_confirmed']}")
fact('S25.als', dict(per_run=per, summary=summ, classes=CLS, ea_files=EA, ahn4_gps=[dict(url=g['url'], date=g['date_adjusted_std']) for g in AHN]),
     'Airborne LiDAR check of the inventory: ALS-confirmed = maximum height above ground (DSM - DTM, IGN MNH, 3DEP HAG) >= 2 m within the 6 x 6 m '
     'window centred on the recorded position; CHM non-detection as in the manuscript (5 x 5 px maximum < 2 m); far5 = trees more than 5 m '
     'from the nearest building footprint; ALS height class = window maximum (2-4, 4-8, 8-12, 12-16, 16-20, >=20 m), classes with >= 50 trees.',
     'manuscript/v23_work/als (als_pipeline.py, als_summary.py); tiles listed with URL, size and SHA-256 in the run manifests', 'B')

# ------------------------------------------------------------------ S26.crown_tree
R = {r['city']: r for r in json.load(open('raw_inventories/crown_pertree_results.json'))}
S20 = F['S20.crown']['value']['per_city']; CA = F['S24.crown_adj']['value']['per_city']
pc = {}
for c, r in R.items():
    pc[c] = dict(kind=r['kind'], n=r['n_crown'], n_pop=r['n_pop'], coverage=r['coverage'], g=r['g'], median_crown=r['median_crown'],
                 gsd_m=S20[c]['gsd_m'], v2_det=r['v2_det'], v1_det=r['v1_det'],
                 c50_raw=r['v2_c50_raw'], c50_raw_flag=r['v2_c50_raw_flag'], c50_adj=r.get('v2_c50_adj'), c50_adj_flag=r.get('v2_c50_adj_flag'),
                 c90_adj=r.get('v2_c90_adj'), c90_adj_flag=r.get('v2_c90_adj_flag'), v1_c50_raw=r['v1_c50_raw'], v1_c50_adj=r.get('v1_c50_adj'),
                 c50_adj_bins=CA.get(c, {}).get('c50_adj'), c90_adj_bins=CA.get(c, {}).get('c90_adj'), n_s20=S20[c]['n'])
    assert abs(pc[c]['n'] - pc[c]['n_s20']) / pc[c]['n_s20'] < 0.01, (c, pc[c]['n'], pc[c]['n_s20'])
ADJ = [c for c in pc if pc[c]['c50_adj'] is not None and pc[c]['g'] is not None]
a = np.array([pc[c]['c50_adj'] for c in ADJ]); b = np.array([pc[c]['c50_adj_bins'] for c in ADJ]); gs = np.array([pc[c]['gsd_m'] for c in ADJ])
c90 = {c: pc[c]['c90_adj'] for c in ADJ}; reached = [v for v in c90.values() if v is not None and not math.isnan(v)]
rho_b, p_b = spearmanr(a, b); rho_g, p_g = spearmanr(a, gs)
raw_all = [pc[c]['c50_raw'] for c in pc]
summ26 = dict(n_cities=len(pc), n_trees=int(sum(pc[c]['n'] for c in pc)), n_cities_adj=len(ADJ), cities_adj=sorted(ADJ),
              c50_adj=dict(median=float(np.median(a)), q1=float(np.percentile(a, 25)), q3=float(np.percentile(a, 75)), min=float(a.min()), max=float(a.max()),
                           argmin=ADJ[int(a.argmin())], argmax=ADJ[int(a.argmax())]),
              c50_adj_bins_same=dict(median=float(np.median(b))), diff_vs_bins=dict(median=float(np.median(a - b)), min=float((a - b).min()), max=float((a - b).max())),
              rho_vs_bins=float(rho_b), rho_gsd=float(rho_g), p_gsd=float(p_g),
              n_left_adj=sum(1 for c in ADJ if pc[c]['c50_adj_flag'] == 'left'), left_adj=[c for c in ADJ if pc[c]['c50_adj_flag'] == 'left'],
              c90_adj=dict(median_reached=float(np.median(reached)), n_reached=len(reached), not_reached=sorted(c for c in ADJ if c90[c] is None or math.isnan(c90[c]))),
              c50_raw=dict(median=float(np.median(raw_all)), n=len(raw_all)),
              c50_raw_same=dict(median=float(np.median([pc[c]['c50_raw'] for c in ADJ]))),
              shift=dict(median=float(np.median([pc[c]['c50_adj'] - pc[c]['c50_raw'] for c in ADJ])), min=float(min(pc[c]['c50_adj'] - pc[c]['c50_raw'] for c in ADJ)),
                         max=float(max(pc[c]['c50_adj'] - pc[c]['c50_raw'] for c in ADJ))),
              cv_adj=float(np.std(a) / np.mean(a)), cv_raw_same=float(np.std([pc[c]['c50_raw'] for c in ADJ]) / np.mean([pc[c]['c50_raw'] for c in ADJ])))
log(f"crown per tree: adjusted c50 median {summ26['c50_adj']['median']:.2f} m ({len(ADJ)} cities), vs bins rho {rho_b:.2f}, vs GSD rho {rho_g:.2f} p {p_g:.2f}")
fact('S26.crown_tree', dict(per_city=pc, summary=summ26),
     'Crown diameter at 50 % / 90 % CHM v2 detection from an increasing isotonic regression of per-tree detection on the raw crown diameter '
     '(linear between fitted points); background-adjusted with the city gap-midpoint rate g by Abbott p\' = (p - g) / (1 - g); flag left = '
     'adjusted detection >= level at the smallest crown diameter; compared with the crown-class interpolation of S24.crown_adj and with the GSD.',
     'manuscript/v23_work/raw_inv (crown_pertree.py, crown_pertree_results.json); raw inventories re-downloaded 2026-11-19 (author archive)', 'B')

# ------------------------------------------------------------------ S16a.author
MP = {'P': 'P', 'Y': 'P', 'N': 'N', 'A': 'N', 'U': 'U'}
K1 = pd.read_csv(f'{SV}/cells_key.csv', dtype={'idx': str})
AP1 = pd.read_csv(f'{SV}/author_tool/author_labels_Q_2026-11-04.csv', dtype={'note': str})
M = K1.merge(AP1[['code', 'label']], on='code', how='left'); assert M.label.notna().all() and len(M) == 600
M['a'] = M.label.map(MP); assert M.a.notna().all()
strata = {}
for (c, s), g in M.groupby(['city', 'stratum']):
    P = int((g.a == 'P').sum()); N = int((g.a == 'N').sum()); U = int((g.a == 'U').sum()); p, lo, hi = wilson(P, P + N)
    strata[f'{c}|{s}'] = dict(n=int(len(g)), judged=P + N, P=P, N=N, U=U, p=p, lo=lo, hi=hi, dt_days_median=float(g.dt_days.median()))
J = M[M.a.isin(['P', 'N'])].copy(); J['y'] = (J.a == 'P').astype(int)
rng = np.random.default_rng(SEED + 21); B = 4000
ratios = {}
for c, num, den in (('taipei', 'omitted', 'detected'), ('taipei', 'omitted_sunward', 'detected'), ('dublin', 'omitted', 'detected'),
                    ('tokyo', 'omitted', 'detected'), ('lacounty', 'lidar_unconfirmed', 'lidar_present')):
    x = J[(J.city == c) & (J.stratum == num)].y.values; y = J[(J.city == c) & (J.stratum == den)].y.values; Rb = []
    for _ in range(B):
        ra = rng.choice(x, len(x)).mean(); rb = rng.choice(y, len(y)).mean()
        if rb > 0: Rb.append(ra / rb)
    ratios[f'{c}|{num}/{den}'] = dict(ratio=float(x.mean() / y.mean()), lo=float(np.percentile(Rb, 2.5)), hi=float(np.percentile(Rb, 97.5)), n_num=int(len(x)), n_den=int(len(y)))
# the point ratios must equal the author_pass1 set of stage 16 (same labels)
AREF = F['S16.presence']['value']['summary']['by_label_set']['author_pass1']
for k, v in ratios.items(): assert abs(v['ratio'] - AREF['ratios'][k]['ratio']) < 1e-9, k
assert int(J.shape[0]) == AREF['judged']
TR = F['S16.presence']['value']['summary']['raters']
s16a = dict(n_cells=int(len(M)), judged=int(len(J)), judged_share=float(len(J) / len(M)), U_share=float((M.a == 'U').mean()), strata=strata, ratios=ratios,
            repeat=TR['repeat_author'], agreement_with_claude=TR['pass1'],
            claude_only=F['S16.presence']['value']['summary']['by_label_set']['assistant_pass1'],
            consensus_final=F['S16.presence']['value']['summary']['by_label_set']['final'])
assert all(v['lo'] < 1 < v['hi'] for v in ratios.values())
log('author single rater: ' + ', '.join(f"{k} {v['ratio']:.2f} ({v['lo']:.2f}-{v['hi']:.2f})" for k, v in ratios.items()))
fact('S16a.author', dict(summary=s16a),
     'Street-level presence check with the author as single rater: blind pass-1 labels of the author on the 600 stage-16 images (Y = P, A = N), '
     'share labelled present among judged images (Wilson 95 %), within-city ratio of undetected to detected trees (bootstrap 4,000, seed 20261125); '
     'repeat = the author\'s labels on 60 re-coded pass-1 images; Claude labels and the two-rater consensus kept for comparison.',
     'streetview16 (cells_key.csv, author_tool/author_labels_Q_2026-11-04.csv), stage 16 register', 'B')
save()
