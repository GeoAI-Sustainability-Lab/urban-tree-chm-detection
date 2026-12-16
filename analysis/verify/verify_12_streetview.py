# -*- coding: utf-8 -*-
"""Stage 12  Street-level confirmation of omitted trees with Mapillary semantic segmentations (fact S12.streetview, class C).

Question: of the inventory trees >= 8 m that CHM v2 omits, how many are visibly present at street level?
Design
  * per city, two samples of 200 trees >= 8 m (seed fixed): 'omitted' (v2 window maximum < 2 m) and 'detected' (>= 2 m);
  * per tree, Mapillary images within 30 m whose camera looks at the tree (distance 5-30 m, |compass - bearing| <= 30 deg,
    not panoramic); up to 2 images, closest in time to the CHM acquisition date;
  * per image, the published Mapillary segmentation (detections endpoint, class nature--vegetation) is decoded from the
    vector tile; the score is the vegetation area fraction inside the window that should contain the tree crown:
    horizontal 21 deg either side of the tree bearing (assumed 70 deg horizontal field of view), vertical upper 60 % of
    the frame (a tree >= 8 m seen from <= 30 m rises above the horizon);
  * tree score = maximum over its images; 'visible' = score >= tau;
  * a calibration on Los Angeles County trees whose presence is known from airborne LiDAR (stage 6) was attempted
    (300 present + all absent trees >= 8 m with images); its AUC is reported as is. The LiDAR-absent set is dominated by
    pixels with HAG exactly 0 (ground or no-data) and most have canopy within 8 m, so no absolute presence share is derived;
  * what is reported per city is the contrast between omitted and detected trees (AUC of detected over omitted), a
    group-level check that omitted trees carry less vegetation in the crown window than detected trees of the same city.
Outputs streetview/trees.csv (one row per sampled tree), streetview/images.csv, and the fact.
API responses are cached under streetview/cache so the stage is re-runnable offline."""
import os, sys, json, math, time, base64, urllib.request, urllib.parse, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import mapbox_vector_tile as mvt
from shapely.geometry import shape, box

SEED = 20261025; N_PER = 200; HMIN = 8.0; R_SEARCH = 30; D_MIN, D_MAX = 5, 30; OFF_MAX = 30; HFOV = 70; WIN_HALF = 21; Y_TOP = 0.60; N_IMG = 2
SV = os.path.join(DATA, 'streetview'); CACHE = os.path.join(SV, 'cache'); os.makedirs(CACHE, exist_ok=True)
TOKEN = json.load(open(os.path.join(DATA, 'secrets', 'mapillary.json')))['access_token']

def api(url, key):
    p = os.path.join(CACHE, key + '.json')
    if os.path.exists(p): return json.load(open(p))
    err = None
    for k in range(6):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'Authorization': f'OAuth {TOKEN}'}), timeout=60))
            json.dump(r, open(p, 'w')); return r
        except urllib.error.HTTPError as e:
            err = e
            if e.code == 429: time.sleep(30 * (k + 1))
            elif e.code in (400, 404): json.dump({'data': []}, open(p, 'w')); return {'data': []}
            else: time.sleep(5)
        except Exception as e:
            err = e; time.sleep(5)
    log(f'API failed {key}: {err}'); return {'data': []}

def bearing(lon1, lat1, lon2, lat2):
    y = math.sin(math.radians(lon2 - lon1)) * math.cos(math.radians(lat2))
    x = math.cos(math.radians(lat1)) * math.sin(math.radians(lat2)) - math.sin(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.cos(math.radians(lon2 - lon1))
    return (math.degrees(math.atan2(y, x)) + 360) % 360
def dist(lon1, lat1, lon2, lat2):
    return math.hypot((lon2 - lon1) * 111320 * math.cos(math.radians(lat1)), (lat2 - lat1) * 110540)

def search(lon, lat, key):
    d = R_SEARCH / 111320; bbox = f'{lon - d / math.cos(math.radians(lat))},{lat - d},{lon + d / math.cos(math.radians(lat))},{lat + d}'
    u = 'https://graph.mapillary.com/images?' + urllib.parse.urlencode(dict(fields='id,captured_at,compass_angle,geometry,is_pano', bbox=bbox, limit=200))
    return api(u, 's_' + key).get('data', [])

def candidates(lon, lat, acq, key):
    out = []
    for img in search(lon, lat, key):
        if img.get('is_pano') or 'compass_angle' not in img: continue
        glon, glat = img['geometry']['coordinates']; d = dist(glon, glat, lon, lat)
        if not (D_MIN <= d <= D_MAX): continue
        b = bearing(glon, glat, lon, lat); off = ((img['compass_angle'] - b + 180) % 360) - 180      # signed: tree left (<0) or right (>0) of the optical axis
        if abs(off) > OFF_MAX: continue
        t = pd.Timestamp(img['captured_at'], unit='ms')
        out.append(dict(image_id=img['id'], captured=t.strftime('%Y-%m-%d'), dt_days=abs((t - acq).days) if pd.notna(acq) else 9999, dist=d, off=off))
    out.sort(key=lambda r: (r['dt_days'], abs(r['off'])))
    return out[:N_IMG]

def veg_score(image_id, off):
    r = api(f'https://graph.mapillary.com/{image_id}/detections?' + urllib.parse.urlencode(dict(fields='value,geometry', limit=1000)), 'd_' + str(image_id))
    xc = 0.5 + off / HFOV; w = WIN_HALF / HFOV
    win = box(max(0, xc - w), 0, min(1, xc + w), Y_TOP); area = 0.0; n_veg = 0
    for d in r.get('data', []):
        if d.get('value') != 'nature--vegetation': continue
        n_veg += 1
        try:
            t = mvt.decode(base64.b64decode(d['geometry']), default_options=dict(y_coord_down=True))
        except TypeError:
            t = mvt.decode(base64.b64decode(d['geometry']), y_coord_down=True)
        for layer in t.values():
            ext = layer['extent']
            for f in layer['features']:
                try:
                    g = shape(f['geometry']); g = g.buffer(0)
                    from shapely.affinity import scale
                    g = scale(g, 1 / ext, 1 / ext, origin=(0, 0)); area += g.intersection(win).area
                except Exception: pass
    return area / win.area if win.area > 0 else np.nan, len(r.get('data', [])), n_veg

def process_tree(row):
    key = f"{row['city']}_{row['idx']}"
    acq = pd.to_datetime(row['acq'], errors='coerce')
    cands = candidates(row['lon'], row['lat'], acq, key)
    best = -1.0; imgs = []
    for c in cands:
        s, n_det, n_veg = veg_score(c['image_id'], c['off'])
        if n_det == 0: continue                       # no segmentation published for this image
        c.update(score=s, n_det=n_det, n_veg=n_veg); imgs.append(c); best = max(best, s)
    return dict(row, n_cand=len(cands), n_img=len(imgs), score=best if imgs else np.nan,
                dt_days=min([c['dt_days'] for c in imgs]) if imgs else np.nan), [dict(c, city=row['city'], idx=row['idx']) for c in imgs]

def sample_city(c):
    T = load(c, keep_nontree=True); T = T[T.height_m >= HMIN]      # v21: same frame and index labels as the cached sample
    rng = np.random.default_rng(SEED)
    rows = []
    for grp, sel in (('omitted', T.miss2 == 1), ('detected', T.miss2 == 0)):
        S = T[sel]
        if len(S) == 0: continue
        S = S.sample(min(N_PER, len(S)), random_state=int(rng.integers(1 << 31)))
        S = S[~S.nontree]                                               # v21: non-tree records leave the sample after the draw
        for i, r in S.iterrows(): rows.append(dict(city=c, idx=i, group=grp, lon=r.lon, lat=r.lat, height_m=r.height_m, acq=r.acq, leafoff=int(r.leafoff), shaded=int(r.shaded) if pd.notna(r.shaded) else 0))
    return rows

def sample_la_validation():
    L = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv'), low_memory=False)
    L = L[(L.height_m >= HMIN) & L.v1_max5.notna() & L.v2_max5.notna()]
    L['present'] = L.lid_max1 >= 2
    rng = np.random.default_rng(SEED + 1)
    pres = L[L.present].sample(300, random_state=int(rng.integers(1 << 31))); absn = L[~L.present]
    pres = pres[~nontree_mask(pres.species)]; absn = absn[~nontree_mask(absn.species)]      # v21
    rows = []
    for grp, S in (('lidar_present', pres), ('lidar_absent', absn)):
        for i, r in S.iterrows(): rows.append(dict(city='lacounty', idx=f'L{i}', group=grp, lon=r.lon, lat=r.lat, height_m=r.height_m, acq=r.v1_acq, leafoff=0, shaded=int(r.shaded) if pd.notna(r.shaded) else 0))
    return rows

if __name__ == '__main__':
    only = sys.argv[1:]
    rows = sample_la_validation()
    for c in CITIES:
        if only and c not in only: continue
        rows += sample_city(c)
    log(f'{len(rows)} trees to query')
    trees, images = [], []
    with cf.ThreadPoolExecutor(5) as ex:
        for k, (t, ims) in enumerate(ex.map(process_tree, rows)):
            trees.append(t); images += ims
            if k % 200 == 0: log(f'  {k}/{len(rows)}')
    TR = pd.DataFrame(trees); IM = pd.DataFrame(images)
    TR.to_csv(os.path.join(SV, 'trees.csv'), index=False); IM.to_csv(os.path.join(SV, 'images.csv'), index=False)
    # ---- calibration attempt on LA LiDAR (reported as is; the LiDAR-absent set is dominated by zero / no-data pixels)
    from sklearn.metrics import roc_auc_score
    Vc = TR[TR.group.isin(['lidar_present', 'lidar_absent']) & TR.score.notna()]
    yv = (Vc.group == 'lidar_present').astype(int).values; sv = Vc.score.values
    auc_lidar = float(roc_auc_score(yv, sv)) if len(set(yv)) == 2 else None
    best = None
    for tau in np.round(np.arange(0.02, 0.61, 0.01), 2):
        pred = sv >= tau; sens = pred[yv == 1].mean(); spec = (~pred[yv == 0]).mean()
        if best is None or sens + spec > best[1] + best[2]: best = (float(tau), float(sens), float(spec))
    tau, sens, spec = best
    LA = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv'), low_memory=False); LA = LA[~nontree_mask(LA.species)]; LAa = LA[(LA.height_m >= HMIN) & (LA.lid_max1 < 2)]
    calib = dict(n_present=int((yv == 1).sum()), n_absent=int((yv == 0).sum()), auc=auc_lidar, youden_tau=tau, sens=sens, spec=spec,
                 mean_score_present=float(sv[yv == 1].mean()), mean_score_absent=float(sv[yv == 0].mean()),
                 absent_pool_n=int(len(LAa)), absent_share_hag_zero=float((LAa.lid_max1 == 0).mean()), absent_share_canopy_within_8m=float((LAa.lid_max4 >= 2).mean()))
    # ---- per city: score of omitted versus detected trees (group-level contrast; no absolute presence share is derived)
    per = {}
    for c in CITIES:
        if only and c not in only: continue
        d = TR[(TR.city == c) & TR.group.isin(['omitted', 'detected']) & TR.score.notna()]
        o = d[d.group == 'omitted'].score.values; t = d[d.group == 'detected'].score.values
        n_o = int((TR[(TR.city == c) & (TR.group == 'omitted')]).shape[0]); n_t = int((TR[(TR.city == c) & (TR.group == 'detected')]).shape[0])
        e = dict(n_sampled_omitted=n_o, n_sampled_detected=n_t, n_img_omitted=int(len(o)), n_img_detected=int(len(t)),
                 coverage_omitted=float(len(o) / n_o) if n_o else None, coverage_detected=float(len(t) / n_t) if n_t else None,
                 median_score_omitted=float(np.median(o)) if len(o) else None, median_score_detected=float(np.median(t)) if len(t) else None,
                 mean_score_omitted=float(o.mean()) if len(o) else None, mean_score_detected=float(t.mean()) if len(t) else None,
                 auc_detected_vs_omitted=float(roc_auc_score(np.r_[np.ones(len(t)), np.zeros(len(o))], np.r_[t, o])) if len(o) >= 30 and len(t) >= 30 else None,
                 median_dt_days=float(d.dt_days.median()) if len(d) else None)
        per[c] = e
    ok = [c for c in per if per[c]['auc_detected_vs_omitted'] is not None]
    aucs = [per[c]['auc_detected_vs_omitted'] for c in ok]
    summ = dict(n_trees_queried=int(len(TR)), n_images_scored=int(len(IM)), coverage_median=float(np.nanmedian([per[c]['coverage_omitted'] for c in per])),
                cities_ge30=len(ok), auc_median=float(np.median(aucs)) if aucs else None, auc_min=float(np.min(aucs)) if aucs else None, auc_max=float(np.max(aucs)) if aucs else None,
                cities_auc_gt_0_5=int(sum(a > 0.5 for a in aucs)), cities_auc_ge_0_6=int(sum(a >= 0.6 for a in aucs)),
                mean_score_omitted_median=float(np.median([per[c]['mean_score_omitted'] for c in ok])), mean_score_detected_median=float(np.median([per[c]['mean_score_detected'] for c in ok])),
                median_dt_days_median=float(np.nanmedian([per[c]['median_dt_days'] for c in per if per[c]['median_dt_days'] is not None])), lidar_calibration=calib)
    fact('S12.streetview', dict(summary=summ, per_city=per),
         'Mapillary semantic segmentation (nature--vegetation) area fraction in the crown window of images looking at sampled trees >= 8 m; '
         'per city the score of omitted versus detected trees (AUC of detected over omitted, cities with >= 30 scored trees per group); '
         'LA County LiDAR calibration reported as attempted (AUC of LiDAR-present over LiDAR-absent); no absolute presence share is derived.',
         'streetview/trees.csv, streetview/images.csv (Mapillary Graph API, cached responses)', 'C',
         note=f'seed {SEED}; images <= {D_MAX} m, |offset| <= {OFF_MAX} deg, up to {N_IMG} per tree; window +-{WIN_HALF} deg of {HFOV} deg HFOV, upper {Y_TOP:.0%} of frame; '
              'LiDAR-absent trees: 76% have HAG maximum exactly 0 within 6 m (ground or no-data) and 62% have canopy within 8 m, so they are not a clean negative set')
    save(); log(json.dumps(summ))
