# -*- coding: utf-8 -*-
"""Stage 16  Street-level visual check of tree presence at inventory locations (fact S16.presence, class C).

Question: when CHM v2 omits an inventory tree >= 8 m, is there a tree at the recorded location around the CHM acquisition date?
Design
  * strata of inventory trees >= 8 m (seeded random order within each stratum):
      Taipei   omitted without sunward flag, omitted with sunward flag, detected;
      Dublin   omitted, detected;          Tokyo   omitted, detected;
      Los Angeles County (LiDAR check)     LiDAR-confirmed (lid_max1 >= 2 m), LiDAR-unconfirmed;
    trees are taken in that random order until the stratum target is reached among trees with a usable image;
  * usable image: Mapillary image whose computed camera position is 4-20 m from the tree, captured within 3 years of the anchor
    date (the tree's CHM acquisition date; for the LiDAR strata the LiDAR year, mid-2016), with computed pose; perspective and
    fisheye images must look towards the tree (|computed compass - bearing| <= 35 deg); 360-degree images are cropped
    towards the tree. Images are ranked by |capture - anchor|, then distance; the best image is labelled, the next one
    (other sequence) is kept for trees whose first image cannot be judged;
  * the recorded tree position and all other inventory trees within 40 m are projected into the image with the computed
    pose and camera model (OpenSfM conventions used by Mapillary: world east-north-up to camera, perspective / fisheye /
    spherical); the target is a vertical bar from 1.6 m below the camera to 5 m above it, neighbours are small ticks;
  * label sheets are shuffled across cities and strata and carry random cell codes only, so the CHM result is not visible
    to the interpreter. Labels per image: P tree at the recorded position, Y young tree (thin stem, stakes), A no tree at a
    clearly visible recorded position, U cannot judge (occluded, out of frame, ambiguous registration, too dark or blurred);
  * a random 10 % of cells is re-rendered with new codes and labelled again (intra-interpreter agreement).
Sub-commands: sample | download | sheets | relabel_sheets | analyze.  API responses and images are cached under
streetview16/ so the stage re-runs offline."""
import os, sys, json, math, time, random, urllib.request, urllib.parse, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

SEED = 20261104; HMIN = 8.0; R_BOX = 22; D_MIN, D_MAX = 4.0, 20.0; OFF_MAX = 35.0; DT_MAX = 3 * 365
LA_ANCHOR = pd.Timestamp('2016-06-30')
TARGETS = {('taipei', 'omitted'): 150, ('taipei', 'omitted_sunward'): 60, ('taipei', 'detected'): 90,
           ('dublin', 'omitted'): 60, ('dublin', 'detected'): 30, ('tokyo', 'omitted'): 60, ('tokyo', 'detected'): 30,
           ('lacounty', 'lidar_present'): 60, ('lacounty', 'lidar_unconfirmed'): 60}
D16 = os.path.join(DATA, 'streetview16'); CACHE = os.path.join(D16, 'cache'); IMG = os.path.join(D16, 'img'); SH = os.path.join(D16, 'sheets')
for p in (CACHE, IMG, SH): os.makedirs(p, exist_ok=True)
TOKEN = json.load(open(os.path.join(DATA, 'secrets', 'mapillary.json')))['access_token']
FIELDS = 'id,captured_at,compass_angle,computed_compass_angle,computed_geometry,geometry,is_pano,camera_type,camera_parameters,width,height,computed_rotation,sequence'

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

def enu(lon0, lat0, lon, lat):
    return (lon - lon0) * 111320 * math.cos(math.radians(lat0)), (lat - lat0) * 110540

def search(lon, lat, anchor, key):
    d = R_BOX / 110540; dl = R_BOX / (111320 * math.cos(math.radians(lat)))
    t0 = (anchor - pd.Timedelta(days=DT_MAX)).strftime('%Y-%m-%dT00:00:00Z'); t1 = (anchor + pd.Timedelta(days=DT_MAX)).strftime('%Y-%m-%dT23:59:59Z')
    u = 'https://graph.mapillary.com/images?' + urllib.parse.urlencode(dict(fields=FIELDS, bbox=f'{lon - dl},{lat - d},{lon + dl},{lat + d}', limit=200,
                                                                             start_captured_at=t0, end_captured_at=t1))
    return api(u, 's16_' + key).get('data', [])

def candidates(lon, lat, anchor, key):
    out = []
    for im in search(lon, lat, anchor, key):
        if not im.get('computed_rotation') or not im.get('camera_parameters'): continue
        g = (im.get('computed_geometry') or im.get('geometry') or {}).get('coordinates')
        if not g: continue
        e, n = enu(g[0], g[1], lon, lat); dist = math.hypot(e, n)
        if not (D_MIN <= dist <= D_MAX): continue
        ct = im.get('camera_type') or ('spherical' if im.get('is_pano') else 'perspective')
        if ct in ('spherical', 'equirectangular'): off = 0.0
        else:
            cca = im.get('computed_compass_angle', im.get('compass_angle'))
            if cca is None: continue
            b = (math.degrees(math.atan2(e, n)) + 360) % 360; off = ((b - cca + 180) % 360) - 180
            if abs(off) > OFF_MAX: continue
        if not in_frame(im, e, n): continue
        t = pd.Timestamp(im['captured_at'], unit='ms')
        out.append(dict(image_id=str(im['id']), captured=t.strftime('%Y-%m-%d'), dt_days=int(abs((t - anchor).days)), dist=round(dist, 2),
                        off=round(off, 1), camera_type=ct, seq=im.get('sequence')))
    out.sort(key=lambda r: (r['dt_days'] // 30, r['dist']))            # month-level time rank, then distance
    keep, seqs = [], set()
    for c in out:
        if c['seq'] in seqs: continue
        keep.append(c); seqs.add(c['seq'])
        if len(keep) == 3: break
    return keep

def strata_frames():
    rng = np.random.default_rng(SEED); S = {}
    for c in ('taipei', 'dublin', 'tokyo'):
        T = load(c, keep_nontree=True); T = T[T.height_m >= HMIN]
        sel = {'omitted': (T.miss2 == 1) & ((T.shaded != 1) if c == 'taipei' else True), 'detected': T.miss2 == 0}
        if c == 'taipei': sel['omitted_sunward'] = (T.miss2 == 1) & (T.shaded == 1)
        for g, m in sel.items():
            F = T[m].copy(); F['anchor'] = pd.to_datetime(F.acq, errors='coerce'); F = F[F.anchor.notna()]
            S[(c, g)] = F.sample(frac=1, random_state=int(rng.integers(1 << 31)))
    L = pd.read_csv(os.path.join(DATA, 'lidar_la_trees.csv'), low_memory=False)
    L = L[(L.height_m >= HMIN) & L.v2_max5.notna()].copy(); L['miss2'] = (L.v2_max5 < 2).astype(int); L['anchor'] = LA_ANCHOR
    for g, m in (('lidar_present', L.lid_max1 >= 2), ('lidar_unconfirmed', L.lid_max1 < 2)):
        S[('lacounty', g)] = L[m].sample(frac=1, random_state=int(rng.integers(1 << 31)))
    return S

def cmd_sample():
    S = strata_frames(); rows = []
    for (c, g), F in S.items():
        need = TARGETS[(c, g)]; got = 0; tried = 0; it = iter(F.iterrows())
        with cf.ThreadPoolExecutor(6) as ex:
            while got < need and tried < 8 * need:
                batch = []
                for _ in range(24):
                    try: batch.append(next(it))
                    except StopIteration: break
                if not batch: break
                res = list(ex.map(lambda ir: (ir, candidates(ir[1].lon, ir[1].lat, ir[1].anchor, f'{c}_{ir[0]}')), batch))
                for (i, r), cands in res:
                    tried += 1
                    rec = dict(city=c, stratum=g, idx=str(i), lon=r.lon, lat=r.lat, height_m=r.height_m, miss2=int(r.miss2),
                               shaded=int(r.shaded) if pd.notna(r.get('shaded', np.nan)) else 0, anchor=r.anchor.strftime('%Y-%m-%d'),
                               n_cand=len(cands), cands=json.dumps(cands), order=tried, used=0)
                    if cands and got < need: rec['used'] = 1; got += 1
                    rows.append(rec)
        log(f'{c} {g}: {got}/{need} with images after {tried} trees tried')
    R = pd.DataFrame(rows); R.to_csv(os.path.join(D16, 'sample.csv'), index=False); return R

# ---------------------------------------------------------------- images and projection
def entity(iid):
    return api(f'https://graph.mapillary.com/{iid}?' + urllib.parse.urlencode(dict(fields=FIELDS + ',thumb_2048_url,thumb_original_url,computed_altitude')), 'e16_' + iid)

def fetch_image(iid):
    p = os.path.join(IMG, iid + '.jpg')
    if os.path.exists(p) and os.path.getsize(p) > 1000: return p
    m = entity(iid); spher = (m.get('camera_type') in ('spherical', 'equirectangular'))
    url = m.get('thumb_original_url') if spher else m.get('thumb_2048_url')
    url = url or m.get('thumb_2048_url')
    if not url: return None
    for k in range(4):
        try:
            open(p, 'wb').write(urllib.request.urlopen(url, timeout=120).read()); return p
        except Exception: time.sleep(5)
    return None

def orientation(m):
    """'upright', 'flip180' (sensor upside down relative to the served image) or 'rolled90' (not used)."""
    if (m.get('camera_type') or '') in ('spherical', 'equirectangular'): return 'upright'
    up = Rot.from_rotvec(m['computed_rotation']).as_matrix() @ np.array([0.0, 0.0, 1.0])
    if abs(up[0]) > abs(up[1]): return 'rolled90'
    return 'flip180' if up[1] > 0 else 'upright'

def project(m, Wt, Ht, de, dn, dz):
    """world offset (east, north, up) from the camera -> pixel (u, v) in a Wt x Ht copy of the served image; None if behind.
    The served image is upright; when the computed pose is upside down relative to it, the projection is turned by 180 deg."""
    R = Rot.from_rotvec(m['computed_rotation']).as_matrix(); X = R @ np.array([de, dn, dz], float)
    ct = m.get('camera_type') or 'perspective'
    if ct in ('spherical', 'equirectangular'):
        lon = math.atan2(X[0], X[2]); lat = math.atan2(-X[1], math.hypot(X[0], X[2]))
        return Wt * (0.5 + lon / (2 * math.pi)), Ht * (0.5 - lat / math.pi)
    if X[2] <= 0.05: return None
    f, k1, k2 = (list(m['camera_parameters']) + [0, 0, 0])[:3]; S = max(Wt, Ht)
    xn, yn = X[0] / X[2], X[1] / X[2]
    if ct == 'fisheye':
        r = math.hypot(xn, yn); th = math.atan(r); thd = th * (1 + k1 * th ** 2 + k2 * th ** 4); s = thd / r if r > 1e-9 else 1.0
        u, v = Wt / 2 + f * S * xn * s, Ht / 2 + f * S * yn * s
    else:
        r2 = xn * xn + yn * yn; d = 1 + k1 * r2 + k2 * r2 * r2
        u, v = Wt / 2 + f * S * xn * d, Ht / 2 + f * S * yn * d
    if orientation(m) == 'flip180': u, v = Wt - u, Ht - v
    return u, v

def in_frame(m, de, dn):
    """target bar (1.6 m below to 2.5 m above the camera) inside the frame with a 4 % side margin"""
    ct = m.get('camera_type') or 'perspective'
    if ct in ('spherical', 'equirectangular'): return True
    if orientation(m) == 'rolled90' or not m.get('width'): return False
    W, H = m['width'], m['height']
    b = project(m, W, H, de, dn, -1.6); t = project(m, W, H, de, dn, 2.5)
    if b is None or t is None: return False
    return (0.04 * W <= b[0] <= 0.96 * W) and (0.04 * W <= t[0] <= 0.96 * W) and (-0.05 * H <= t[1] <= 1.0 * H) and (0.1 * H <= b[1] <= 1.25 * H)

_NB = {}
def neighbours(city):
    if city not in _NB:
        T = load(city); lon0, lat0 = float(T.lon.mean()), float(T.lat.mean())
        xy = np.c_[(T.lon.values - lon0) * 111320 * math.cos(math.radians(lat0)), (T.lat.values - lat0) * 110540]
        _NB[city] = (cKDTree(xy), T.lon.values, T.lat.values, lon0, lat0)
    return _NB[city]

FIGSTYLE = False          # True: white overlays with black outline (figure), False: magenta and cyan (label sheets)
def render(row, cand, code, cell_w=700):
    from PIL import Image, ImageDraw, ImageFont
    p = fetch_image(cand['image_id'])
    if p is None: return None
    m = entity(cand['image_id']); im = Image.open(p).convert('RGB'); Wt, Ht = im.size
    g = (m.get('computed_geometry') or m.get('geometry'))['coordinates']
    ct = m.get('camera_type') or 'perspective'; spher = ct in ('spherical', 'equirectangular')
    de, dn = enu(g[0], g[1], row['lon'], row['lat'])
    base = project(m, Wt, Ht, de, dn, -1.6); top = project(m, Wt, Ht, de, dn, 2.4)
    if base is None or top is None: return None
    # crop
    if spher:
        cx = base[0]; half = Wt * 50 / 360
        el_top = 0.5 - 55 / 180; el_bot = 0.5 + 35 / 180
        box = (cx - half, Ht * el_top, cx + half, Ht * el_bot)
    else:
        box = (0, 0, Wt, Ht)
    # wrap-around for panoramas
    if spher and (box[0] < 0 or box[2] > Wt):
        sh = int(Wt / 2 - cx); im = Image.fromarray(np.roll(np.asarray(im), sh, axis=1)); dxs = sh
        box = (box[0] + sh, box[1], box[2] + sh, box[3])
    else: dxs = 0
    crop = im.crop(tuple(int(round(v)) for v in box)); sc = cell_w / crop.size[0]; crop = crop.resize((cell_w, int(crop.size[1] * sc)))
    def tr(uv):
        u = uv[0] + dxs
        if spher: u = (u % Wt)
        return ((u - box[0]) * sc, (uv[1] - box[1]) * sc)
    dr = ImageDraw.Draw(crop)
    # neighbours within 40 m of the camera
    kd, LON, LAT, lon0, lat0 = neighbours(row['city'])
    cx_, cy_ = (g[0] - lon0) * 111320 * math.cos(math.radians(lat0)), (g[1] - lat0) * 110540
    for j in kd.query_ball_point([cx_, cy_], 40):
        e2, n2 = enu(g[0], g[1], LON[j], LAT[j])
        if abs(LON[j] - row['lon']) < 1e-7 and abs(LAT[j] - row['lat']) < 1e-7: continue
        b2 = project(m, Wt, Ht, e2, n2, -1.6)
        if b2 is None: continue
        u, v = tr(b2)
        if 0 <= u < crop.size[0] and 0 <= v < crop.size[1] + 40:
            if FIGSTYLE:
                dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(0, 0, 0), width=4); dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 255, 255), width=2)
            else:
                dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 230, 255), width=2); dr.line([u, v - 14, u, v - 5], fill=(0, 230, 255), width=2)
    # acceptance window: +-2 m across the line of sight at the record, drawn as dashed lines from the ground to 4 m
    dd = math.hypot(de, dn); px_, py_ = -dn / dd, de / dd
    for sgn in (-1, 1):
        b2 = project(m, Wt, Ht, de + sgn * 2.0 * px_, dn + sgn * 2.0 * py_, -1.6); t2 = project(m, Wt, Ht, de + sgn * 2.0 * px_, dn + sgn * 2.0 * py_, 2.4)
        if b2 is None or t2 is None: continue
        (u0, v0), (u1, v1) = tr(b2), tr(t2)
        for k in range(10):
            f0, f1 = k / 10, (k + 0.5) / 10
            seg = [u0 + (u1 - u0) * f0, v0 + (v1 - v0) * f0, u0 + (u1 - u0) * f1, v0 + (v1 - v0) * f1]
            if FIGSTYLE: dr.line(seg, fill=(0, 0, 0), width=6); dr.line(seg, fill=(255, 255, 255), width=3)
            else: dr.line(seg, fill=(255, 0, 200), width=2)
    ub, vb = tr(base); ut, vt = tr(top)
    fg = (255, 255, 255) if FIGSTYLE else (255, 0, 200)
    for w, col in ((9 if FIGSTYLE else 7, (0, 0, 0)), (4 if FIGSTYLE else 3, fg)):
        dr.line([ub, vb, ut, vt], fill=col, width=w)
    if FIGSTYLE: dr.ellipse([ub - 11, vb - 11, ub + 11, vb + 11], outline=(0, 0, 0), width=6)
    dr.ellipse([ub - 10, vb - 10, ub + 10, vb + 10], outline=fg, width=3)
    font = ImageFont.truetype(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts', 'NotoSansTC-Bold.ttf'), 22)
    if code:
        txt = f"{code}  {cand['captured'][:7]}  {cand['dist']:.0f} m  {ct[:4]}"
        tw = dr.textlength(txt, font=font); dr.rectangle([0, 0, tw + 12, 30], fill=(0, 0, 0)); dr.text((6, 2), txt, fill=(255, 255, 255), font=font)
    return crop

def make_sheets(cells, prefix, per=6, cols=2):
    from PIL import Image
    files = []
    for s in range(0, len(cells), per):
        chunk = cells[s:s + per]; ims = [c[1] for c in chunk]
        cw = 700; rh = [max(im.size[1] for im in ims[k:k + cols]) for k in range(0, len(ims), cols)]
        sheet = Image.new('RGB', (cols * cw + (cols + 1) * 10, sum(rh) + (len(rh) + 1) * 10), (255, 255, 255))
        y = 10
        for r, k in enumerate(range(0, len(ims), cols)):
            x = 10
            for im in ims[k:k + cols]: sheet.paste(im, (x, y)); x += cw + 10
            y += rh[r] + 10
        fn = os.path.join(SH, f'{prefix}_{s // per + 1:03d}.jpg'); sheet.save(fn, quality=88); files.append(fn)
    return files

def code_gen(rng, used):
    A = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
    while True:
        c = A[rng.integers(len(A))] + str(rng.integers(10)) + A[rng.integers(len(A))] + str(rng.integers(10))
        if c not in used: used.add(c); return c

def cmd_sheets(round_=1):
    R = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str}); R = R[R.used == 1]
    if round_ == 2:                                   # second image for trees whose first image was U
        L1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv')); K1 = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str})
        U = K1.merge(L1, on='code'); U = U[U.label == 'U']
        R = R.merge(U[['city', 'idx']], on=['city', 'idx'])
    rng = np.random.default_rng(SEED + round_); used = set()
    keyf = os.path.join(D16, 'cells_key.csv' if round_ == 1 else f'cells_key_r{round_}.csv')
    if round_ != 1 and os.path.exists(os.path.join(D16, 'cells_key.csv')):
        used |= set(pd.read_csv(os.path.join(D16, 'cells_key.csv')).code)
    jobs = []
    for _, r in R.iterrows():
        cands = json.loads(r.cands)
        k = round_ - 1
        if k < len(cands): jobs.append((r, cands[k]))
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: fetch_image(j[1]['image_id']), jobs))
    cells, keys = [], []
    order = rng.permutation(len(jobs))
    for i in order:
        r, cand = jobs[i]; code = code_gen(rng, used)
        try: im = render(r, cand, code)
        except Exception as e: log(f'render failed {r.city} {r.idx}: {e}'); im = None
        if im is None: continue
        cells.append((code, im)); keys.append(dict(code=code, city=r.city, stratum=r.stratum, idx=r.idx, image_id=cand['image_id'], captured=cand['captured'],
                                                   dt_days=cand['dt_days'], dist=cand['dist'], camera_type=cand['camera_type'], round=round_))
    pd.DataFrame(keys).to_csv(keyf, index=False)
    files = make_sheets(cells, f'r{round_}')
    log(f'round {round_}: {len(cells)} cells on {len(files)} sheets')

def cmd_relabel_sheets():
    K = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str}); rng = np.random.default_rng(SEED + 99)
    sub = K.sample(frac=0.10, random_state=int(rng.integers(1 << 31)))
    R = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str}).set_index(['city', 'idx'])
    used = set(K.code); cells, keys = [], []
    for _, k in sub.iterrows():
        r = R.loc[(k.city, k.idx)]; r = r.copy(); r['city'] = k.city; r['idx'] = k.idx
        cand = [c for c in json.loads(r.cands) if c['image_id'] == str(k.image_id)][0]
        code = code_gen(rng, used); im = render(r, cand, code)
        if im is None: continue
        cells.append((code, im)); keys.append(dict(code=code, orig_code=k.code))
    pd.DataFrame(keys).to_csv(os.path.join(D16, 'cells_key_repeat.csv'), index=False)
    files = make_sheets(cells, 'rep'); log(f'repeat: {len(cells)} cells on {len(files)} sheets')


def cmd_sheets2():
    """round 2 (second image of trees labelled U in pass 1) mixed with a 10 % blind repeat of pass-1 cells"""
    R = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str}); R = R[R.used == 1].set_index(['city', 'idx'])
    K1 = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str}); L1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv'))
    M = K1.merge(L1, on='code'); used = set(K1.code); rng = np.random.default_rng(SEED + 2); jobs = []
    for _, k in M[M.label == 'U'].iterrows():
        cands = json.loads(R.loc[(k.city, k.idx)].cands)
        if len(cands) > 1: jobs.append(('r2', k, cands[1]))
    rep = K1.sample(frac=0.10, random_state=int(rng.integers(1 << 31)))
    for _, k in rep.iterrows():
        cand = [c for c in json.loads(R.loc[(k.city, k.idx)].cands) if c['image_id'] == str(k.image_id)][0]; jobs.append(('rep', k, cand))
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: fetch_image(j[2]['image_id']), jobs))
    cells, keys = [], []
    for i in rng.permutation(len(jobs)):
        kind, k, cand = jobs[i]; r = R.loc[(k.city, k.idx)].copy(); r['city'] = k.city; r['idx'] = k.idx
        code = code_gen(rng, used)
        try: im = render(r, cand, code)
        except Exception as e: log(f'render failed {k.city} {k.idx}: {e}'); im = None
        if im is None: continue
        cells.append((code, im)); keys.append(dict(code=code, kind=kind, orig_code=k.code, city=k.city, stratum=k.stratum, idx=k.idx, image_id=cand['image_id'],
                                                   captured=cand['captured'], dt_days=cand['dt_days'], dist=cand['dist'], camera_type=cand['camera_type']))
    pd.DataFrame(keys).to_csv(os.path.join(D16, 'cells_key_r2.csv'), index=False)
    files = make_sheets(cells, 'r2'); log(f'round 2 + repeat: {len(cells)} cells ({sum(k["kind"] == "rep" for k in keys)} repeats) on {len(files)} sheets')

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'sample': cmd_sample()
    elif cmd == 'sheets': cmd_sheets(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif cmd == 'relabel_sheets': cmd_relabel_sheets()
    elif cmd == 'sheets2': cmd_sheets2()


# ---------------------------------------------------------------- analysis (labels fixed before this step; see streetview16/PROTOCOL.md)
def wilson(k, n, z=1.96):
    if n == 0: return None, None, None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h

def two_rater():
    """Labels of the two raters and their consensus (stages 16b to 16f, see PROTOCOL.md).
    Returns (stats, F) with F one row per pass-1 cell: author_p1, claude_p1, consensus (pass-1 consensus), round-2 code and
    labels, consensus_r2 and final; (None, None) until the round-2 differences are settled (consensus/decisions_r2.csv)."""
    fdec = os.path.join(D16, 'consensus', 'decisions_r2.csv')
    if not os.path.exists(fdec): return None, None
    import verify_16b_author as AU
    MP = AU.MAP
    K1 = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str})
    AP1 = pd.read_csv(os.path.join(D16, 'author_tool', 'author_labels_Q_2026-11-04.csv'), dtype={'note': str})
    CP1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv'))
    CON = pd.read_csv(os.path.join(D16, 'consensus', 'labels_consensus_pass1.csv'))
    R2K = pd.read_csv(os.path.join(D16, 'round2c', 'round2_key.csv'), dtype={'idx': str})
    AR2 = pd.read_csv(os.path.join(D16, 'round2c', 'author_labels_r2_Q_2026-11-07.csv'), dtype={'note': str})
    CR2 = pd.read_csv(os.path.join(D16, 'round2c', 'labels_claude_r2.csv'))
    DR2 = pd.read_csv(os.path.join(D16, 'consensus', 'decisions_r2.csv'))
    SUMC = json.load(open(os.path.join(D16, 'consensus', 'consensus_summary.json')))
    # pass 1, both raters on the same 600 images (author order and seed as verify_16b_author)
    A1 = AP1.rename(columns={'order': 'i', 'first_label': 'first'}).sort_values('i').reset_index(drop=True); A1['ms'] = A1.seconds * 1000
    p1 = AU.analyse('author', A1[['code', 'label', 'first', 'i', 'ms', 'edits', 'note']])
    # round 2, both raters on the second images of the consensus-U trees (key order and seed as verify_16e_round2)
    MK = R2K.merge(AR2[['code', 'label']].rename(columns={'label': 'author'}), on='code', how='left'); assert MK.author.notna().all()
    MK['a'] = MK.author.map(MP); rng = np.random.default_rng(SEED + 19)
    T = MK[MK.kind == 'r2'].merge(CR2[['code', 'label']].rename(columns={'label': 'claude'}), on='code'); T['c'] = T.claude.map(MP)
    J = T[T.a.isin(['P', 'N']) & T.c.isin(['P', 'N'])]
    k3ci = AU.boot_kappa(T.a.values, T.c.values, ['P', 'N', 'U'], rng); kci = AU.boot_kappa(J.a.values, J.c.values, ['P', 'N'], rng)
    r2s = dict(n=int(len(T)), agree_3class=float((T.a == T.c).mean()), kappa_3class=AU.kappa(T.a, T.c, ['P', 'N', 'U']),
               kappa_3class_ci=dict(kappa=AU.kappa(T.a, T.c, ['P', 'N', 'U']), lo=k3ci[0], hi=k3ci[1]),
               n_both_judged=int(len(J)), agree_PN=float((J.a == J.c).mean()), kappa_PN=AU.kappa(J.a, J.c, ['P', 'N']),
               kappa_PN_ci=dict(kappa=AU.kappa(J.a, J.c, ['P', 'N']), lo=kci[0], hi=kci[1]),
               U_author=float((T.a == 'U').mean()), U_claude=float((T.c == 'U').mean()), to_settle=int((T.a != T.c).sum()))
    # the author's repeat of 60 pass-1 images, against the author's own pass-1 label
    Rp = MK[MK.kind == 'rep'].merge(AP1[['code', 'label']].rename(columns={'code': 'orig_code', 'label': 'p1'}), on='orig_code'); Rp['b'] = Rp.p1.map(MP)
    Bb = Rp[Rp.a.isin(['P', 'N']) & Rp.b.isin(['P', 'N'])]
    rep_a = dict(n=int(len(Rp)), agree_3class=float((Rp.a == Rp.b).mean()), n_both_judged=int(len(Bb)),
                 agree_PN=float((Bb.a == Bb.b).mean()), kappa_PN=AU.kappa(Bb.a, Bb.b, ['P', 'N']))
    # consensus labels
    dec = dict(zip(DR2.code, DR2.final.map(MP)))
    T['cons'] = np.where(T.a == T.c, T.a, T.code.map(dec)); assert T.cons.notna().all() and set(dec) == set(T[T.a != T.c].code)
    ds = T[T.a != T.c]
    F = K1.merge(CON[['code', 'consensus']], on='code').merge(AP1[['code', 'label']].rename(columns={'label': 'author_p1'}), on='code') \
          .merge(CP1.rename(columns={'label': 'claude_p1'}), on='code')
    F = F.merge(T[['orig_code', 'code', 'author', 'claude', 'cons']].rename(columns={'code': 'r2_code', 'orig_code': 'code', 'author': 'author_r2', 'claude': 'claude_r2',
                                                                            'cons': 'consensus_r2'}), on='code', how='left')
    F['final'] = np.where(F.consensus.isin(['P', 'N']), F.consensus, F.consensus_r2.fillna('U'))
    assert len(F) == 600 and set(F.final) <= {'P', 'N', 'U'}
    p1['kappa_PN_ci'] = dict(kappa=p1['kappa_PN'], lo=p1['kappa_PN_ci'][0], hi=p1['kappa_PN_ci'][1])
    p1['kappa_3class_ci'] = dict(kappa=p1['kappa_3class'], lo=p1['kappa_3class_ci'][0], hi=p1['kappa_3class_ci'][1])
    stats = dict(pass1=p1, round2=r2s, repeat_author=rep_a,
                 consensus_pass1={k: SUMC[k] for k in ('reviewed', 'disagreements', 'noted', 'resolved_as_author', 'resolved_as_claude', 'resolved_neither',
                                                       'noted_kept', 'noted_changed', 'consensus_counts', 'consensus_U', 'consensus_U_with_second_image')},
                 consensus_round2=dict(settled=int(len(ds)), as_author=int((ds.cons == ds.a).sum()), as_claude=int((ds.cons == ds.c).sum()),
                                       neither=int(((ds.cons != ds.a) & (ds.cons != ds.c)).sum()), counts={k: int(v) for k, v in T.cons.value_counts().items()}))
    return stats, F


def cmd_analyze():
    K1 = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str}); L1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv'))
    K2 = pd.read_csv(os.path.join(D16, 'cells_key_r2.csv'), dtype={'idx': str}); L2 = pd.read_csv(os.path.join(D16, 'labels_r2.csv'))
    M1 = K1.merge(L1, on='code'); M1['label'] = M1.label.replace({'A': 'N'})
    M2 = K2.merge(L2, on='code'); M2['label'] = M2.label.replace({'A': 'N'})
    assert len(M1) == len(K1) and len(M2) == len(K2)
    r2 = M2[M2.kind == 'r2'].set_index(['city', 'idx']).label
    M1['final'] = [l if l in ('P', 'N') else r2.get((c, i), 'U') for l, c, i in zip(M1.label, M1.city, M1.idx)]
    M1.to_csv(os.path.join(D16, 'labels_final.csv'), index=False)          # the assistant's labels alone (v15), kept for traceability
    TR, F = two_rater()
    if F is not None:                                                       # two raters with consensus (v16): the primary labels
        M1 = M1.rename(columns={'label': 'label_assistant', 'final': 'final_assistant'}).merge(
            F[['code', 'author_p1', 'consensus', 'r2_code', 'author_r2', 'claude_r2', 'consensus_r2', 'final']], on='code')
        M1['label'] = M1.consensus
        F.to_csv(os.path.join(D16, 'consensus', 'labels_final_consensus.csv'), index=False)
    rng = np.random.default_rng(SEED + 7); B = 4000
    S0 = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str})[['city', 'idx', 'lat', 'anchor']]
    M1 = M1.merge(S0, on=['city', 'idx'], how='left')
    am = pd.to_datetime(M1.anchor).dt.month
    M1['leafoff_anchor'] = np.where(M1.lat > 28, am.isin([11, 12, 1, 2, 3]), np.where(M1.lat < -28, am.isin([5, 6, 7, 8, 9]), False))
    strata = {}
    for (c, s), g in M1.groupby(['city', 'stratum']):
        P = int((g.final == 'P').sum()); N = int((g.final == 'N').sum()); U = int((g.final == 'U').sum())
        p, lo, hi = wilson(P, P + N)
        strata[f'{c}|{s}'] = dict(n=int(len(g)), judged=P + N, P=P, N=N, U=U, p=p, lo=lo, hi=hi,
                                  P_pass1=int((g.label == 'P').sum()), N_pass1=int((g.label == 'N').sum()), U_pass1=int((g.label == 'U').sum()),
                                  dt_days_median=float(g.dt_days.median()), dist_median=float(g.dist.median()),
                                  n_leafoff_anchor=int(g.leafoff_anchor.sum()))
    def boot_ratio(a, b):
        a = np.asarray(a); b = np.asarray(b); R = []
        for _ in range(B):
            ra = rng.choice(a, len(a)).mean(); rb = rng.choice(b, len(b)).mean()
            if rb > 0: R.append(ra / rb)
        return float(a.mean() / b.mean()), float(np.percentile(R, 2.5)), float(np.percentile(R, 97.5))
    J = M1[M1.final.isin(['P', 'N'])].copy(); J['y'] = (J.final == 'P').astype(int)
    ratios = {}
    for c, num, den in (('taipei', 'omitted', 'detected'), ('taipei', 'omitted_sunward', 'detected'), ('dublin', 'omitted', 'detected'),
                        ('tokyo', 'omitted', 'detected'), ('lacounty', 'lidar_unconfirmed', 'lidar_present')):
        a = J[(J.city == c) & (J.stratum == num)].y.values; b = J[(J.city == c) & (J.stratum == den)].y.values
        r, lo, hi = boot_ratio(a, b); ratios[f'{c}|{num}/{den}'] = dict(ratio=r, lo=lo, hi=hi, n_num=int(len(a)), n_den=int(len(b)))
    # omitted strata relative to the LiDAR-confirmed trees of Los Angeles County (an external reference of known presence)
    ref = J[(J.city == 'lacounty') & (J.stratum == 'lidar_present')].y.values
    rel_lidar = {}
    for k in ('taipei|omitted', 'taipei|omitted_sunward', 'dublin|omitted', 'tokyo|omitted'):
        c, s = k.split('|'); a = J[(J.city == c) & (J.stratum == s)].y.values
        r, lo, hi = boot_ratio(a, ref); rel_lidar[k] = dict(ratio=r, lo=lo, hi=hi)
    # repeat agreement of the analysis assistant (its stage-16 repeat against its own pass-1 labels)
    lab_a = 'label_assistant' if F is not None else 'label'
    rep = M2[M2.kind == 'rep'][['orig_code', 'label']].rename(columns={'label': 'rep'}).merge(M1[['code', lab_a]].rename(columns={lab_a: 'label'}), left_on='orig_code', right_on='code')
    both = rep[rep.label.isin(['P', 'N']) & rep.rep.isin(['P', 'N'])]
    po = float((both.label == both.rep).mean()); p1 = (both.label == 'P').mean(); p2 = (both.rep == 'P').mean()
    pe = p1 * p2 + (1 - p1) * (1 - p2); kappa = float((po - pe) / (1 - pe))
    agree = dict(n=int(len(rep)), agree_3class=float((rep.label == rep.rep).mean()), n_both_judged=int(len(both)), agree_PN=po, kappa_PN=kappa)
    # second images
    if F is not None:
        sec = M1[M1.consensus_r2.notna()]; second = dict(n_second=int(len(sec)), judged=int(sec.consensus_r2.isin(['P', 'N']).sum()))
    else:
        sec = M2[M2.kind == 'r2']; second = dict(n_second=int(len(sec)), judged=int(sec.label.isin(['P', 'N']).sum()))
    # cross-check with the automated trunk evidence (Taipei, 2022+ panoramas) where available
    xchk = None
    f17 = os.path.join(DATA, 'streetview17', 'trees_trunks.csv')
    if os.path.exists(f17):
        T17 = pd.read_csv(f17, low_memory=False); T = load('taipei', keep_nontree=True)
        T17.index = T.index[:len(T17)] if len(T17) == len(T) else T17.index
        JT = J[J.city == 'taipei'].copy(); JT['ti'] = JT.idx.astype(int)
        JT = JT.merge(T17[['trunk_class']], left_on='ti', right_index=True, how='left'); JT = JT[JT.trunk_class.notna() & (JT.trunk_class != 'not_covered')]
        xchk = {cls: dict(n=int(len(g)), P_share=float(g.y.mean())) for cls, g in JT.groupby('trunk_class')}
    ct = M1.camera_type.value_counts().to_dict(); yr = pd.to_datetime(M1.captured).dt.year
    summ = dict(n_cells=int(len(M1)), n_cities=int(M1.city.nunique()), judged_share=float(M1.final.isin(['P', 'N']).mean()),
                U_share_pass1=float((M1.label == 'U').mean()), camera_types={k: int(v) for k, v in ct.items()},
                capture_year_min=int(yr.min()), capture_year_max=int(yr.max()),
                dt_days_median_by_city={c: float(g.dt_days.median()) for c, g in M1.groupby('city')},
                strata=strata, ratios=ratios, relative_to_lidar_confirmed=rel_lidar, repeat=agree, second_images=second, trunk_crosscheck=xchk)
    if F is not None:
        # robustness: the same ratios from each rater's pass-1 labels alone, from the cells both labelled alike, from the pass-1
        # consensus without round 2, and from the assistant's labels alone with its own round 2 (the v15 values)
        rng2 = np.random.default_rng(SEED + 18); sets = {}
        both = M1.author_p1.map({'P': 'P', 'Y': 'P', 'N': 'N', 'A': 'N', 'U': 'U'})
        cols = dict(author_pass1=both, assistant_pass1=M1.label_assistant,
                    agreed_pass1=pd.Series(np.where(both.isin(['P', 'N']) & (both == M1.label_assistant), both, 'U'), index=M1.index),
                    consensus_pass1=M1.consensus, assistant_final_v15=M1.final_assistant, final=M1.final)
        for nm_, lab in cols.items():
            JJ = M1.assign(y=(lab == 'P').astype(int))[lab.isin(['P', 'N'])]; out = {}
            for c, num, den in (('taipei', 'omitted', 'detected'), ('taipei', 'omitted_sunward', 'detected'), ('dublin', 'omitted', 'detected'),
                                ('tokyo', 'omitted', 'detected'), ('lacounty', 'lidar_unconfirmed', 'lidar_present')):
                a = JJ[(JJ.city == c) & (JJ.stratum == num)].y.values; b = JJ[(JJ.city == c) & (JJ.stratum == den)].y.values; R_ = []
                for _ in range(B):
                    ra = rng2.choice(a, len(a)).mean(); rb = rng2.choice(b, len(b)).mean()
                    if rb > 0: R_.append(ra / rb)
                out[f'{c}|{num}/{den}'] = dict(ratio=float(a.mean() / b.mean()), lo=float(np.percentile(R_, 2.5)), hi=float(np.percentile(R_, 97.5)),
                                               n_num=int(len(a)), n_den=int(len(b)))
            sets[nm_] = dict(judged=int(lab.isin(['P', 'N']).sum()), ratios=out)
        summ['raters'] = TR; summ['by_label_set'] = sets
        rater_note = ('two independent blind raters (the author, and the multimodal model Claude of Anthropic) on the same images; '
                      'consensus by the author under the written rules without city, stratum or CHM status; round 2 for consensus-U trees')
    else:
        rater_note = 'labels by one interpreter (AI vision model of the analysis assistant) without CHM status'
    fact('S16.presence', dict(summary=summ),
         'Blind visual check of tree presence at the recorded position in Mapillary images within 3 years of the CHM acquisition date '
         '(Los Angeles County: of the 2016 LiDAR), sampled inventory trees >= 8 m by city and stratum; share labelled present among judged '
         'images (Wilson 95% interval), within-city ratio of omitted to detected (bootstrap over trees), rater agreement (Cohen kappa) and repeats.',
         'streetview16/sample.csv, cells_key*.csv, labels_pass1.csv, labels_r2.csv, author_tool/, consensus/, round2c/ (Mapillary Graph API, cached); PROTOCOL.md', 'C',
         note=f'seed {SEED}; images 4-20 m, |capture - anchor| <= 3 years; window +-2 m across the line of sight, ground to 4 m; '
              f'{rater_note}; bootstrap 4000')
    save(); log(json.dumps(summ, indent=1, default=float)[:4000])

if __name__ == '__main__' and sys.argv[1] == 'analyze':
    cmd_analyze()


# ---------------------------------------------------------------- figure examples (selection rule fixed: per spec the pass-1 cell
# with the given label and the smallest |capture - anchor|, ties by distance); rendered without the random code
EXAMPLES = [('a', 'taipei', 'omitted_sunward', 'P'), ('b', 'tokyo', 'omitted', 'P'), ('c', 'lacounty', 'lidar_unconfirmed', 'P'), ('d', 'taipei', 'omitted', 'N')]
def cmd_examples():
    global FIGSTYLE; FIGSTYLE = True
    fc = os.path.join(D16, 'consensus', 'labels_final_consensus.csv')
    if os.path.exists(fc):                    # v16: the pass-1 consensus label of the two raters
        L = pd.read_csv(fc, dtype={'idx': str}).rename(columns={'consensus': 'label'})
    else:
        L = pd.read_csv(os.path.join(D16, 'labels_final.csv'), dtype={'idx': str})
    R = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str}).set_index(['city', 'idx'])
    out = os.path.join(ROOT_MS, 'figures', 'presence_examples'); os.makedirs(out, exist_ok=True); meta = {}
    for pid, c, s, lab in EXAMPLES:
        g = L[(L.city == c) & (L.stratum == s) & (L.label == lab)].sort_values(['dt_days', 'dist', 'code'])
        k = g.iloc[0]; r = R.loc[(c, k.idx)].copy(); r['city'] = c; r['idx'] = k.idx
        cand = [x for x in json.loads(r.cands) if x['image_id'] == str(k.image_id)][0]
        im = render(r, cand, '', cell_w=900)
        im.save(os.path.join(out, f'{pid}.png'))
        cr = api(f'https://graph.mapillary.com/{k.image_id}?fields=creator', 'cr16_' + str(k.image_id)).get('creator') or {}
        meta[pid] = dict(city=c, stratum=s, label=lab, image_id=str(k.image_id), captured=cand['captured'], dist=cand['dist'], camera_type=cand['camera_type'],
                         height_m=float(r.height_m), anchor=r.anchor, dt_days=int(cand['dt_days']), creator=cr.get('username'))
    json.dump(meta, open(os.path.join(out, 'examples.json'), 'w'), ensure_ascii=False, indent=1); log(json.dumps(meta, ensure_ascii=False))

ROOT_MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__ == '__main__' and sys.argv[1] == 'examples':
    cmd_examples()
