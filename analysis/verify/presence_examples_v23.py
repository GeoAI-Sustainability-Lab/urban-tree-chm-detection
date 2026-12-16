# -*- coding: utf-8 -*-
"""v23: unannotated versions of the four street-level examples of Fig. 5 (a-d).

The v16 examples (verify_16_presence.py, cmd_examples) drew the record line, the +-2 m window and neighbouring records on the
photographs. Here the photographs are kept as served by Mapillary (CC BY-SA 4.0), with the same crop and scaling as v16, and the
image positions of the record (ground and 4 m) and of the window edges at ground level are written to a JSON file so that the
figure can mark them outside the photograph frame. Inputs: the raw images of sv16_images.tar, the cached Graph API entities
(mapillary_api_cache_stage16.tar.gz) and the sample rows (sample.csv) of stage 16, copied to manuscript/v23_work/sv_examples.
"""
import os, sys, json, math
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

SRC = sys.argv[1] if len(sys.argv) > 1 else 'project/manuscript/v23_work/sv_examples'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures', 'presence_examples_v23'); os.makedirs(OUT, exist_ok=True)


def enu(lon0, lat0, lon, lat):
    return (lon - lon0) * 111320 * math.cos(math.radians(lat0)), (lat - lat0) * 110540


def orientation(m):
    if (m.get('camera_type') or '') in ('spherical', 'equirectangular'): return 'upright'
    up = Rot.from_rotvec(m['computed_rotation']).as_matrix() @ np.array([0.0, 0.0, 1.0])
    if abs(up[0]) > abs(up[1]): return 'rolled90'
    return 'flip180' if up[1] > 0 else 'upright'


def project(m, Wt, Ht, de, dn, dz):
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


def render_plain(m, img_path, lon, lat, cell_w=900):
    """same crop, wrap-around and scaling as verify_16_presence.render, without drawing; returns the image and marker positions"""
    im = Image.open(img_path).convert('RGB'); Wt, Ht = im.size
    g = (m.get('computed_geometry') or m.get('geometry'))['coordinates']
    ct = m.get('camera_type') or 'perspective'; spher = ct in ('spherical', 'equirectangular')
    de, dn = enu(g[0], g[1], lon, lat)
    base = project(m, Wt, Ht, de, dn, -1.6); top = project(m, Wt, Ht, de, dn, 2.4)
    if spher:
        cx = base[0]; half = Wt * 50 / 360
        box = (cx - half, Ht * (0.5 - 55 / 180), cx + half, Ht * (0.5 + 35 / 180))
    else:
        box = (0, 0, Wt, Ht)
    if spher and (box[0] < 0 or box[2] > Wt):
        sh = int(Wt / 2 - cx); im = Image.fromarray(np.roll(np.asarray(im), sh, axis=1)); dxs = sh
        box = (box[0] + sh, box[1], box[2] + sh, box[3])
    else:
        dxs = 0
    crop = im.crop(tuple(int(round(v)) for v in box)); sc = cell_w / crop.size[0]; crop = crop.resize((cell_w, int(crop.size[1] * sc)), Image.LANCZOS)

    def tr(uv):
        u = uv[0] + dxs
        if spher: u = u % Wt
        return ((u - box[0]) * sc, (uv[1] - box[1]) * sc)
    dd = math.hypot(de, dn); px_, py_ = -dn / dd, de / dd
    win = []
    for sgn in (-1, 1):
        b2 = project(m, Wt, Ht, de + sgn * 2.0 * px_, dn + sgn * 2.0 * py_, -1.6)
        win.append(tr(b2) if b2 is not None else None)
    return crop, dict(base=tr(base), top=tr(top), window_base=win, size=list(crop.size), dist=dd)


def main():
    EX = json.load(open(os.path.join(SRC, 'examples_v16.json'), encoding='utf-8'))
    rows = {r['cand']['image_id']: r for r in json.load(open(os.path.join(SRC, 'sample_rows.json'), encoding='utf-8'))}
    meta = {}
    for pid in 'abcd':
        e = EX[pid]; iid = e['image_id']; r = rows[iid]
        m = json.load(open(os.path.join(SRC, f'e16_{iid}.json'), encoding='utf-8'))
        im, pos = render_plain(m, os.path.join(SRC, f'{iid}.jpg'), float(r['lon']), float(r['lat']))
        im.save(os.path.join(OUT, f'{pid}.png'))
        meta[pid] = dict(e, positions=pos, record_lon=float(r['lon']), record_lat=float(r['lat']), city_idx=r['idx'],
                         licence='CC BY-SA 4.0', source=f'https://www.mapillary.com/app/?pKey={iid}')
        print(pid, iid, e['creator'], im.size, {k: (np.round(v, 1).tolist() if v is not None and not isinstance(v, (list, float)) else v) for k, v in pos.items() if k != 'window_base'},
              [None if w is None else tuple(round(x, 1) for x in w) for w in pos['window_base']])
    json.dump(meta, open(os.path.join(OUT, 'examples.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
