# -*- coding: utf-8 -*-
"""Stage 16b  Author re-labelling tool for the stage-16 street-level presence check.

All 600 pass-1 cells are re-rendered with the stage-16 render() (the same function, cached API responses and images that
made the label sheets) and checked pixel by pixel against the sheets. The cells are then put in one seeded random order
(numpy default_rng(SEED + 1000)); raters label them in that order without skipping, so the first n cells labelled by any
rater form a simple random sample of the 600 pass-1 cells.

Outputs in streetview16/author_tool/
  s/sNN.jpg     10 cells per image strip in presentation order, 700 px wide, each cell padded to a multiple of 16 px
                (JPEG quality 88 as the label sheets; padding keeps 16 x 16 JPEG blocks inside one cell)
  cells.json    presentation order with code, strip, offset, height, record point and the fields printed on the cell
                (capture month, distance, camera type); no city, stratum, image id or label
  order_key.csv order and code (joins to cells_key.csv)
  check.csv     identity check of every re-rendered cell against its place on the label sheets
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_16_presence as V
from PIL import Image, ImageFilter

OUT = os.path.join(V.D16, 'author_tool'); SDIR = os.path.join(OUT, 's')
os.makedirs(SDIR, exist_ok=True)
ORDER_SEED = V.SEED + 1000; PER = 10; ALIGN = 16; CELL_W = 700


def record_point(row, cand, cell_w=CELL_W):
    """pixel position of the record base (ground below the record) in the rendered cell; mirrors the geometry of V.render"""
    m = V.entity(cand['image_id']); p = V.fetch_image(cand['image_id'])
    Wt, Ht = Image.open(p).size
    g = (m.get('computed_geometry') or m.get('geometry'))['coordinates']
    ct = m.get('camera_type') or 'perspective'; spher = ct in ('spherical', 'equirectangular')
    de, dn = V.enu(g[0], g[1], row['lon'], row['lat'])
    base = V.project(m, Wt, Ht, de, dn, -1.6)
    if spher:
        cx = base[0]; half = Wt * 50 / 360
        box = (cx - half, Ht * (0.5 - 55 / 180), cx + half, Ht * (0.5 + 35 / 180))
    else:
        box = (0, 0, Wt, Ht)
    if spher and (box[0] < 0 or box[2] > Wt):
        sh = int(Wt / 2 - cx); dxs = sh; box = (box[0] + sh, box[1], box[2] + sh, box[3])
    else:
        dxs = 0
    bi = tuple(int(round(v)) for v in box); sc = cell_w / (bi[2] - bi[0])
    u = base[0] + dxs
    if spher: u = u % Wt
    return (u - box[0]) * sc, (base[1] - box[1]) * sc


def main():
    K = pd.read_csv(os.path.join(V.D16, 'cells_key.csv'), dtype={'idx': str})
    R = pd.read_csv(os.path.join(V.D16, 'sample.csv'), dtype={'idx': str}); R = R[R.used == 1].set_index(['city', 'idx'])
    assert len(K) == 600 and K.code.is_unique
    cells, pts, checks = [], [], []
    sheet_cache = {}
    for i, k in K.iterrows():
        r = R.loc[(k.city, k.idx)].copy(); r['city'] = k.city; r['idx'] = k.idx
        cand = [c for c in json.loads(r.cands) if c['image_id'] == str(k.image_id)][0]
        im = V.render(r, cand, k.code)
        assert im is not None, k.code
        cells.append(im); pts.append(record_point(r, cand))
        if i % 50 == 0: V.log(f'rendered {i + 1}/600')
    # identity check against the label sheets (6 cells per sheet, 2 columns, rows as tall as their taller cell)
    for i, im in enumerate(cells):
        s, pos = divmod(i, 6); row, col = divmod(pos, 2)
        hs = [c.size[1] for c in cells[s * 6:s * 6 + 6]]
        rh = [max(hs[j:j + 2]) for j in range(0, len(hs), 2)]
        y = 10 + sum(rh[:row]) + 10 * row; x = 10 + col * (CELL_W + 10)
        if s not in sheet_cache:
            sheet_cache.clear(); sheet_cache[s] = np.asarray(Image.open(os.path.join(V.SH, f'r1_{s + 1:03d}.jpg')).convert('RGB'), dtype=np.int16)
        sh = sheet_cache[s][y:y + im.size[1], x:x + CELL_W]
        a = np.asarray(im, dtype=np.int16)
        d = np.abs(sh - a)
        # JPEG noise of the sheet (quality 88) is removed by a 2 px Gaussian blur of both images; a shifted or different image is not
        sb = np.asarray(Image.fromarray(sh.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), dtype=np.int16)
        ab = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), dtype=np.int16)
        # the same comparison with the cell shifted by 3 px shows how large a misplaced image would be
        sb3 = np.asarray(Image.fromarray(sheet_cache[s][y:y + im.size[1], x + 3:x + 3 + CELL_W].astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), dtype=np.int16)
        checks.append(dict(code=K.code[i], sheet=s + 1, pos=pos, mad=float(d.mean()), p99=float(np.percentile(d, 99)),
                           mad_blur=float(np.abs(sb - ab).mean()), mad_blur_shift3=float(np.abs(sb3[:, :CELL_W - 3] - ab[:, :CELL_W - 3]).mean()), h=im.size[1]))
    C = pd.DataFrame(checks); C.to_csv(os.path.join(OUT, 'check.csv'), index=False)
    V.log(f'identity check: raw mean abs diff median {C.mad.median():.2f} (max {C.mad.max():.2f}); after 2 px blur median {C.mad_blur.median():.2f} '
          f'(max {C.mad_blur.max():.2f}); same cell shifted by 3 px median {C.mad_blur_shift3.median():.2f} (min {C.mad_blur_shift3.min():.2f})')
    assert C.mad_blur.max() < 1.5 and C.mad_blur.max() < C.mad_blur_shift3.min(), C.sort_values('mad_blur').tail()
    # record point sanity: the record circle (radius 10 px, magenta) surrounds the point
    bad = []
    for i, (im, (u, v)) in enumerate(zip(cells, pts)):
        a = np.asarray(im, dtype=np.int16); hit = 0
        for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            x = int(round(u + 10 * np.cos(ang))); y = int(round(v + 10 * np.sin(ang)))
            if 0 <= x < a.shape[1] and 0 <= y < a.shape[0]:
                px = a[y, x]
                if px[0] > 180 and px[1] < 90 and px[2] > 120: hit += 1
        if hit < 6: bad.append((K.code[i], hit))
    V.log(f'record point check: {600 - len(bad)} of 600 cells have the magenta circle at the computed point; misses {bad[:10]}')
    # presentation order and strips
    order = np.random.default_rng(ORDER_SEED).permutation(len(K))
    man, strips = [], []
    for sidx in range(0, len(order), PER):
        chunk = order[sidx:sidx + PER]; hs = [cells[j].size[1] for j in chunk]
        ph = [int(math.ceil(h / ALIGN) * ALIGN) for h in hs]
        strip = Image.new('RGB', (CELL_W, sum(ph)), (128, 128, 128)); y = 0
        for j, h, p in zip(chunk, hs, ph):
            strip.paste(cells[j], (0, y))
            k = K.iloc[j]; u, v = pts[j]
            ct = str(k.camera_type)
            man.append(dict(c=k.code, s=sidx // PER, y=y, h=h, bx=round(float(u), 1), by=round(float(v), 1),
                            ym=str(k.captured)[:7], d=int(round(float(k.dist))), cam=ct[:4]))
            y += p
        fn = f's{sidx // PER:02d}.jpg'; strip.save(os.path.join(SDIR, fn), quality=88)
        strips.append(dict(f='s/' + fn, h=int(sum(ph))))
    out = dict(version='16b-1', created='2026-11-04', n=len(man), width=CELL_W, per=PER, order_seed=int(ORDER_SEED),
               strips=strips, cells=man)
    json.dump(out, open(os.path.join(OUT, 'cells.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
    pd.DataFrame(dict(order=np.arange(1, len(man) + 1), code=[m['c'] for m in man])).to_csv(os.path.join(OUT, 'order_key.csv'), index=False)
    tot = sum(os.path.getsize(os.path.join(SDIR, s['f'][2:])) for s in strips)
    V.log(f'author tool: {len(man)} cells on {len(strips)} strips, {tot / 1e6:.1f} MB; order seed {ORDER_SEED}')


if __name__ == '__main__':
    main()
