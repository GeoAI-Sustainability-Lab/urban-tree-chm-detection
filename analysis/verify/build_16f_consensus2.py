# -*- coding: utf-8 -*-
"""Stage 16f  Round-2 cells to settle, added to the consensus review page as a second batch.

Cells: the round-2 second images on which the two raters' labels differ (streetview16/round2c/round2_to_settle.csv, Y counted
as P). They are rendered with the codes both raters saw, appended to streetview16/consensus/consensus.json as strips
s/dNN.jpg with kind 'r2' and round 2, and settled on the same page under the same rules.
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_16_presence as V
import build_16b_labeltool as B
import verify_16b_author as A
from PIL import Image

CON = os.path.join(V.D16, 'consensus'); R2 = os.path.join(V.D16, 'round2c'); SDIR = os.path.join(CON, 's')


def main(author_src):
    T = pd.read_csv(os.path.join(R2, 'round2_to_settle.csv'), dtype={'note': str})
    K = pd.read_csv(os.path.join(R2, 'round2_key.csv'), dtype={'idx': str})
    _, L = next(iter(A.read_source(author_src).items()))
    order = dict(zip(L.code, L.i))
    T = T.merge(K[['code', 'city', 'idx', 'image_id']], on='code')
    T['i'] = T.code.map(order).astype(int); T = T.sort_values('i').reset_index(drop=True)
    S = pd.read_csv(os.path.join(V.D16, 'sample.csv'), dtype={'idx': str}); S = S[S.used == 1].set_index(['city', 'idx'])
    man = json.load(open(os.path.join(CON, 'consensus.json')))
    assert man['version'] == '16c-1' and len(man['strips']) == 22, 'consensus.json already extended'
    cells, pts = [], []
    for _, k in T.iterrows():
        r = S.loc[(k.city, k.idx)].copy(); r['city'] = k.city; r['idx'] = k.idx
        cand = [c for c in json.loads(r.cands) if c['image_id'] == str(k.image_id)][0]
        im = V.render(r, cand, k.code); assert im is not None
        cells.append((im, cand)); pts.append(B.record_point(r, cand))
    s_base = len(man['strips'])
    for s0 in range(0, len(T), B.PER):
        idx = list(range(s0, min(s0 + B.PER, len(T)))); hs = [cells[j][0].size[1] for j in idx]
        ph = [int(math.ceil(h / B.ALIGN) * B.ALIGN) for h in hs]
        strip = Image.new('RGB', (B.CELL_W, sum(ph)), (128, 128, 128)); y = 0
        for j, h, p in zip(idx, hs, ph):
            im, cand = cells[j]; strip.paste(im, (0, y)); k = T.iloc[j]; u, v = pts[j]
            man['cells'].append(dict(c=k.code, i=int(k.i), s=s_base + s0 // B.PER, y=y, h=h, bx=round(float(u), 1), by=round(float(v), 1),
                                     ym=str(cand['captured'])[:7], d=int(round(float(cand['dist']))), cam=str(cand['camera_type'])[:4],
                                     a=str(k.author), an='' if pd.isna(k.note) else str(k.note), cl=A.MAP[str(k.claude)], kind='r2', r=2))
            y += p
        fn = f'd{s0 // B.PER:02d}.jpg'; strip.save(os.path.join(SDIR, fn), quality=88); man['strips'].append(dict(f='s/' + fn, h=int(sum(ph))))
    man['version'] = '16c-2'; man['n'] = len(man['cells']); man['n_round2'] = int(len(T)); man['updated'] = '2026-11-07'
    json.dump(man, open(os.path.join(CON, 'consensus.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
    V.log(f'consensus page: {len(T)} round-2 cells added on {math.ceil(len(T) / B.PER)} strips; {man["n"]} cells in all')


if __name__ == '__main__':
    main(sys.argv[1])
