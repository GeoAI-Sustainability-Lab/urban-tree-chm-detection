# -*- coding: utf-8 -*-
"""Stage 16c  Consensus review of the pass-1 labels of two raters (the author and the analysis assistant).

Cells reviewed: every cell on which the two pass-1 labels differ (Y counted as P, A as N), plus every cell on which they
agree as P but the author left a note (the notes name the situations covered by the three rules agreed on 2026-11-04).
Agreed U cells with a note are not reviewed, because no rule can change a U.
Rules agreed on 2026-11-04 before the review, added to PROTOCOL.md:
  A  the circle or the window is drawn clearly above the ground (in the sky, on an upper floor, in mid-air): U;
  B  a trunk whose base stands within about 5 m behind the circle counts as inside the window; farther behind does not count;
  C  a trunk on a dashed line counts as inside the window.
The review page shows the cell, both labels and the author's note, never city, stratum or CHM status.
Outputs in streetview16/consensus/: s/cNN.jpg strips (same rendering as the labelling page), consensus.json, review_set.csv.
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_16_presence as V
import build_16b_labeltool as B
from PIL import Image

OUT = os.path.join(V.D16, 'consensus'); SDIR = os.path.join(OUT, 's'); os.makedirs(SDIR, exist_ok=True)
MAP = {'P': 'P', 'Y': 'P', 'N': 'N', 'A': 'N', 'U': 'U'}


def main():
    T = os.path.join(V.D16, 'author_tool')
    A = pd.read_csv(os.path.join(T, 'author_labels_Q_2026-11-04.csv'), dtype={'note': str})
    L1 = pd.read_csv(os.path.join(V.D16, 'labels_pass1.csv')).rename(columns={'label': 'claude'})
    K = pd.read_csv(os.path.join(V.D16, 'cells_key.csv'), dtype={'idx': str})
    M = K.merge(A.rename(columns={'label': 'author'}), on='code').merge(L1, on='code')
    assert len(M) == 600
    M['a'] = M.author.map(MAP); M['c'] = M.claude.map(MAP); M['note'] = M.note.fillna('')
    dis = M.a != M.c; noted = (M.a == M.c) & (M.a == 'P') & (M.note.str.len() > 0)
    R = M[dis | noted].copy(); R['kind'] = np.where(dis[dis | noted], 'disagree', 'noted')
    R = R.sort_values('order').reset_index(drop=True)
    S = pd.read_csv(os.path.join(V.D16, 'sample.csv'), dtype={'idx': str}); S = S[S.used == 1].set_index(['city', 'idx'])
    cells, pts = [], []
    for _, k in R.iterrows():
        r = S.loc[(k.city, k.idx)].copy(); r['city'] = k.city; r['idx'] = k.idx
        cand = [c for c in json.loads(r.cands) if c['image_id'] == str(k.image_id)][0]
        im = V.render(r, cand, k.code); assert im is not None
        cells.append(im); pts.append(B.record_point(r, cand))
    man, strips = [], []
    for s0 in range(0, len(R), B.PER):
        idx = list(range(s0, min(s0 + B.PER, len(R)))); hs = [cells[j].size[1] for j in idx]
        ph = [int(math.ceil(h / B.ALIGN) * B.ALIGN) for h in hs]
        strip = Image.new('RGB', (B.CELL_W, sum(ph)), (128, 128, 128)); y = 0
        for j, h, p in zip(idx, hs, ph):
            strip.paste(cells[j], (0, y)); k = R.iloc[j]; u, v = pts[j]
            man.append(dict(c=k.code, i=int(k.order), s=s0 // B.PER, y=y, h=h, bx=round(float(u), 1), by=round(float(v), 1),
                            ym=str(k.captured)[:7], d=int(round(float(k.dist))), cam=str(k.camera_type)[:4],
                            a=str(k.author), an=str(k.note), cl=MAP[str(k.claude)], kind=str(k.kind)))
            y += p
        fn = f'c{s0 // B.PER:02d}.jpg'; strip.save(os.path.join(SDIR, fn), quality=88); strips.append(dict(f='s/' + fn, h=int(sum(ph))))
    json.dump(dict(version='16c-1', created='2026-11-04', n=len(man), n_disagree=int((R.kind == 'disagree').sum()),
                   n_noted=int((R.kind == 'noted').sum()), width=B.CELL_W, per=B.PER, strips=strips, cells=man),
              open(os.path.join(OUT, 'consensus.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
    R[['order', 'code', 'kind', 'author', 'claude', 'note']].to_csv(os.path.join(OUT, 'review_set.csv'), index=False)
    tot = sum(os.path.getsize(os.path.join(SDIR, s['f'][2:])) for s in strips)
    V.log(f'consensus review: {len(man)} cells ({(R.kind == "disagree").sum()} disagreements, {(R.kind == "noted").sum()} noted agreements) '
          f'on {len(strips)} strips, {tot / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
