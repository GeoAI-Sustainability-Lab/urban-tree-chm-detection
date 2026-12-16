# -*- coding: utf-8 -*-
"""Stage 16d  Round 2 after the consensus of pass 1.

Trees whose consensus pass-1 label is U get the second image of the stage-16 candidate list (another sequence, next in
the month-level time rank, then distance), when one exists. Both raters label these images independently and blind under
the full rules (PROTOCOL.md including rules A to C); differences are then settled as in stage 16c.
The author's round-2 page also carries the 60 pass-1 cells that the analysis assistant re-labelled in stage 16
(cells_key_r2.csv, kind rep), re-rendered with new codes, so both raters have a repeat on the same cells.
All cells get new random codes (numpy default_rng(SEED + 1600)) and one random order.
Outputs in streetview16/round2c/: s/tNN.jpg strips and cells.json for the page, round2_key.csv (codes to trees, private),
sheets/m_NN.jpg (round-2 images only, for the analysis assistant) with my_order.csv.
"""
import os, sys, json, math
import numpy as np, pandas as pd, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_16_presence as V
import build_16b_labeltool as B
from PIL import Image

OUT = os.path.join(V.D16, 'round2c'); SDIR = os.path.join(OUT, 's'); SHD = os.path.join(OUT, 'sheets')
for p in (OUT, SDIR, SHD): os.makedirs(p, exist_ok=True)
SEED2 = V.SEED + 1600


def main():
    C = pd.read_csv(os.path.join(V.D16, 'consensus', 'labels_consensus_pass1.csv'))
    K1 = pd.read_csv(os.path.join(V.D16, 'cells_key.csv'), dtype={'idx': str})
    K2 = pd.read_csv(os.path.join(V.D16, 'cells_key_r2.csv'), dtype={'idx': str})
    S = pd.read_csv(os.path.join(V.D16, 'sample.csv'), dtype={'idx': str}); S = S[S.used == 1].set_index(['city', 'idx'])
    M = C.merge(K1, on='code')
    jobs = []
    for _, k in M[M.consensus == 'U'].sort_values('order').iterrows():
        cands = json.loads(S.loc[(k.city, k.idx)].cands)
        if len(cands) > 1: jobs.append(('r2', k, cands[1]))
    n_r2 = len(jobs)
    for _, k in K2[K2.kind == 'rep'].iterrows():
        k1 = K1[K1.code == k.orig_code].iloc[0]
        cand = [c for c in json.loads(S.loc[(k1.city, k1.idx)].cands) if c['image_id'] == str(k1.image_id)][0]
        jobs.append(('rep', k1, cand))
    with cf.ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda j: V.fetch_image(j[2]['image_id']), jobs))
    assert all(got), [j[2]['image_id'] for j, g in zip(jobs, got) if not g]
    rng = np.random.default_rng(SEED2); used = set(K1.code) | set(K2.code)
    codes = [V.code_gen(rng, used) for _ in jobs]
    order = rng.permutation(len(jobs))
    cells, pts, keys = [], [], []
    for j in order:
        kind, k, cand = jobs[j]; r = S.loc[(k.city, k.idx)].copy(); r['city'] = k.city; r['idx'] = k.idx
        im = V.render(r, cand, codes[j]); assert im is not None, (k.code, cand['image_id'])
        cells.append(im); pts.append(B.record_point(r, cand))
        keys.append(dict(code=codes[j], kind=kind, orig_code=k.code, city=k.city, stratum=k.stratum, idx=k.idx, image_id=cand['image_id'],
                         captured=cand['captured'], dt_days=cand['dt_days'], dist=cand['dist'], camera_type=cand['camera_type']))
    KK = pd.DataFrame(keys); KK.to_csv(os.path.join(OUT, 'round2_key.csv'), index=False)
    man, strips = [], []
    for s0 in range(0, len(cells), B.PER):
        idx = list(range(s0, min(s0 + B.PER, len(cells)))); hs = [cells[j].size[1] for j in idx]
        ph = [int(math.ceil(h / B.ALIGN) * B.ALIGN) for h in hs]
        strip = Image.new('RGB', (B.CELL_W, sum(ph)), (128, 128, 128)); y = 0
        for j, h, p in zip(idx, hs, ph):
            strip.paste(cells[j], (0, y)); k = keys[j]; u, v = pts[j]
            man.append(dict(c=k['code'], s=s0 // B.PER, y=y, h=h, bx=round(float(u), 1), by=round(float(v), 1), ym=str(k['captured'])[:7],
                            d=int(round(float(k['dist']))), cam=str(k['camera_type'])[:4]))
            y += p
        fn = f't{s0 // B.PER:02d}.jpg'; strip.save(os.path.join(SDIR, fn), quality=88); strips.append(dict(f='s/' + fn, h=int(sum(ph))))
    json.dump(dict(version='16d-1', created='2026-11-05', n=len(man), goal=len(man), width=B.CELL_W, per=B.PER, order_seed=int(SEED2),
                   strips=strips, cells=man), open(os.path.join(OUT, 'cells.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
    # sheets for the analysis assistant: round-2 images only, own random order, 6 per sheet
    mine = [i for i, k in enumerate(keys) if k['kind'] == 'r2']
    mine = [mine[i] for i in np.random.default_rng(SEED2 + 1).permutation(len(mine))]
    pd.DataFrame(dict(sheet_pos=np.arange(1, len(mine) + 1), code=[keys[i]['code'] for i in mine])).to_csv(os.path.join(OUT, 'my_order.csv'), index=False)
    for s0 in range(0, len(mine), 6):
        ims = [cells[i] for i in mine[s0:s0 + 6]]
        rh = [max(im.size[1] for im in ims[k:k + 2]) for k in range(0, len(ims), 2)]
        sheet = Image.new('RGB', (2 * 700 + 30, sum(rh) + (len(rh) + 1) * 10), (255, 255, 255)); y = 10
        for r_, k in enumerate(range(0, len(ims), 2)):
            x = 10
            for im in ims[k:k + 2]: sheet.paste(im, (x, y)); x += 710
            y += rh[r_] + 10
        sheet.save(os.path.join(SHD, f'm_{s0 // 6 + 1:02d}.jpg'), quality=88)
    tot = sum(os.path.getsize(os.path.join(SDIR, s['f'][2:])) for s in strips)
    V.log(f'round 2c: {n_r2} second images + {len(jobs) - n_r2} repeats = {len(man)} cells on {len(strips)} strips ({tot / 1e6:.1f} MB); '
          f'{math.ceil(len(mine) / 6)} sheets for the assistant')


if __name__ == '__main__':
    main()
