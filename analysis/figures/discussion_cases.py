# -*- coding: utf-8 -*-
"""Select the windows of the Discussion image cases (Fig. 9) by explicit rules.

Each case compares two or three groups of inventoried trees inside one window of 120 m x 84 m (ground metres). A window is centred on
an inventoried tree and qualifies when every group has at least `need` trees; the qualifying windows are ranked by how close the
CHM v2 detection rates of their groups are to the rates of the same groups in the whole city (mean absolute difference), so the window
shows the city's typical contrast rather than an extreme one. Windows with more than 45 inventoried trees are left out so that the
markers stay legible. Ties go to the window with more trees, then to the lower row number.

  a  crown size (Lyon, general conditions): trees with recorded crown < 4 m, 4-8 m and >= 8 m; no tree in the window is a leaf-off
     deciduous tree or carries the sun-side building flag
  b  narrow crowns (Los Angeles County): palms and other trees, both >= 12 m, not leaf-off deciduous, no sun-side flag
  c  leaf-off acquisition (Tokyo, image of February 2020): deciduous and evergreen trees >= 8 m in the same image, no palms, no sun-side
     flag
  d  building shadow (Taipei): trees >= 8 m with and without the sun-side building flag

usage: python3 code/run_stage.py code/discussion_cases.py      writes outputs/discussion_cases.json (top 5 windows per case)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verify'))
import f6base
import taxa

HALF_W, HALF_H = 60.0, 42.0
MAXN = 45
V = f6base.vlib()
A = pd.read_parquet(os.path.join(f6base.DATA_ROOT, 'species_trees.parquet'))
A['palm'] = A.genus.isin(taxa.PALM_GENERA)


def city(c):
    T = V.load(c)[['row', 'blk', 'miss1', 'miss2', 'shaded']]
    D = A[A.city == c].merge(T, on='row', how='left')
    assert (D.det == 1 - D.miss2).all() and (D.sun == D.shaded).all()
    lat0 = float(D.lat.median())
    D['gx'] = (D.lon - D.lon.median()) * 111320.0 * np.cos(np.radians(lat0))
    D['gy'] = (D.lat - D.lat.median()) * 110540.0
    return D.reset_index(drop=True)


def select(D, grp, need, exclude=None, top=5):
    """grp: Series of group labels (NaN = not counted); exclude: boolean Series of trees that must not be in the window."""
    ref = D[grp.notna()].groupby(grp[grp.notna()]).det.mean().to_dict()
    tree = cKDTree(D[['gx', 'gy']].values)
    cand = np.where(grp.notna().values)[0]
    G, DET = grp.values, D.det.values
    EX = exclude.values if exclude is not None else np.zeros(len(D), bool)
    rad = float(np.hypot(HALF_W, HALF_H))
    out = []
    for i, nb in zip(cand, tree.query_ball_point(D[['gx', 'gy']].values[cand], rad)):
        nb = np.asarray(nb)
        dx, dy = D.gx.values[nb] - D.gx.values[i], D.gy.values[nb] - D.gy.values[i]
        nb = nb[(np.abs(dx) <= HALF_W) & (np.abs(dy) <= HALF_H)]
        if EX[nb].any() or len(nb) > MAXN:
            continue
        cnt, dt = {}, {}
        for g in need:
            m = nb[G[nb] == g]
            cnt[g], dt[g] = len(m), int(DET[m].sum())
        if any(cnt[g] < need[g] for g in need):
            continue
        score = float(np.mean([abs(dt[g] / cnt[g] - ref[g]) for g in need]))
        out.append((score, -sum(cnt.values()), int(D.row.values[i]), i, cnt, dt))
    out.sort(key=lambda t: t[:3])
    res, used = [], []
    for score, negn, row, i, cnt, dt in out:                 # distinct windows (centres at least one window width apart)
        if any(np.hypot(D.gx.values[i] - D.gx.values[j], D.gy.values[i] - D.gy.values[j]) < 2 * HALF_W for j in used):
            continue
        used.append(i)
        res.append(dict(score=round(score, 4), centre_row=row, lon=float(D.lon.values[i]), lat=float(D.lat.values[i]),
                        n={str(k): v for k, v in cnt.items()}, det={str(k): v for k, v in dt.items()}))
        if len(res) >= top:
            break
    return dict(n_candidates=len(out), ref={str(k): round(float(v), 4) for k, v in ref.items()}, need={str(k): v for k, v in need.items()}, top=res)


R = {}
# a: crown size, Lyon
D = city('lyon')
gen = (D.lodec == 0) & (D.sun == 0)
cg = pd.cut(D.crown_m, [0, 4, 8, 100], right=False, labels=['crown<4', 'crown4-8', 'crown>=8']).astype(object)
grp = cg.where(gen & D.crown_m.notna())
R['a'] = dict(city='lyon', **select(D, grp, {'crown<4': 6, 'crown4-8': 6, 'crown>=8': 6}, exclude=~gen))
# b: narrow crowns, Los Angeles County
D = city('lacounty')
ok = (D.height_m >= 12) & (D.lodec == 0) & (D.sun == 0)
grp = pd.Series(np.where(D.palm, 'palm>=12', 'other>=12'), index=D.index).where(ok)
R['b'] = dict(city='lacounty', **select(D, grp, {'palm>=12': 5, 'other>=12': 5}, exclude=(D.sun == 1)))
# c: leaf-off acquisition, Tokyo (February 2020 image)
D = city('tokyo')
ok = (D.height_m >= 8) & D.lh.isin(['D', 'E']) & (~D.palm) & (D.sun == 0) & (D.blk == '2020-02')
grp = D.lh.astype(object).where(ok).map({'D': 'deciduous>=8', 'E': 'evergreen>=8'})
R['c'] = dict(city='tokyo', **select(D, grp, {'deciduous>=8': 6, 'evergreen>=8': 6}, exclude=(D.sun == 1) | (D.blk != '2020-02')))
# d: building shadow, Taipei
D = city('taipei')
ok = D.height_m >= 8
grp = pd.Series(np.where(D.sun == 1, 'sun-side>=8', 'no flag>=8'), index=D.index).where(ok)
R['d'] = dict(city='taipei', **select(D, grp, {'sun-side>=8': 5, 'no flag>=8': 5}))

json.dump(R, open(os.path.join(f6base.ROOT, 'outputs', 'discussion_cases.json'), 'w'), indent=1)
for k, v in R.items():
    print(k, v['city'], 'candidates', v['n_candidates'], 'ref', v['ref'])
    for t in v['top']:
        print('   ', t['score'], t['centre_row'], round(t['lon'], 5), round(t['lat'], 5), t['n'], t['det'])
