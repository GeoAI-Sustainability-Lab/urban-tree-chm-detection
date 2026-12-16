# -*- coding: utf-8 -*-
"""Stage 27  Windows of the Discussion image cases (Fig. 9), chosen by explicit rules (facts S28.*, class B).

Each case compares two or three groups of inventoried trees inside one window of 120 m x 84 m (ground metres). A candidate window is
centred on an inventoried tree of the case; it qualifies when every group has at least `need` trees, no excluded tree lies in it and it
holds at most 45 inventoried trees (so that the markers of Fig. 9 stay legible). Qualifying windows are ranked by the mean absolute
difference between the CHM v2 detection rate of each group in the window and in the whole city, so the chosen window shows the city's
typical contrast; ties go to the window with more trees, then to the lower row number. The first window of each case is drawn in Fig. 9.

  a  crown size, Lyon: recorded crown < 4 m, 4-8 m and >= 8 m; no leaf-off deciduous tree and no sun-side flag in the window, and every
     tree of the window planted before the acquisition year (inventory planting year, the field of S6.planting); the city reference
     rates of this case are computed over the trees that meet the same conditions (v42: the v41 window held trees planted after the image)
  b  narrow crowns, Los Angeles County: palms and other trees >= 12 m (neither leaf-off deciduous nor flagged); no flag in the window
  c  leaf-off acquisition, Tokyo (image of February 2020): deciduous and evergreen trees >= 8 m, no palms; every tree of the window in
     that image and none flagged
  d  building shadow, Taipei: trees >= 8 m with and without the sun-side building flag

Groups are counted from the trees inside the window as Fig. 9 draws it (EPSG:3857 box of 120 / cos(lat) by 84 / cos(lat) web-mercator
metres around the centre tree). Per-tree taxa, leaf habit and crown come from data_root/species_trees.parquet (verify_26_species.py).
usage: python3 code/run_stage.py verify/verify_27_cases.py      also writes outputs/discussion_cases.json for code/figs6_cases.py
"""
import json
import math

from scipy.spatial import cKDTree

from vlib import *
import taxa

HALF_W, HALF_H, MAXN = 60.0, 42.0, 45
R_ = 6378137.0
log('stage 27  windows of the Discussion image cases')
SP = pd.read_parquet(os.path.join(DATA, 'species_trees.parquet'))
SP['palm'] = SP.genus.isin(taxa.PALM_GENERA)


def city(c):
    T = load(c)[['row', 'blk', 'miss2', 'shaded', 'acq', 'acq_year', 'plant_year']]
    D = SP[SP.city == c].merge(T, on='row', how='left')
    assert (D.det == 1 - D.miss2).all() and (D.sun == D.shaded).all()
    lat0 = float(D.lat.median())
    D['gx'] = (D.lon - D.lon.median()) * 111320.0 * np.cos(np.radians(lat0))
    D['gy'] = (D.lat - D.lat.median()) * 110540.0
    D['X'] = R_ * np.radians(D.lon)
    D['Y'] = R_ * np.log(np.tan(np.pi / 4 + np.radians(D.lat) / 2))
    return D.reset_index(drop=True)


def select(D, grp, need, exclude, top=5):
    ref = D[grp.notna()].groupby(grp[grp.notna()]).det.mean().to_dict()
    tree = cKDTree(D[['gx', 'gy']].values)
    cand = np.where(grp.notna().values)[0]
    G, DET, EX = grp.values, D.det.values, exclude.values
    out = []
    for i, nb in zip(cand, tree.query_ball_point(D[['gx', 'gy']].values[cand], float(np.hypot(HALF_W, HALF_H)))):
        nb = np.asarray(nb)
        nb = nb[(np.abs(D.gx.values[nb] - D.gx.values[i]) <= HALF_W) & (np.abs(D.gy.values[nb] - D.gy.values[i]) <= HALF_H)]
        if EX[nb].any() or len(nb) > MAXN:
            continue
        cnt = {g: int((G[nb] == g).sum()) for g in need}
        if any(cnt[g] < need[g] for g in need):
            continue
        dt = {g: int(DET[nb[G[nb] == g]].sum()) for g in need}
        score = float(np.mean([abs(dt[g] / cnt[g] - ref[g]) for g in need]))
        out.append((score, -sum(cnt.values()), int(D.row.values[i]), i, cnt, dt))
    out.sort(key=lambda t: t[:3])
    res, used = [], []
    for score, _, row, i, cnt, dt in out:
        if any(np.hypot(D.gx.values[i] - D.gx.values[j], D.gy.values[i] - D.gy.values[j]) < 2 * HALF_W for j in used):
            continue
        used.append(i)
        res.append(dict(score=round(score, 4), centre_row=row, lon=float(D.lon.values[i]), lat=float(D.lat.values[i]), n=cnt, det=dt))
        if len(res) >= top:
            break
    return dict(n_candidates=len(out), ref={k: float(v) for k, v in ref.items()}, need=need, top=res)


def in_box(D, t):
    """Trees inside the window as Fig. 9 draws it."""
    k = math.cos(math.radians(t['lat']))
    Xc = R_ * math.radians(t['lon'])
    Yc = R_ * math.log(math.tan(math.pi / 4 + math.radians(t['lat']) / 2))
    m = D.X.between(Xc - HALF_W / k, Xc + HALF_W / k) & D.Y.between(Yc - HALF_H / k, Yc + HALF_H / k)
    return D[m]


R = {}
# a: crown size, Lyon
D = city('lyon')
py = pd.to_numeric(D.plant_year, errors='coerce').where(lambda v: v.between(1800, 2026))
pre = py.notna() & (py < D.acq_year)                 # planted before the acquisition year
gen = (D.lodec == 0) & (D.sun == 0) & pre
cg = pd.cut(D.crown_m, [0, 4, 8, 100], right=False, labels=['crown<4', 'crown4-8', 'crown>=8']).astype(object)
grp = cg.where(gen & D.crown_m.notna())
S = select(D, grp, {'crown<4': 6, 'crown4-8': 6, 'crown>=8': 6}, exclude=~gen)
W = in_box(D, S['top'][0]); gW = grp.loc[W.index]
S['window'] = dict(n_trees=int(len(W)), acq=W.acq.astype(str).str[:7].mode().iloc[0],
                   groups={g: dict(n=int((gW == g).sum()), det=int(W.det[gW == g].sum()), crown_median=float(W.crown_m[gW == g].median())) for g in S['need']},
                   planting_years=[int(py.loc[W.index].min()), int(py.loc[W.index].max())])
R['a'] = dict(city='lyon', **S)
# b: narrow crowns, Los Angeles County
D = city('lacounty')
ok = (D.height_m >= 12) & (D.lodec == 0) & (D.sun == 0)
grp = pd.Series(np.where(D.palm, 'palm>=12', 'other>=12'), index=D.index).where(ok)
S = select(D, grp, {'palm>=12': 5, 'other>=12': 5}, exclude=(D.sun == 1))
W = in_box(D, S['top'][0]); gW = grp.loc[W.index]
S['window'] = dict(n_trees=int(len(W)), acq=W.acq.astype(str).str[:7].mode().iloc[0],
                   groups={g: dict(n=int((gW == g).sum()), det=int(W.det[gW == g].sum()), crown_median=float(W.crown_m[gW == g].median()),
                                   height_median=float(W.height_m[gW == g].median())) for g in S['need']},
                   palm_genera={k: int(v) for k, v in W.genus[gW == 'palm>=12'].value_counts().items()})
R['b'] = dict(city='lacounty', **S)
# c: leaf-off acquisition, Tokyo (February 2020 image)
D = city('tokyo')
ok = (D.height_m >= 8) & D.lh.isin(['D', 'E']) & (~D.palm) & (D.sun == 0) & (D.blk == '2020-02')
grp = D.lh.astype(object).where(ok).map({'D': 'deciduous>=8', 'E': 'evergreen>=8'})
S = select(D, grp, {'deciduous>=8': 6, 'evergreen>=8': 6}, exclude=(D.sun == 1) | (D.blk != '2020-02'))
W = in_box(D, S['top'][0]); gW = grp.loc[W.index]
S['window'] = dict(n_trees=int(len(W)), acq=W.acq.astype(str).str[:7].mode().iloc[0],
                   groups={g: dict(n=int((gW == g).sum()), det=int(W.det[gW == g].sum()), height_median=float(W.height_m[gW == g].median()))
                           for g in S['need']},
                   genera={g: {k: int(v) for k, v in W.genus[gW == g].value_counts().head(4).items()} for g in S['need']})
R['c'] = dict(city='tokyo', **S)
# d: building shadow, Taipei
D = city('taipei')
ok = D.height_m >= 8
grp = pd.Series(np.where(D.sun == 1, 'sun-side>=8', 'no flag>=8'), index=D.index).where(ok)
S = select(D, grp, {'sun-side>=8': 5, 'no flag>=8': 5}, exclude=pd.Series(False, index=D.index))
W = in_box(D, S['top'][0]); gW = grp.loc[W.index]
S['window'] = dict(n_trees=int(len(W)), acq=W.acq.astype(str).str[:7].mode().iloc[0],
                   groups={g: dict(n=int((gW == g).sum()), det=int(W.det[gW == g].sum()), height_median=float(W.height_m[gW == g].median()))
                           for g in S['need']})
R['d'] = dict(city='taipei', **S)

for k, v in R.items():
    w = v['window']['groups']
    assert all(w[g]['n'] == v['top'][0]['n'][g] and w[g]['det'] == v['top'][0]['det'][g] for g in w), (k, w, v['top'][0])
    log(f"{k} {v['city']}: {v['n_candidates']} candidate windows; first {v['top'][0]['centre_row']} {w}")
fact('S28.cases', dict(R, rule=dict(window_m=[2 * HALF_W, 2 * HALF_H], max_trees=MAXN)), 'windows of the four Discussion image cases (Fig. 9): rule, candidate count, city reference rate of every group, '
     'the five best windows and the counts of the first window as drawn', 'species_trees.parquet; canyon tables; verify_27_cases.py', 'B',
     note='a window qualifies when every group reaches its minimum count, it holds at most 45 trees and no excluded tree; ranked by the mean '
          'absolute difference from the city rates; case a uses only trees planted before the acquisition year, in the window and in the city rates')
save()
json.dump(R, open(os.path.join(MS, 'outputs', 'discussion_cases.json'), 'w'), indent=1)
