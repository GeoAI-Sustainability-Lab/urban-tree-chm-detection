# -*- coding: utf-8 -*-
"""Stage 17  Citywide street-level trunk evidence for Taipei inventory trees (fact S17.trunks, class B).

Source: the citywide run of the street-view DBH study in this project (Projects/街景推估行道樹參數研究): 20,821 Mapillary
360-degree panoramas captured 2022 or later, 4-20 m from Taipei inventory trees (author archive
StreetTree_SVI_City_20261025), trunks detected with Grounding DINO tiny ("tree trunk.") and segmented with SAM 2.1 small
(derived/v2b_trunks, one pickle per panorama), computed poses from the Mapillary API (city_meta_20720).
Steps (the v2.1b procedure of that study, c4_city_reg.py, unchanged except for paths):
  1 each trunk mask -> one ray (camera position, azimuth of the mask centre line between 30th and 70th percentile rows);
  2 each capture sequence is cut into ~200 m chunks; per chunk one shift (<= 3 m) and yaw (<= 3 deg) is chosen by grid search
    to maximise the number of rays passing within 0.4 m (Gaussian weight) of an inventory position 3-20 m ahead;
  3 each ray is assigned to the inventory tree with the smallest perpendicular distance (<= 0.6 m, 3-20 m ahead);
  4 a tree with rays from >= 2 panoramas whose least-squares intersection lies <= 1.5 m from the record, with every ray
    <= 0.6 m from it and an azimuth spread >= 8 deg, is 'confirmed by intersection'.
Trees with >= 2 such panoramas within 4-20 m are 'covered'. Outputs streetview17/trees_trunks.csv (one row per audit
tree in Taipei, joined on TWD97 coordinates) and the fact. Deterministic (no sampling)."""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

SV = os.path.join(DATA, 'svi_city'); TD = os.path.join(SV, 'trunks'); OUT = os.path.join(DATA, 'streetview17'); os.makedirs(OUT, exist_ok=True)
TMAX, YMAX, SIG, PGATE, CHUNK_M = 3.0, 3.0, 0.4, 0.6, 200.0
LON0, LAT0 = 121.55, 25.05; KX = 111320 * np.cos(np.radians(LAT0)); KY = 110540

def rotmat(r): return Rot.from_rotvec(np.asarray(r, float)).as_matrix()
def pix2world(R, u, v, W, H):
    lon = (np.asarray(u) / W - 0.5) * 2 * np.pi; lat = (0.5 - np.asarray(v) / H) * np.pi
    b = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    return (R.T @ b.T).T

def meta(i):
    for d in (os.path.join(SV, 'meta', 'city_meta'), os.path.join(SV, 'snap', 'work', 'meta')):
        f = os.path.join(d, f'{i}.json')
        if os.path.exists(f): return json.load(open(f))
    return None

def feats(i):
    rec = pickle.load(open(os.path.join(TD, f'{i}.pkl'), 'rb')); m = meta(i)
    if m is None or not m.get('computed_rotation') or not m.get('computed_geometry'): return []
    R = rotmat(m['computed_rotation']); Wd, H = rec['W'], rec['H']
    lon, lat = m['computed_geometry']['coordinates']; out = []
    for k, tk in enumerate(rec['trunks']):
        V, L, Rr = tk.get('V'), tk.get('L'), tk.get('R')
        if V is None or len(V) < 10 or tk.get('npx', 0) < 50: continue
        if (V.max() - V.min()) / max(1, np.median(Rr - L)) < 2.0: continue
        dl = pix2world(R, L % Wd, V, Wd, H); dr = pix2world(R, Rr % Wd, V, Wd, H)
        c = dl + dr; c /= np.linalg.norm(c, axis=1, keepdims=True)
        mid = (V >= np.percentile(V, 30)) & (V <= np.percentile(V, 70)); cm = c[mid].mean(0)
        out.append(dict(pano=i, k=k, seq=m.get('sequence'), x0=(lon - LON0) * KX, y0=(lat - LAT0) * KY, az0=float(np.arctan2(cm[0], cm[1])),
                        t=m.get('captured_at'), model=m.get('model') or 'none', score=tk['score']))
    return out

def main():
    t0 = time.time(); fr = os.path.join(OUT, 'rays.pkl')
    if os.path.exists(fr): R = pd.read_pickle(fr)
    else:
        ids = sorted(f[:-4] for f in os.listdir(TD) if f.endswith('.pkl'))
        with Pool(2) as p: res = p.map(feats, ids, chunksize=200)
        R = pd.DataFrame([r for L in res for r in L]); R.to_pickle(fr)
    log(f'rays {len(R)} panos {R.pano.nunique()} seqs {R.seq.nunique()}')
    t = pd.read_pickle(os.path.join(SV, 'snap', 'work', 'trees.pkl')); t = t[t.qc_ok].reset_index(drop=True)
    P = np.c_[(t.lon - LON0) * KX, (t.lat - LAT0) * KY]; kdP = cKDTree(P)
    cam = R.drop_duplicates('pano')[['pano', 'seq', 'x0', 'y0', 't']].sort_values(['seq', 't'])
    cam['step'] = np.hypot(cam.groupby('seq').x0.diff(), cam.groupby('seq').y0.diff()).fillna(0)
    cam['chunk'] = cam.seq + '_' + (cam.groupby('seq').step.cumsum() // CHUNK_M).astype(int).astype(str)
    R = R.merge(cam[['pano', 'chunk']], on='pano')
    O = R[['x0', 'y0']].values; nb = kdP.query_ball_point(O, 25.0)
    ri = np.repeat(np.arange(len(R)), [len(n) for n in nb]); tj = np.concatenate([np.array(n, int) for n in nb])
    AZ = R.az0.values; chunk_codes, chunk_idx = np.unique(R.chunk.values, return_inverse=True)
    pair_chunk = chunk_idx[ri]; order = np.argsort(pair_chunk, kind='stable'); ri, tj, pair_chunk = ri[order], tj[order], pair_chunk[order]
    bounds = np.searchsorted(pair_chunk, np.arange(len(chunk_codes) + 1)); nray_chunk = np.bincount(chunk_idx, minlength=len(chunk_codes))
    log(f'pairs {len(ri)} chunks {len(chunk_codes)}')
    reg_f = os.path.join(OUT, 'registration.csv')
    if os.path.exists(reg_f):
        REG = pd.read_csv(reg_f).set_index('chunk').reindex(chunk_codes); corr = REG[['dx', 'dy', 'dpsi']].fillna(0).values
    else:
        def score(rr, rr_local, jj, nr, tx, ty, dp):
            a = AZ[rr] + np.radians(dp); dx_ = P[jj, 0] - (O[rr, 0] + tx); dy_ = P[jj, 1] - (O[rr, 1] + ty)
            al = dx_ * np.sin(a) + dy_ * np.cos(a); pe = np.abs(dx_ * np.cos(a) - dy_ * np.sin(a))
            w = np.where((al > 3) & (al < 20), np.exp(-pe ** 2 / (2 * SIG ** 2)), 0)
            best = np.zeros(nr); np.maximum.at(best, rr_local, w)
            return best.sum() - 0.05 * np.hypot(tx, ty) - 0.05 * abs(dp)
        corr = np.zeros((len(chunk_codes), 3)); reg_rows = []
        gT = [(x, y) for x in np.arange(-TMAX, TMAX + 1e-9, 0.5) for y in np.arange(-TMAX, TMAX + 1e-9, 0.5) if x * x + y * y <= TMAX * TMAX + 1e-9]
        for c in range(len(chunk_codes)):
            a, b = bounds[c], bounds[c + 1]
            if nray_chunk[c] < 15 or b - a == 0: reg_rows.append((chunk_codes[c], nray_chunk[c], 0, 0, 0, np.nan, np.nan)); continue
            rr = ri[a:b]; jj = tj[a:b]; u, rr_local = np.unique(rr, return_inverse=True); nr = len(u)
            s0 = score(rr, rr_local, jj, nr, 0, 0, 0); best = (s0, 0.0, 0.0, 0.0)
            for dp in np.arange(-YMAX, YMAX + 1e-9, 1.0):
                for tx, ty in gT:
                    s = score(rr, rr_local, jj, nr, tx, ty, dp)
                    if s > best[0]: best = (s, tx, ty, dp)
            _, bx, by, bp = best
            for dp in bp + np.arange(-1, 1.01, 0.25):
                if abs(dp) > YMAX: continue
                for tx in bx + np.arange(-0.5, 0.51, 0.1):
                    for ty in by + np.arange(-0.5, 0.51, 0.1):
                        if tx * tx + ty * ty > TMAX * TMAX: continue
                        s = score(rr, rr_local, jj, nr, tx, ty, dp)
                        if s > best[0]: best = (s, tx, ty, dp)
            corr[c] = best[1:]; reg_rows.append((chunk_codes[c], nray_chunk[c], best[1], best[2], best[3], best[0], s0))
            if c % 100 == 0: log(f'chunk {c}/{len(chunk_codes)}')
        REG = pd.DataFrame(reg_rows, columns=['chunk', 'n_rays', 'dx', 'dy', 'dpsi', 'score', 'score0']); REG.to_csv(reg_f, index=False)
    R['x'] = R.x0 + corr[chunk_idx, 0]; R['y'] = R.y0 + corr[chunk_idx, 1]; R['az'] = R.az0 + np.radians(corr[chunk_idx, 2])
    ri0 = np.repeat(np.arange(len(R)), [len(n) for n in nb]); tj0 = np.concatenate([np.array(n, int) for n in nb])
    a = R.az.values[ri0]; dx_ = P[tj0, 0] - R.x.values[ri0]; dy_ = P[tj0, 1] - R.y.values[ri0]
    al = dx_ * np.sin(a) + dy_ * np.cos(a); pe = np.abs(dx_ * np.cos(a) - dy_ * np.sin(a)); ok = (al > 3) & (al < 20)
    Pr = pd.DataFrame(dict(r=ri0[ok], j=tj0[ok], pe=pe[ok], al=al[ok])).sort_values('pe').drop_duplicates('r'); Pr = Pr[Pr.pe <= PGATE]
    Pr['pano'] = R.pano.values[Pr.r]; Pr = Pr.drop_duplicates(['pano', 'j'])
    Xr, Yr, AZr = R.x.values, R.y.values, R.az.values; rows = []
    for j, g in Pr.groupby('j'):
        rr = g.r.values; Og = np.c_[Xr[rr], Yr[rr]]; Dg = np.c_[np.sin(AZr[rr]), np.cos(AZr[rr])]; Pj = P[j]
        rec = dict(j=j, TreeID=t.TreeID.iloc[j], n_pano_assigned=len(rr), n_seq_assigned=len(set(R.seq.values[rr])), t_img_max=float(np.max(R.t.values[rr].astype(float))))
        T = None
        if len(rr) >= 2:
            spread = np.degrees(np.ptp(np.unwrap(AZr[rr]))); rec['spread'] = spread
            Am = np.zeros((2, 2)); bb = np.zeros(2)
            for o, d in zip(Og, Dg): Pp = np.eye(2) - np.outer(d, d); Am += Pp; bb += Pp @ o
            if spread >= 8 and np.linalg.cond(Am) < 1e4:
                T = np.linalg.solve(Am, bb)
                res = np.array([np.linalg.norm((np.eye(2) - np.outer(d, d)) @ (T - o)) for o, d in zip(Og, Dg)])
                if res.max() > 0.6 or np.linalg.norm(T - Pj) > 1.5: T = None
        rec['mode'] = 'multi' if T is not None else 'anchored'
        if T is not None: rec['off_inv'] = float(np.linalg.norm(T - Pj))
        rows.append(rec)
    A = pd.DataFrame(rows)
    F = pd.read_pickle(os.path.join(SV, 'snap', 'work', 'city_feasibility.pkl'))[['TreeID', 'n_pano', 'n_seq', 'covered', 'latest_year', 'Diameter', 'TreeHeight', 'SurveyDate', 'TreeType', 'x', 'y']]
    F = F.merge(A.drop(columns='j'), on='TreeID', how='left')
    F['n_pano_assigned'] = F.n_pano_assigned.fillna(0).astype(int); F['mode'] = F['mode'].fillna('none')
    F['trunk_class'] = np.where(~F.covered, 'not_covered', np.where(F['mode'] == 'multi', 'intersection', np.where(F.n_pano_assigned >= 1, 'ray_only', 'no_ray')))
    T = load('taipei', keep_nontree=True).copy(); T['key'] = (T.x.round(2).astype(str) + '_' + T.y.round(2).astype(str)); F['key'] = (F.x.round(2).astype(str) + '_' + F.y.round(2).astype(str))
    F = F.drop_duplicates('key'); M = T.merge(F.drop(columns=['x', 'y']), on='key', how='left')
    M[['city', 'lon', 'lat', 'height_m', 'miss1', 'miss2', 'v2', 'shaded', 'shaded_anti', 'hw', 'acq', 'TreeID', 'Diameter', 'TreeHeight', 'SurveyDate', 'TreeType',
       'n_pano', 'n_pano_assigned', 'mode', 'off_inv', 'trunk_class', 'latest_year']].to_csv(os.path.join(OUT, 'trees_trunks.csv'), index=False)
    # ---------------- summaries (audit trees >= 8 m)
    M8 = M[(M.height_m >= 8) & M.trunk_class.notna()]; C8 = M8[M8.trunk_class != 'not_covered']
    def share(d, cls): return float((d.trunk_class == cls).mean()) if len(d) else None
    by_status = {s: dict(n=int(len(d)), intersection=share(d, 'intersection'), ray_only=share(d, 'ray_only'), no_ray=share(d, 'no_ray'))
                 for s, d in (('detected', C8[C8.miss2 == 0]), ('omitted', C8[C8.miss2 == 1]),
                              ('omitted_sunward', C8[(C8.miss2 == 1) & (C8.shaded == 1)]), ('omitted_no_flag', C8[(C8.miss2 == 1) & (C8.shaded != 1)]))}
    det_by_class = {c: dict(n=int(len(d)), detection=float(1 - d.miss2.mean()) if len(d) else None) for c, d in C8.groupby('trunk_class')}
    big = C8[C8.Diameter >= 20]
    det_by_class_big = {c: dict(n=int(len(d)), detection=float(1 - d.miss2.mean())) for c, d in big.groupby('trunk_class')}
    hc = {}
    for lab, lo, hi in (('8-12', 8, 12), ('12-16', 12, 16), ('16-40', 16, 40.1)):
        d = C8[(C8.height_m >= lo) & (C8.height_m < hi)]
        hc[lab] = dict(n=int(len(d)), int_detected=share(d[d.miss2 == 0], 'intersection'), int_omitted=share(d[d.miss2 == 1], 'intersection'))
    from scipy.stats import chi2_contingency
    tab = pd.crosstab(C8.miss2, C8.trunk_class); chi2, pval = chi2_contingency(tab)[:2]
    rngb = np.random.default_rng(20261104); Bn = 4000
    def ratio_ci(a, b):
        a = np.asarray(a, float); b = np.asarray(b, float); R_ = [rngb.choice(a, len(a)).mean() / rngb.choice(b, len(b)).mean() for _ in range(Bn)]
        return dict(ratio=float(a.mean() / b.mean()), lo=float(np.percentile(R_, 2.5)), hi=float(np.percentile(R_, 97.5)))
    om8, de8 = C8[C8.miss2 == 1], C8[C8.miss2 == 0]
    ratio_int = ratio_ci(om8.trunk_class == 'intersection', de8.trunk_class == 'intersection')
    ratio_any = ratio_ci(om8.trunk_class != 'no_ray', de8.trunk_class != 'no_ray')
    for lab, lo, hi in (('8-12', 8, 12), ('12-16', 12, 16), ('16-40', 16, 40.1)):
        d = C8[(C8.height_m >= lo) & (C8.height_m < hi)]
        hc[lab].update(n_detected=int((d.miss2 == 0).sum()), n_omitted=int((d.miss2 == 1).sum()),
                       k_int_detected=int(((d.miss2 == 0) & (d.trunk_class == 'intersection')).sum()), k_int_omitted=int(((d.miss2 == 1) & (d.trunk_class == 'intersection')).sum()))
    summ = dict(chi2_status_by_class=float(chi2), p_status_by_class=float(pval), ratio_intersection=ratio_int, ratio_any_ray=ratio_any,
                detection_covered=float(1 - C8.miss2.mean()),
                n_panos_with_rays=int(R.pano.nunique()), n_rays=int(len(R)), n_chunks=int(len(chunk_codes)),
                n_trees_qc=int(len(t)), n_assigned_trees=int(len(A)), n_intersection_trees=int((A['mode'] == 'multi').sum()),
                audit_trees=int(len(M)), audit_joined=int(M.trunk_class.notna().sum()), audit_ge8=int((M.height_m >= 8).sum()),
                audit_ge8_covered=int(len(C8)), audit_ge8_covered_share=float(len(C8) / max(1, len(M8))),
                by_status=by_status, detection_by_class=det_by_class, detection_by_class_dbh20=det_by_class_big, by_height=hc,
                survey_year_share_2022plus=float((pd.to_datetime(M.SurveyDate, errors='coerce').dt.year >= 2022).mean()))
    fact('S17.trunks', dict(summary=summ),
         'Taipei inventory trees covered by >= 2 Mapillary 360-degree panoramas (2022+, 4-20 m): trunk rays from Grounding DINO + SAM 2.1 masks '
         '(street-view DBH study, citywide run), chunk registration and inventory-anchored association as in that study (v2.1b); '
         'shares of trees with a multi-view intersection <= 1.5 m from the record, with rays only, or with no assigned ray, by CHM v2 detection status.',
         'author archive StreetTree_SVI_City_20261025 (v2b_trunks, city_meta_20720, cloud_work_snapshot trees.pkl, city_feasibility.pkl); '
         'Projects/街景推估行道樹參數研究/scripts/c4_city_reg.py', 'B', note='imagery 2022 or later; Taipei CHM imagery 2016-12 to 2018-08')
    save(); log(json.dumps(summ, indent=1)[:3000]); log(f'done {time.time() - t0:.0f}s')

if __name__ == '__main__':
    main()
