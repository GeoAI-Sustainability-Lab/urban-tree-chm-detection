# -*- coding: utf-8 -*-
"""Co-registration windows chosen without any tree inventory of the city.
Candidates: cells of a regular grid of 512 x 512 pixels over the rectangle that holds the study area of the city. The image date of a cell is that of its centre (released metadata of CHM v2).
For every image date the cells are taken in random order, and the first eight with a building share of 2 to 90% (public footprints) are kept. The same correlation surfaces as in coreg56.py are then computed for them.
usage: coreg_free.py <city> [seed]"""
import sys, os, time, pickle, numpy as np, pandas as pd, shapely
import fusionlib as F, feat, inventory; from coreg56 import one; from newcity import footprints, by_cell; from newcity2 import acquisition; from concurrent.futures import ThreadPoolExecutor; from rasterio.features import rasterize; from rasterio.transform import from_origin
MAIN = 'work/fusion'; OUT = 'work/validation/free'; os.makedirs(OUT, exist_ok=True)
WANT, BATCH, S, LO, HI, MAXTRY = 8, 24, 512, .02, .90, 6
def buildings(P, D=None):
    """footprints that touch the cells P (column and row of the upper left pixel), Web Mercator; D: inventoried trees of a benchmark city, whose footprints are those of the cells of 0.01 degree around the trees (newcity.by_cell)"""
    b = footprints(P, 60., S); b = b if D is None else by_cell(b, D.lon, D.lat); return shapely.transform(shapely.from_wkb(b), lambda a: F.merc(a[:, 0], a[:, 1])) if len(b) else np.array([], object)
def share(P, G):
    tr = shapely.STRtree(G) if len(G) else None; out = []
    for x, y in P:
        t = from_origin(x * F.RES - F.R0, F.R0 - y * F.RES, F.RES * 2, F.RES * 2); k = tr.query(shapely.box(t.c, t.f - S * F.RES, t.c + S * F.RES, t.f)) if tr is not None else []; out.append(float(rasterize([(z, 1) for z in G[k]], out_shape=(S // 2, S // 2), transform=t, fill=0, dtype='uint8').mean()) if len(k) else 0.)
    return np.array(out)
def run(c, seed=51):
    t0 = time.time(); T = pd.read_pickle(f'{MAIN}/table56c.pkl'); T = T[T.city == c]; want = [d for d in T.date.astype(str).unique() if d not in ('NaT', 'nan', 'None')]; gx, gy = feat.pix(T.lon.values, T.lat.values)
    X, Y = np.meshgrid(np.arange(int(gx.min()) // S, int(gx.max()) // S + 1) * S, np.arange(int(gy.min()) // S, int(gy.max()) // S + 1) * S); A = np.c_[X.ravel(), Y.ravel()]; lo, la = F.lonlat((A[:, 0] + S / 2) * F.RES - F.R0, F.R0 - (A[:, 1] + S / 2) * F.RES); D = inventory.benchmark(c) if c in inventory.BENCHMARK else None; d = acquisition(lo, la).dt.strftime('%Y-%m-%d').fillna('NaT').values
    rng = np.random.default_rng(seed); order = {k: rng.permutation(np.where(d == k)[0]) for k in want}; got = {k: [] for k in want}; pos = {k: 0 for k in want}; tried = {k: 0 for k in want}; Gs = []
    for _ in range(MAXTRY):
        j = {k: order[k][pos[k]:pos[k] + BATCH] for k in want if len(got[k]) < WANT and pos[k] < len(order[k])}
        if not j: break
        ix = np.concatenate(list(j.values())); G = buildings(A[ix], D); sh = dict(zip(ix, share(A[ix], G))); Gs.append(G)
        for k, v in j.items():
            pos[k] += len(v)
            for i in v:
                if len(got[k]) >= WANT: break
                tried[k] += 1
                if LO <= sh[i] <= HI: got[k].append(i)
    G = np.concatenate(Gs) if Gs else np.array([], object); tr = shapely.STRtree(G); near = lambda bx: G[np.unique(tr.query(bx))]; sel = [(k, i) for k in want for i in got[k]]; O = np.array([[A[i, 0] + S // 2 - 128, A[i, 1] + S // 2 - 128] for _, i in sel]).reshape(-1, 2)
    with ThreadPoolExecutor(6) as ex: L = list(ex.map(lambda i: one(c, O, near, '/nonexistent', i), range(len(O))))
    n = pd.Series(T.date.astype(str)).value_counts(); info = pd.DataFrame([dict(date=k, positions=int(n[k]), cells=len(order[k]), tried=tried[k], windows=len(got[k])) for k in want]); wl, wa = F.lonlat((O[:, 0] + 128) * F.RES - F.R0, F.R0 - (O[:, 1] + 128) * F.RES) if len(O) else ([], [])
    pickle.dump(dict(L=L, date=np.array([k for k, _ in sel]), lon=np.asarray(wl), lat=np.asarray(wa), info=info), open(f'{OUT}/{c}_{seed}.pkl', 'wb')); print(f"{c}: grid {len(A)} cells, dates {len(want)}, windows {len(O)}, dates with >= 3 windows {(info.windows >= 3).sum()}, positions on them {info.positions[info.windows >= 3].sum() / len(T):.4f}; {time.time() - t0:.0f} s", flush=True)
if __name__ == '__main__': run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 51); sys.stdout.flush(); os._exit(0)
