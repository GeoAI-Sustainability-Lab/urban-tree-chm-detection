# -*- coding: utf-8 -*-
"""Co-registration windows chosen without any tree inventory of the city.
Candidates: cells of a regular grid of 512 x 512 pixels over the rectangle that holds the study area of the city. The image date of a cell is that of its centre (released metadata of CHM v2).
For every image date the cells are taken in random order, and the first eight with a building share of 2 to 90% (public footprints) are kept. The same correlation surfaces as in coreg56.py are then computed for them.
usage: coreg_free.py <city> [seed]"""
import sys, os, time, pickle, numpy as np, pandas as pd, shapely
os.environ.update(DATA_ROOT='data_root', MS_ROOT='data_root', RAW_ROOT='data_root/raw_inventories')
sys.path[:0] = ['workflow', 'workflow', 'workflow']
import fusionlib as F, feat, duckdb; from coreg56 import one; from newcity2 import acquisition; from concurrent.futures import ThreadPoolExecutor; from rasterio.features import rasterize; from rasterio.transform import from_origin
CS = 'work'; MAIN = f'{CS}/fusion'; OUT = f'{CS}/validation/free'; os.makedirs(OUT, exist_ok=True); EXT = f'data_root/dl/overture_20261118'; BASE = 's3://overturemaps-us-west-2/release/2026-11-18.0'
WANT, BATCH, S, LO, HI, MAXTRY = 8, 24, 512, .02, .90, 6
def boxes(P, pad=60.):
    """boxes in degrees of the cells P (column and row of the upper left pixel) with a margin in metres"""
    lo0, la1 = F.lonlat(P[:, 0] * F.RES - F.R0, F.R0 - P[:, 1] * F.RES); lo1, la0 = F.lonlat((P[:, 0] + S) * F.RES - F.R0, F.R0 - (P[:, 1] + S) * F.RES); p = pad / 111000.; q = p / np.cos(np.radians(la0)); return np.c_[lo0 - q, la0 - p, lo1 + q, la1 + p]
def buildings(c, P):
    """footprints that touch the cells P, Web Mercator; local extract for the benchmark cities, release files for the others"""
    b = pd.DataFrame(boxes(P), columns=['a', 'b', 'c', 'd']); con = duckdb.connect(); con.execute('SET threads=8; SET enable_progress_bar=false')
    if os.path.exists(f'{EXT}/{c}.parquet'):
        con.execute('INSTALL spatial; LOAD spatial'); con.register('w', b); X0, Y0, X1, Y1 = b.a.min(), b.b.min(), b.c.max(), b.d.max()
        d = con.execute(f"WITH s AS (SELECT wkb, ST_XMin(ST_GeomFromWKB(wkb)) x0, ST_XMax(ST_GeomFromWKB(wkb)) x1, ST_YMin(ST_GeomFromWKB(wkb)) y0, ST_YMax(ST_GeomFromWKB(wkb)) y1 FROM read_parquet('{EXT}/{c}.parquet')) SELECT wkb FROM s WHERE x0 <= {X1} AND x1 >= {X0} AND y0 <= {Y1} AND y1 >= {Y0} AND EXISTS (SELECT 1 FROM w WHERE s.x0 <= w.c AND s.x1 >= w.a AND s.y0 <= w.d AND s.y1 >= w.b)").df()
    else:
        con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'"); con.register('w', b); X0, Y0, X1, Y1 = b.a.min(), b.b.min(), b.c.max(), b.d.max()
        d = con.execute(f"WITH s AS (SELECT geometry AS wkb, bbox FROM read_parquet('{BASE}/theme=buildings/type=building/*', hive_partitioning=1) WHERE bbox.xmin <= {X1} AND bbox.xmax >= {X0} AND bbox.ymin <= {Y1} AND bbox.ymax >= {Y0}) SELECT wkb FROM s WHERE EXISTS (SELECT 1 FROM w WHERE s.bbox.xmin <= w.c AND s.bbox.xmax >= w.a AND s.bbox.ymin <= w.d AND s.bbox.ymax >= w.b)").df()
    con.close(); return shapely.transform(shapely.from_wkb([bytes(x) for x in d.wkb]), lambda a: F.merc(a[:, 0], a[:, 1])) if len(d) else np.array([], object)
def share(P, G):
    tr = shapely.STRtree(G) if len(G) else None; out = []
    for x, y in P:
        t = from_origin(x * F.RES - F.R0, F.R0 - y * F.RES, F.RES * 2, F.RES * 2); k = tr.query(shapely.box(t.c, t.f - S * F.RES, t.c + S * F.RES, t.f)) if tr is not None else []; out.append(float(rasterize([(z, 1) for z in G[k]], out_shape=(S // 2, S // 2), transform=t, fill=0, dtype='uint8').mean()) if len(k) else 0.)
    return np.array(out)
def run(c, seed=51):
    t0 = time.time(); T = pd.read_pickle(f'{MAIN}/table56c.pkl'); T = T[T.city == c]; want = [d for d in T.date.astype(str).unique() if d not in ('NaT', 'nan', 'None')]; gx, gy = feat.pix(T.lon.values, T.lat.values)
    X, Y = np.meshgrid(np.arange(int(gx.min()) // S, int(gx.max()) // S + 1) * S, np.arange(int(gy.min()) // S, int(gy.max()) // S + 1) * S); A = np.c_[X.ravel(), Y.ravel()]; lo, la = F.lonlat((A[:, 0] + S / 2) * F.RES - F.R0, F.R0 - (A[:, 1] + S / 2) * F.RES); d = acquisition(lo, la).dt.strftime('%Y-%m-%d').fillna('NaT').values
    rng = np.random.default_rng(seed); order = {k: rng.permutation(np.where(d == k)[0]) for k in want}; got = {k: [] for k in want}; pos = {k: 0 for k in want}; tried = {k: 0 for k in want}; Gs = []
    for _ in range(MAXTRY):
        j = {k: order[k][pos[k]:pos[k] + BATCH] for k in want if len(got[k]) < WANT and pos[k] < len(order[k])}
        if not j: break
        ix = np.concatenate(list(j.values())); G = buildings(c, A[ix]); sh = dict(zip(ix, share(A[ix], G))); Gs.append(G)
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
