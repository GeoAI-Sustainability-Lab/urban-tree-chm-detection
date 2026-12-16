# -*- coding: utf-8 -*-
"""Stage 10: independent re-implementations of main results.
(a) city omission rates recomputed in DuckDB SQL directly from the CSV tables (different engine and code path) vs S1.city
(b) sunward / anti-solar ORs for Taipei and Dublin by hand-written Newton-Raphson logistic regression with a numpy
    cluster sandwich (CR0 with the small-sample factor G/(G-1)(N-1)/(N-K)) vs statsmodels in S2.shadow
(c) Dublin March-versus-July block OR (all trees and within 500 m) by the same hand-written routine vs S3.contrasts
(d) CHM v2 values re-read from the public cloud-optimised GeoTIFFs by windowed HTTPS reads (rasterio /vsicurl/) for a random
    sample of 300 trees in Dublin and in Taipei (seed 20261020), 5x5-pixel maximum, vs the stored per-tree values."""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import duckdb

SEED = 20261020
log('stage 10  cross-checks')
F = {}
for f in ['verify_01_omission', 'verify_02_shadow', 'verify_03_blocks']:
    F.update(json.load(open(os.path.join(MS, 'outputs', 'facts', f + '.json')))['facts'])
# (a)
con = duckdb.connect(); dif = {}
# v21: the same non-tree exclusion written independently in SQL (labels compared after removing quotes, blanks and case)
NT = "lower(trim(replace(replace(CAST({col} AS VARCHAR), '''', ''), '\"', ''))) NOT IN (" + ', '.join("'" + x + "'" for x in NONTREE_LABELS) + ')'
for c in CITIES:
    if c not in F['S1.city']['value']: continue
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{table_path(c)}', sample_size=-1)").fetchall()]
    if c == 'taipei':
        q = f"SELECT avg(CASE WHEN n.v2_max5 < 2 THEN 1 ELSE 0 END) a, avg(CASE WHEN t.TreeHeight >= 12 THEN (CASE WHEN n.v2_max5 < 2 THEN 1 ELSE 0 END) END) b, count(*) n FROM read_csv_auto('{table_path(c)}') t JOIN read_csv_auto('{TAIPEI_CHM}') n ON t.TreeID = n.src_id WHERE t.TreeHeight BETWEEN 1 AND 40 AND n.v1_max5 IS NOT NULL AND n.v2_max5 IS NOT NULL AND (t.TreeType IS NULL OR {NT.format(col='t.TreeType')})"
    else:
        q = f"SELECT avg(CASE WHEN v2_max5 < 2 THEN 1 ELSE 0 END) a, avg(CASE WHEN height_m >= 12 THEN (CASE WHEN v2_max5 < 2 THEN 1 ELSE 0 END) END) b, count(*) n FROM read_csv_auto('{table_path(c)}', sample_size=-1) WHERE height_m BETWEEN 1 AND 40 AND v1_max5 IS NOT NULL AND v2_max5 IS NOT NULL" + (f" AND (species IS NULL OR {NT.format(col='species')})" if 'species' in cols else '')
    a, b, n = con.execute(q).fetchone(); s = F['S1.city']['value'][c]
    dif[c] = dict(n_sql=int(n), n_main=s['n'], om_v2_sql=float(a), om_v2_main=s['om_v2'], ge12_sql=float(b), ge12_main=s['om_v2_ge12'])
mx = max(max(abs(d['om_v2_sql'] - d['om_v2_main']), abs(d['ge12_sql'] - (d['ge12_main'] or d['ge12_sql']))) for d in dif.values())
fact('S10.omission_sql', dict(per_city=dif, max_abs_diff=float(mx), n_equal=all(d['n_sql'] == d['n_main'] for d in dif.values())),
     'city omission recomputed with DuckDB SQL from the CSV tables; max_abs_diff over cities and both statistics', 'canyon tables', 'A')
log(f'(a) SQL max diff {mx:.2e}')
# (b, c) hand-written logistic regression with cluster sandwich
def nr_logit(X, y, g):
    keep = [0] + [j for j in range(1, X.shape[1]) if X[:, j].std() > 0]
    assert keep[:3] == [0, 1, 2], 'focal columns must vary'
    X = X[:, keep]
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        H = X.T @ (X * W[:, None]); step = np.linalg.lstsq(H, X.T @ (y - p), rcond=None)[0]; b += step
        if np.max(np.abs(step)) < 1e-10: break
    p = 1 / (1 + np.exp(-X @ b)); Hinv = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
    S = X * (y - p)[:, None]; G = pd.Series(range(len(y))).groupby(g).apply(lambda i: S[i.values].sum(0))
    M = np.stack(G.values); meat = M.T @ M; Gn, N, K = len(M), len(y), X.shape[1]
    V = Hinv @ meat @ Hinv * Gn / (Gn - 1) * (N - 1) / (N - K)
    return b, np.sqrt(np.diag(V))
cc = {}
for c in ['taipei', 'dublin']:
    T = load(c)
    X = np.c_[np.ones(len(T)), T.logH, T.shaded, T.shaded_anti, T.hw, T.lbd]
    b, se = nr_logit(X, T.miss2.values.astype(float), T.cell250.values)
    s = F['S2.shadow']['value'][c]['v2']
    cc[c] = dict(OR=float(np.exp(b[2])), lo=float(np.exp(b[2] - 1.959964 * se[2])), hi=float(np.exp(b[2] + 1.959964 * se[2])), OR_anti=float(np.exp(b[3])),
                 main=dict(OR=s['OR'], lo=s['lo'], hi=s['hi'], OR_anti=s['OR_anti']))
    log(f"(b) {c}: NR {cc[c]['OR']:.4f} ({cc[c]['lo']:.4f}-{cc[c]['hi']:.4f}) vs statsmodels {s['OR']:.4f} ({s['lo']:.4f}-{s['hi']:.4f})")
fact('S10.shadow_nr', cc, 'sunward-flag OR re-estimated by hand-written Newton-Raphson logistic regression with numpy cluster sandwich (clusters = 250-m cells, small-sample factor as in statsmodels); main = S2.shadow', 'canyon tables', 'A')
T = load('dublin'); T = T[T.blk.isin(['2019-03', '2019-07'])].copy(); T['t'] = (T.blk == '2019-03').astype(int)
sp = T.species.astype(str); top = sp.value_counts().index[:20]; T['sp'] = np.where(sp.isin(top), sp, 'other')
from scipy.spatial import cKDTree
A_ = T[T.t == 1]; B_ = T[T.t == 0]
dA, _ = cKDTree(B_[['x', 'y']].values).query(A_[['x', 'y']].values); dB, _ = cKDTree(A_[['x', 'y']].values).query(B_[['x', 'y']].values)
T.loc[A_.index, 'ds'] = dA; T.loc[B_.index, 'ds'] = dB
dub = {}
for bw in ['all', 500]:
    S = T if bw == 'all' else T[T.ds <= bw]
    Dm = pd.get_dummies(S.sp, drop_first=True, dtype=float)
    X = np.c_[np.ones(len(S)), S.logH, S.t, S.shaded, S.hw, S.lbd, Dm.values]
    b, se = nr_logit(X, S.miss2.values.astype(float), S.cell250.values)
    m = F['S3.contrasts']['value']['dublin|2019-03'][str(bw)]
    dub[str(bw)] = dict(OR=float(np.exp(b[2])), lo=float(np.exp(b[2] - 1.959964 * se[2])), hi=float(np.exp(b[2] + 1.959964 * se[2])), main=dict(OR=m['OR'], lo=m['lo'], hi=m['hi']))
    log(f"(c) Dublin {bw}: NR {dub[str(bw)]['OR']:.3f} vs {m['OR']:.3f}")
fact('S10.dublin_nr', dub, 'Dublin 2019-03 vs 2019-07 block OR re-estimated by the hand-written routine; main = S3.contrasts', 'cities/dublin_canyon.csv', 'A')
# (d) CHM re-read
import rasterio
from rasterio.windows import Window
BASE = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'
def quadkey(lon, lat, z):
    n = 2 ** z; x = int((lon + 180) / 360 * n); y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
    q = ''
    for i in range(z, 0, -1):
        d = 0; m = 1 << (i - 1)
        if x & m: d += 1
        if y & m: d += 2
        q += str(d)
    return q
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'; os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.tif'
from pyproj import Transformer
tr = Transformer.from_crs(4326, 3857, always_xy=True)
rr = np.random.default_rng(SEED); chk = {}
for c in ['dublin', 'taipei']:
    T = load(c); S = T.iloc[rr.choice(len(T), 300, replace=False)].copy()
    S['q'] = [quadkey(lo, la, 10) for lo, la in zip(S.lon, S.lat)]; X, Y = tr.transform(S.lon.values, S.lat.values); S['X'] = X; S['Y'] = Y
    got = []
    for q, g in S.groupby('q'):
        with rasterio.open(f'/vsicurl/{BASE}/{q}.tif') as src:
            for _, r in g.iterrows():
                row, col = src.index(r.X, r.Y)
                a = src.read(1, window=Window(col - 2, row - 2, 5, 5), boundless=True, fill_value=0)
                got.append((r.name, float(a.max()), r.v2))
    G = pd.DataFrame(got, columns=['i', 'reread', 'stored'])
    chk[c] = dict(n=int(len(G)), identical=int((np.abs(G.reread - G.stored) < 1e-6).sum()), max_abs_diff=float((G.reread - G.stored).abs().max()),
                  omission_agreement=float(((G.reread < 2) == (G.stored < 2)).mean()))
    log(f"(d) {c}: identical {chk[c]['identical']}/{chk[c]['n']} max diff {chk[c]['max_abs_diff']}")
fact('S10.chm_reread', chk, 'CHM v2 5x5-pixel maximum re-read from the public COG tiles (z10 quadkeys) by windowed HTTPS reads for 300 random trees per city (seed 20261020), compared with the stored values', 'dataforgood-fb-data S3', 'A')
save()
