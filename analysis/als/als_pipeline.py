"""Multi-city ALS per-tree sampling for the CHM street-tree study.

For each inventory tree, the maximum normalised ALS height (nDSM, or IGN MNH) is taken
inside 6 x 6 m and 10 x 10 m windows centred on the inventory point, following the
Los Angeles County 3DEP analysis (S6.lidar). Tiles are downloaded one by one, sampled,
hashed (SHA-256) and deleted; a manifest keeps URL, size, hash and acquisition dates.

usage: python3 -I als_pipeline.py <city> [<city> ...]
cities: wellington christchurch camden amsterdam bordeaux paris lyon
"""
import sys, os, json, time, hashlib, math, zipfile, io, glob, traceback
import concurrent.futures as cf
import numpy as np, pandas as pd
import requests, rasterio
from rasterio.windows import Window
from pyproj import Transformer

CITIES_DIR = "project/results/cities"
DATA = "data_root/als_data"
OUT = "data_root/als_out"
UA = {"User-Agent": "als-sampling/1.0 (research; open data)"}
WINS = (6.0, 10.0)                       # window side lengths (m)

S = requests.Session(); S.headers.update(UA)


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{OUT}/pipeline.log", "a") as f:
        f.write(msg + "\n")


def get(url, path=None, tries=5, timeout=300, stream=False):
    for k in range(tries):
        try:
            r = S.get(url, timeout=timeout, stream=bool(path))
            if r.status_code == 200:
                if path:
                    tmp = path + ".part"
                    h = hashlib.sha256(); n = 0
                    with open(tmp, "wb") as f:
                        for ch in r.iter_content(1 << 20):
                            f.write(ch); h.update(ch); n += len(ch)
                    os.replace(tmp, path)
                    return n, h.hexdigest()
                return r
            log("HTTP", r.status_code, url[:150])
        except Exception as e:
            log("ERR", type(e).__name__, str(e)[:120], url[:120])
        time.sleep(5 * (k + 1))
    raise RuntimeError("download failed: " + url)


def load_trees(city):
    fn = f"{CITIES_DIR}/{city}_canyon.csv.gz"
    T = pd.read_csv(fn, usecols=lambda c: c in {"lon", "lat", "height_m", "is_street", "species",
                                                "v1_max5", "v2_max5", "v1_acq", "v2_acq", "bld_dist", "source_id", "src_id"})
    T = T.reset_index().rename(columns={"index": "tree_idx"})
    T = T[np.isfinite(T.lon) & np.isfinite(T.lat)].copy()
    return T


class Acc:
    """per-tree running maxima over tiles (max is decomposable over tile pieces)."""
    def __init__(self, n):
        self.m = {w: np.full(n, -np.inf) for w in WINS}
        self.cnt = {w: np.zeros(n, np.int32) for w in WINS}
        self.tile = np.full(n, "", dtype=object)

    def update(self, idx, w, vals, cnts, tile):
        better = vals > self.m[w][idx]
        self.m[w][idx] = np.where(better, vals, self.m[w][idx])
        self.cnt[w][idx] += cnts
        if w == WINS[0]:
            t = self.tile[idx]
            self.tile[idx] = np.where(t == "", tile, t)


def sample_arrays(acc, X, Y, transform, shape, get_h, tile):
    """X,Y tree coords in raster CRS; get_h(r0,r1,c0,c1) -> 2-D height array (nan = invalid)."""
    inv = ~transform
    res = transform.a
    H, W = shape
    cols, rows = inv * (X, Y)            # fractional pixel coords
    for w in WINS:
        half = w / 2.0 / res
        c0 = np.floor(cols - half).astype(np.int64); c1 = np.ceil(cols + half).astype(np.int64)
        r0 = np.floor(rows - half).astype(np.int64); r1 = np.ceil(rows + half).astype(np.int64)
        inside = (c1 > 0) & (r1 > 0) & (c0 < W) & (r0 < H)
        idx = np.nonzero(inside)[0]
        vals = np.full(len(idx), -np.inf); cnts = np.zeros(len(idx), np.int32)
        for j, i in enumerate(idx):
            a = get_h(max(r0[i], 0), min(r1[i], H), max(c0[i], 0), min(c1[i], W))
            ok = np.isfinite(a)
            if ok.any():
                vals[j] = a[ok].max(); cnts[j] = int(ok.sum())
        acc.update(idx_global[idx], w, vals, cnts, tile)  # noqa: F821 (set per call)


def run_tiles(city, T, crs, tiles, opener, workers=3):
    """tiles: list of dict(id, urls{key:url}, bounds(xmin,ymin,xmax,ymax), meta)."""
    global idx_global
    man_fn = f"{OUT}/{city}_manifest.jsonl"
    done = set()
    if os.path.exists(man_fn):
        for line in open(man_fn):
            done.add(json.loads(line)["id"])
    part_fn = f"{OUT}/{city}_parts.csv"
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    X, Y = tr.transform(T.lon.values, T.lat.values)
    T = T.assign(X=X, Y=Y)
    todo = [t for t in tiles if t["id"] not in done]
    log(city, "tiles total", len(tiles), "todo", len(todo))

    def fetch(t):
        paths = {}
        info = {}
        for k, u in t["urls"].items():
            p = f"{DATA}/{city}_{t['id']}_{k}" + (".zip" if u.endswith(".zip") or "/tiles/collections/" in u else ".tif")
            n, h = get(u, p)
            paths[k] = p; info[k] = {"url": u, "bytes": n, "sha256": h}
        return t, paths, info

    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, t) for t in todo]
        for fu in cf.as_completed(futs):
            try:
                t, paths, info = fu.result()
            except Exception as e:
                log(city, "FETCH FAIL", e); continue
            try:
                xmin, ymin, xmax, ymax = t["bounds"]
                sel = (T.X > xmin - 6) & (T.X < xmax + 6) & (T.Y > ymin - 6) & (T.Y < ymax + 6)
                sub = T[sel]
                if len(sub):
                    acc = Acc(len(sub))
                    idx_global = np.arange(len(sub))
                    opener(acc, sub.X.values, sub.Y.values, paths, t["id"])
                    rows = pd.DataFrame({"tree_idx": sub.tree_idx.values, "tile": t["id"],
                                         **{f"max{int(w)}": acc.m[w] for w in WINS},
                                         **{f"n{int(w)}": acc.cnt[w] for w in WINS}})
                    rows = rows[np.isfinite(rows[f"max{int(WINS[0])}"]) | np.isfinite(rows[f"max{int(WINS[1])}"])]
                    rows.to_csv(part_fn, mode="a", header=not os.path.exists(part_fn), index=False)
                rec = {"id": t["id"], "files": info, "n_trees_near": int(sel.sum()), **t.get("meta", {})}
                with open(man_fn, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(city, t["id"], "trees", int(sel.sum()))
            except Exception as e:
                log(city, "PROC FAIL", t["id"], e); traceback.print_exc()
            finally:
                for p in paths.values():
                    try: os.remove(p)
                    except OSError: pass


# ---------------- openers ----------------
def open_single(key, scale_nodata=None):
    def op(acc, X, Y, paths, tid):
        with rasterio.open(paths[key]) as s:
            a = s.read(1).astype("float32")
            nd = s.nodata
            if nd is not None: a[a == nd] = np.nan
            a[a < -50] = np.nan
            sample_arrays(acc, X, Y, s.transform, a.shape, lambda r0, r1, c0, c1: a[r0:r1, c0:c1], tid)
    return op


def open_diff(kdsm, kdtm, inner=None):
    def rd(path):
        if path.endswith(".zip"):
            z = zipfile.ZipFile(path)
            names = [n for n in z.namelist() if n.lower().endswith(".tif")]
            return rasterio.open("zip://" + path + "!" + names[0])
        return rasterio.open(path)

    def op(acc, X, Y, paths, tid):
        with rd(paths[kdsm]) as s1, rd(paths[kdtm]) as s2:
            a = s1.read(1).astype("float32"); b = s2.read(1).astype("float32")
            if s1.nodata is not None: a[a == s1.nodata] = np.nan
            if s2.nodata is not None: b[b == s2.nodata] = np.nan
            a[a < -100] = np.nan; b[b < -100] = np.nan
            if a.shape != b.shape or s1.transform != s2.transform:
                raise RuntimeError(f"grid mismatch {a.shape} {b.shape}")
            h = a - b
            sample_arrays(acc, X, Y, s1.transform, h.shape, lambda r0, r1, c0, c1: h[r0:r1, c0:c1], tid)
    return op


# ---------------- tile catalogues ----------------
def tiles_ign(T):
    tr = Transformer.from_crs(4326, 2154, always_xy=True)
    X, Y = tr.transform(T.lon.values, T.lat.values)
    need = set(zip(np.floor((X - 6) / 1000).astype(int), np.ceil((Y - 6) / 1000).astype(int))) | \
        set(zip(np.floor((X + 6) / 1000).astype(int), np.ceil((Y + 6) / 1000).astype(int))) | \
        set(zip(np.floor(X / 1000).astype(int), np.ceil(Y / 1000).astype(int)))
    lo0, lo1, la0, la1 = T.lon.min(), T.lon.max(), T.lat.min(), T.lat.max()
    feats = []; start = 0
    while True:
        u = ("https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=IGNF_LIDAR-HD_METADONNEE:metadata"
             f"&COUNT=1000&STARTINDEX={start}&OUTPUTFORMAT=application/json&BBOX={la0-0.01},{lo0-0.01},{la1+0.01},{lo1+0.01},urn:ogc:def:crs:EPSG::4326")
        d = get(u).json(); f = d.get("features", []); feats += f
        if len(f) < 1000: break
        start += 1000
    tiles = []
    for f in feats:
        p = f["properties"]; xk, yk = [int(v) for v in p["coordonnees_nw"].split("-")]
        if (xk, yk) not in need or not p.get("url_mnh"): continue
        tiles.append({"id": f"{xk:04d}_{yk:04d}", "urls": {"mnh": p["url_mnh"]},
                      "bounds": (xk * 1000, (yk - 1) * 1000, (xk + 1) * 1000, yk * 1000),
                      "meta": {"acq_start": p["date_debut_acquisition"], "acq_end": p["date_fin_acquisition"],
                               "mission": p["code_mission"], "edition": p["date_edition"], "sensor": p["capteur"]}})
    uniq = {t["id"]: t for t in tiles}
    return list(uniq.values())


def tiles_ahn(T):
    idx = json.load(open(f"{DATA}/ahn_dsm_index.json"))
    tr = Transformer.from_crs(4326, 28992, always_xy=True)
    X, Y = tr.transform(T.lon.values, T.lat.values)
    tiles = []
    for f in idx["features"]:
        xs = [c[0] for c in f["geometry"]["coordinates"][0]]; ys = [c[1] for c in f["geometry"]["coordinates"][0]]
        b = (min(xs), min(ys), max(xs), max(ys))
        n = int(((X > b[0] - 6) & (X < b[2] + 6) & (Y > b[1] - 6) & (Y < b[3] + 6)).sum())
        if n == 0: continue
        kb = f["properties"]["kaartbladNr"][2:]
        tiles.append({"id": kb, "bounds": b,
                      "urls": {"dsm": f"https://service.pdok.nl/rws/ahn/atom/downloads/dsm_05m/R_{kb}.tif",
                               "dtm": f"https://service.pdok.nl/rws/ahn/atom/downloads/dtm_05m/M_{kb}.tif"},
                      "meta": {"product": "AHN4 0.5 m DSM/DTM (PDOK)"}})
    return tiles


def tiles_linz(T, base):
    tiles = []
    coll = get(f"https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}/dsm_1m/2193/collection.json").json()
    tr = Transformer.from_crs(4326, 2193, always_xy=True)
    X, Y = tr.transform(T.lon.values, T.lat.values)
    items = [l["href"] for l in coll["links"] if l.get("rel") == "item"]

    def item(h):
        nm = h.split("/")[-1]
        return nm, get(f"https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}/dsm_1m/2193/{nm}").json()
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(item, items))
    for nm, it in res:
        bb = it["bbox"]  # lon/lat
        bx, by = tr.transform([bb[0], bb[2]], [bb[1], bb[3]])
        b = (min(bx), min(by), max(bx), max(by))
        n = int(((X > b[0] - 6) & (X < b[2] + 6) & (Y > b[1] - 6) & (Y < b[3] + 6)).sum())
        if n == 0: continue
        tid = nm.replace(".json", "")
        tiles.append({"id": tid, "bounds": b,
                      "urls": {"dsm": f"https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}/dsm_1m/2193/{tid}.tiff",
                               "dem": f"https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}/dem_1m/2193/{tid}.tiff"},
                      "meta": {"collection": coll.get("title"), "interval": coll["extent"]["temporal"]["interval"],
                               "license": coll.get("license")}})
    return tiles


def tiles_ea(T, year):
    lo0, lo1, la0, la1 = T.lon.min() - 0.002, T.lon.max() + 0.002, T.lat.min() - 0.002, T.lat.max() + 0.002
    aoi = {"type": "Polygon", "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]]}
    r = S.post("https://environment.data.gov.uk/backend/catalog/api/tiles/collections/survey/search",
               data=json.dumps(aoi), headers={"Content-Type": "application/geo+json"}, timeout=120)
    res = r.json()["results"]
    by = {}
    for x in res:
        if x["year"]["id"] != str(year) or x["resolution"]["id"] != "1": continue
        pid = x["product"]["id"]
        if pid not in ("national_lidar_programme_first_return_dsm", "national_lidar_programme_dtm", "national_lidar_programme_vom"): continue
        by.setdefault(x["tile"]["id"], {})[pid.replace("national_lidar_programme_", "")] = x["uri"]
    tiles = []
    for tid, u in by.items():
        e = int(tid[2:4]) * 1000 + {"S": 0, "T": 100000}.get("", 0)
        # OS grid letters TQ -> 500000 E, 100000 N offsets
        E0 = 500000 + int(tid[2:4]) * 1000; N0 = 100000 + int(tid[4:6]) * 1000
        if {"first_return_dsm", "dtm"} <= set(u):
            tiles.append({"id": f"{tid}_{year}", "bounds": (E0, N0, E0 + 5000, N0 + 5000),
                          "urls": {"fzdsm": u["first_return_dsm"], "dtm": u["dtm"]},
                          "meta": {"product": f"EA National LIDAR Programme {year} 1 m", "vom_uri": u.get("vom")}})
    return tiles


def main(cities):
    for city in cities:
        T = load_trees(city)
        log(city, "trees", len(T))
        if city in ("paris", "lyon", "bordeaux"):
            tiles = tiles_ign(T); run_tiles(city, T, 2154, tiles, open_single("mnh"), workers=6)
        elif city == "amsterdam":
            tiles = tiles_ahn(T); run_tiles(city, T, 28992, tiles, open_diff("dsm", "dtm"), workers=2)
        elif city == "wellington":
            tiles = tiles_linz(T, "wellington/wellington-city_2019-2020"); run_tiles(city, T, 2193, tiles, open_diff("dsm", "dem"))
        elif city == "christchurch":
            tiles = tiles_linz(T, "canterbury/christchurch-and-ashley-river_2018-2019"); run_tiles(city, T, 2193, tiles, open_diff("dsm", "dem"))
        elif city.startswith("camden"):
            for yr in (2018, 2020):
                tiles = tiles_ea(T, yr); run_tiles(f"camden{yr}", T, 27700, tiles, open_diff("fzdsm", "dtm"))
        log(city, "DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
