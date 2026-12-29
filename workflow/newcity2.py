# -*- coding: utf-8 -*-
"""Stage 2 of a new city: kerbside positions in the 64 windows (same rule and code as in the study cities), acquisition date of the CHM image, inputs of the fusion, building shadow, ALS height."""
import os, sys, math, time, pickle, json, numpy as np, pandas as pd, shapely, requests
sys.path[:0] = ['workflow', 'workflow']
CS = 'work'; N = f'{CS}/fusion/new'
import fusionlib as F, feat
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from solarpos import solar_position
from rasterio.features import rasterize
from rasterio.transform import from_origin
RES, R0 = F.RES, F.R0
def positions(d, O, streets, lat, seed=5, nneg=120):
    """fusion.positions of the trial without the raster part: trees of 1 to 40 m within 40 m of a street, and points moved along the street of a tree at its distance and side, at least 12 m from every inventoried tree"""
    g = RES * np.cos(np.radians(lat)); M = F.merc(d.lon.values, d.lat.values); gx, gy = (M[:, 0] + R0) / RES, (R0 - M[:, 1]) / RES; K = cKDTree(np.c_[gx, gy]); G = shapely.transform(shapely.from_wkb(streets), lambda q: F.merc(q[:, 0], q[:, 1])); tr = shapely.STRtree(G); rng = np.random.default_rng(seed); h = d.h.fillna(-1).values; R = []
    for i in range(len(O)):
        c0, r0 = int(O[i][0]), int(O[i][1]); k = np.where((gx >= c0 + 6) & (gx < c0 + 250) & (gy >= r0 + 6) & (gy < r0 + 250))[0]
        if not len(k): continue
        near = tr.query_nearest(shapely.points(M[k]), max_distance=40 / np.cos(np.radians(lat)), all_matches=False); ti, si = near[0], near[1]
        if not len(ti): continue
        T = np.c_[gx[k[ti]] - c0, gy[k[ti]] - r0, h[k[ti]], np.ones(len(ti))]; j = rng.integers(0, len(ti), nneg * 4); L = G[si[j]]; P0 = shapely.points(M[k[ti[j]]]); ln = shapely.length(L); s0 = shapely.line_locate_point(L, P0); s = np.clip(s0 + rng.uniform(-150, 150, len(j)) / np.cos(np.radians(lat)), 0, ln)
        a, b = shapely.get_coordinates(shapely.line_interpolate_point(L, np.maximum(s0 - 1, 0))), shapely.get_coordinates(shapely.line_interpolate_point(L, np.minimum(s0 + 1, ln))); q = shapely.get_coordinates(shapely.line_interpolate_point(L, s0)); v = M[k[ti[j]]] - q; t = b - a; side = np.sign(t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0]); off = np.hypot(v[:, 0], v[:, 1])
        a, b = shapely.get_coordinates(shapely.line_interpolate_point(L, np.maximum(s - 1, 0))), shapely.get_coordinates(shapely.line_interpolate_point(L, np.minimum(s + 1, ln))); q = shapely.get_coordinates(shapely.line_interpolate_point(L, s)); t = b - a; nn = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]; C = q + nn * (side * off)[:, None]; x, y = (C[:, 0] + R0) / RES, (R0 - C[:, 1]) / RES
        ok = (x >= c0 + 6) & (x < c0 + 250) & (y >= r0 + 6) & (y < r0 + 250) & ~np.isfinite(K.query(np.c_[x, y], distance_upper_bound=12 / g)[0]); x, y = x[ok][:nneg], y[ok][:nneg]; P = np.r_[T, np.c_[x - c0, y - r0, np.zeros(len(x)), np.zeros(len(x))]]; R.append(pd.DataFrame(dict(tree=P[:, 3], h=P[:, 2], px=P[:, 0], py=P[:, 1], w=i)))
    D = pd.concat(R, ignore_index=True); D = D[(D.tree == 0) | (D.h >= 1)].reset_index(drop=True); D['lon'], D['lat'] = F.lonlat((O[D.w.values, 0] + D.px.values) * RES - R0, R0 - (O[D.w.values, 1] + D.py.values) * RES); return D
def acquisition(lon, lat):
    """date of the image behind CHM v2 from the released metadata polygons"""
    gx, gy = feat.pix(lon, lat); tx, ty = (gx // feat.NT).astype(int), (gy // feat.NT).astype(int); out = np.full(len(lon), None, object); P = shapely.points(lon, lat); S = requests.Session()
    for a, b in sorted(set(zip(tx, ty))):
        for k in range(4):
            r = S.get(f"{feat.V2.rsplit('/', 1)[0]}/metadata/{feat.quadkey(a, b, feat.Z)}.geojson", timeout=120)
            if r.status_code == 200: break
            time.sleep(2)
        if r.status_code != 200: continue
        J = r.json(); G = shapely.from_geojson([json.dumps(f['geometry']) for f in J['features']]); D = [f['properties'].get('acq_date') or f['properties'].get('ACQ_DATE') or next((v for q, v in f['properties'].items() if 'date' in q.lower()), None) for f in J['features']]
        q = np.where((tx == a) & (ty == b))[0]; c = J.get('crs', {}).get('properties', {}).get('name', ''); PP = shapely.transform(P[q], lambda z: F.merc(z[:, 0], z[:, 1])) if '3857' in str(c) else P[q]; i, j = shapely.STRtree(G).query(PP, predicate='intersects')
        for u, v in zip(i, j):
            if out[q[u]] is None or str(D[v]) > str(out[q[u]]): out[q[u]] = D[v]
    return pd.to_datetime(pd.Series(out), errors='coerce')
def disk(r): k = int(np.ceil(r)); y, x = np.mgrid[-k:k + 1, -k:k + 1]; return x * x + y * y <= r * r
def als_at(D, O, c, G, folder):
    """largest ALS height outside buildings (1 m margin) within 2.5 m and 4 m"""
    tr = shapely.STRtree(G); lat = D.lat.median(); g = RES / 2 * np.cos(np.radians(lat)); A25, A4 = np.full(len(D), np.nan), np.full(len(D), np.nan); B = None
    for i in np.unique(D.w):
        p = f'{folder}/{c}_{i:02d}.npy'
        if not os.path.exists(p): continue
        A = np.load(p).astype(np.float32); T = from_origin(O[i, 0] * RES - R0, R0 - O[i, 1] * RES, RES / 2, RES / 2); k = tr.query(shapely.box(T.c, T.f - 256 * RES, T.c + 256 * RES, T.f)); m = rasterize([(z, 1) for z in shapely.buffer(G[k], 1.0 / np.cos(np.radians(lat)))], out_shape=A.shape, transform=T, fill=0, dtype='uint8').astype(bool) if len(k) else np.zeros(A.shape, bool); V = np.where(m, 0, np.nan_to_num(np.where((A > -5) & (A < 80), A, np.nan))); q = np.where(D.w.values == i)[0]; X, Y = (D.px.values[q] * 2).astype(int).clip(0, 511), (D.py.values[q] * 2).astype(int).clip(0, 511); ok = np.isfinite(A[Y, X]); A25[q] = np.where(ok, ndi.maximum_filter(V, footprint=disk(2.5 / g))[Y, X], np.nan); A4[q] = np.where(ok, ndi.maximum_filter(V, footprint=disk(4 / g))[Y, X], np.nan)
    return A25, A4
def city(c):
    t = time.time(); Z = pickle.load(open(f'{N}/s1_{c}.pkl', 'rb')); O = Z['origin']; d = Z['trees']; lat = float(d.lat.median()); D = positions(d, O, Z['streets'], lat); G = shapely.transform(shapely.from_wkb(Z['bld']), lambda a: F.merc(a[:, 0], a[:, 1])); tr = shapely.STRtree(G); lon, la = D.lon.values, D.lat.values; g = feat.ground(la)
    M = feat.map_features(lon, la, g); B = feat.building_share(lon, la, g, lambda bx: G[tr.query(bx)]); A = feat.annual(lon, la); D = pd.concat([D, M, B, A], axis=1); D['acq'] = acquisition(lon, la); a4 = als_at(D, O, c, G, N); D['als25'], D['als4'] = a4
    import pyproj; e = (32600 if lat >= 0 else 32700) + int((lon.mean() + 180) // 6) + 1; q = pyproj.Transformer.from_crs(4326, e, always_xy=True); GU = shapely.transform(shapely.from_wkb(Z['bld']), lambda a: np.c_[q.transform(a[:, 0], a[:, 1])]); PU = np.c_[q.transform(lon, la)]; H = np.where(np.isfinite(Z['height']), Z['height'], Z['floors'] * 3.2); has = np.isfinite(H); med = float(np.median(H[has])) if has.sum() > 20 else 8.0; cen = shapely.get_coordinates(shapely.centroid(GU))
    if has.sum() > 50 and (~has).any(): nb = cKDTree(cen[has]).query_ball_point(cen[~has], 150.0); H[~has] = [np.median(H[has][i]) if len(i) >= 3 else med for i in nb]
    H = np.clip(np.where(np.isfinite(H), H, med), 2, 300); k = shapely.area(GU) >= 20; el, az = solar_position(D.acq.dt.dayofyear.fillna(183).values, la, np.full(len(D), 10.5)); D['el'], D['az'] = el, az; D['shadow'] = F.cast_shadow(PU, el, az, GU[k], H[k], 1.0); D['city'] = c; D.to_pickle(f'{N}/pos_{c}.pkl')
    return f"{c}: {int(((D.tree == 1) & (D.h >= 8)).sum())} trees >= 8 m, {int(((D.tree == 1) & (D.h < 8)).sum())} smaller, {int((D.tree == 0).sum())} empty; dates {D.acq.isna().mean():.2f} missing, {D.acq.dt.strftime('%Y-%m').value_counts().head(3).to_dict()}; no data {D.nodata.mean():.3f}; composites missing {D.p90.isna().mean():.3f}; ALS {np.isfinite(D.als4).mean():.2f}, trees with ALS {(D.als25[(D.tree == 1) & (D.h >= 8) & D.als25.notna()] >= 2).mean():.2f}, empty with ALS {(D.als4[(D.tree == 0) & D.als4.notna()] >= 2).mean():.2f}; {time.time() - t:.0f} s"
if __name__ == '__main__': print(city(sys.argv[1]), flush=True); sys.stdout.flush(); os._exit(0)
