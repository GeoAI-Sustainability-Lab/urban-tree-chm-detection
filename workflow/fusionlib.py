# -*- coding: utf-8 -*-
"""Library of the fusion of CHM v2 with annual Sentinel composites.
Composites: ESA WorldCover annual composites of 2020 (v100) and 2021 (v200), 10 m: Sentinel-2 NDVI 90th, 50th and 10th percentile (uint8, NDVI = code/125 - 1, 255 = no data),
Sentinel-1 VV and VH (uint16, 0 = no data). Points take the bilinear value of the 10 m grid and the mean over a square of 30 m around the point."""
import os, sys, math, time, threading, warnings
if os.environ.get('SSL_CERT_FILE'): os.environ.setdefault('GDAL_CURL_CA_BUNDLE', os.environ['SSL_CERT_FILE'])   # certificates of this workspace
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '4'); os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '1'); os.environ.setdefault('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif')
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio, fsspec, shapely
from rasterio.windows import Window
warnings.filterwarnings('ignore'); os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
R0 = 20037508.342789244; RES = 2 * R0 / 2**25; N10 = 12000
FS = fsspec.filesystem('https', client_kwargs={'trust_env': True}); LOC = threading.local(); POOL = ThreadPoolExecutor(12)   # lives as long as the process: no file is closed in a finished thread
def ds(url):
    c = LOC.__dict__.setdefault('c', {})
    if url not in c:
        if len(c) > 24: c.pop(next(iter(c))).close()
        for a in range(4):
            try: c[url] = rasterio.open('/vsicurl/' + url); break
            except Exception as e:
                if a == 3 or '404' in str(e): raise
                time.sleep(1.5 * (a + 1))
    return c[url]
def rd(url, w, bands):
    for a in range(4):
        try: return ds(url).read(bands, window=w)
        except Exception as e:
            if '404' in str(e): raise
            LOC.__dict__.setdefault('c', {}).pop(url, None)
            if a == 3: raise
            time.sleep(1.5 * (a + 1))
nm = lambda la, lo: f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
VER = {2020: 'v100', 2021: 'v200'}
def url(kind, year, la, lo):
    n = nm(la, lo); a, b, s = {'ndvi': ('s2', 'ndvi', 'NDVI'), 's1': ('s1', 'vvvhratio', 'S1VVVHratio')}[kind]
    return f"https://esa-worldcover-{a}.s3.eu-central-1.amazonaws.com/{b}/{year}/{n[:3]}/ESA_WorldCover_10m_{year}_{VER[year]}_{n}_{s}.tif"
def block(kind, year, r0, r1, c0, c1):
    """array of the global grid of 1/12000 degree (row 0 at the equator, rows grow southwards)"""
    k = 3 if kind == 'ndvi' else 2; out = np.full((k, r1 - r0, c1 - c0), np.nan, np.float32)
    for tr in range(math.floor(r0 / N10), math.floor((r1 - 1) / N10) + 1):
        for tc in range(math.floor(c0 / N10), math.floor((c1 - 1) / N10) + 1):
            la, lo = -(tr + 1), tc; a0, a1 = max(c0, tc * N10), min(c1, (tc + 1) * N10); b0, b1 = max(r0, tr * N10), min(r1, (tr + 1) * N10)
            try: a = rd(url(kind, year, la, lo), Window(a0 - tc * N10, b0 - tr * N10, a1 - a0, b1 - b0), list(range(1, k + 1))).astype(np.float32)
            except (rasterio.errors.RasterioIOError, FileNotFoundError): continue        # no tile over open sea
            a[a == (255 if kind == 'ndvi' else 0)] = np.nan
            out[:, b0 - r0:b1 - r0, a0 - c0:a1 - c0] = a / 125 - 1 if kind == 'ndvi' else 20 * np.log10(a) - 83
    return out
def bil(A, y, x):
    """bilinear value of A (bands, rows, columns) at pixel coordinates (centre of pixel i is i + 0.5); missing cells are left out of the weights"""
    y, x = y - 0.5, x - 0.5; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; s = np.zeros((A.shape[0], len(y)), np.float32); w = np.zeros_like(s)
    for di, dj, g in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)): a = A[:, np.clip(i + di, 0, A.shape[1] - 1), np.clip(j + dj, 0, A.shape[2] - 1)]; ok = np.isfinite(a); s += np.where(ok, a, 0) * g; w += ok * g
    return np.where(w > 0.25, s / np.maximum(w, 1e-6), np.nan)
def composites(lon, lat, years=(2020, 2021), step=0.04):
    """DataFrame with p90, p50, p10, vv, vh and the 30 m means p90m, p50m, p10m, vvm, vhm for each year (suffix _20, _21)"""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float); n = len(lon); key = np.floor(lat / step).astype(int) * 100000 + np.floor(lon / step).astype(int); u, inv = np.unique(key, return_inverse=True); order = np.argsort(inv, kind='stable'); cut = np.r_[0, np.cumsum(np.bincount(inv))]
    cols = [f'{b}{m}_{str(y)[2:]}' for y in years for m in ('', 'm') for b in ('p90', 'p50', 'p10', 'vv', 'vh')]; F = {c: np.full(n, np.nan, np.float32) for c in cols}; off = np.array([-12., -6., 0., 6., 12.])
    def one(q):
        k = order[cut[q]:cut[q + 1]]; la, lo = lat[k], lon[k]; m = 4; r0, r1 = math.floor(-la.max() * N10) - m, math.ceil(-la.min() * N10) + m; c0, c1 = math.floor(lo.min() * N10) - 2 * m, math.ceil(lo.max() * N10) + 2 * m; y, x = -la * N10 - r0, lo * N10 - c0; py = N10 / 111132.; px = N10 / (111320. * np.cos(np.radians(la.mean()))); R = {}
        for yr in years:
            A = np.concatenate([block('ndvi', yr, r0, r1, c0, c1), block('s1', yr, r0, r1, c0, c1)]); p = bil(A, y, x); g = np.nanmean(np.stack([bil(A, y + a * py, x + b * px) for a in off for b in off]), 0); s = str(yr)[2:]
            for i, b in enumerate(('p90', 'p50', 'p10', 'vv', 'vh')): R[f'{b}_{s}'] = p[i]; R[f'{b}m_{s}'] = g[i]
        return k, R
    for k, R in POOL.map(one, range(len(u))):
        for c, v in R.items(): F[c][k] = v
    return pd.DataFrame(F)
def cast_shadow(M, el, az, B, H, coslat):
    """M: positions (Web Mercator, m); el, az: solar elevation and azimuth (degrees); B: building polygons (Web Mercator); H: heights (m).
    1 where the line from the position towards the sun crosses a building whose shadow reaches the position (ground level, at most 150 m)."""
    n = len(M); L = np.minimum(150.0, np.nanmax(H) / np.tan(np.radians(np.clip(el, 3, 89)))) / coslat; e = np.c_[M[:, 0] + L * np.sin(np.radians(az)), M[:, 1] + L * np.cos(np.radians(az))]; ray = shapely.linestrings(np.stack([M, e], 1)); tr = shapely.STRtree(B); out = np.zeros(n, np.int8); P = shapely.points(M)
    for a in range(0, n, 100000):
        i, j = tr.query(ray[a:a + 100000], predicate='intersects'); i = i + a
        if len(i): d = shapely.distance(P[i], shapely.intersection(ray[i], B[j])) * coslat; hit = (d * np.tan(np.radians(el[i])) <= H[j]) & (d > 0.01); np.maximum.at(out, i[hit], 1)
    return out
def merc(lon, lat): return np.c_[np.radians(lon) * 6378137.0, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0]
def lonlat(x, y): return np.degrees(np.asarray(x) / 6378137.0), np.degrees(2 * np.arctan(np.exp(np.asarray(y) / 6378137.0)) - np.pi / 2)
