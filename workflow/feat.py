# -*- coding: utf-8 -*-
"""All inputs of the fusion at any set of positions, from the published files: CHM v2 (largest height within 5 and 9 pixels, canopy share in squares of 10 and 30 m), building share (squares of 12 and 30 m),
annual composites of 2021. Positions are given in degrees; pixels are those of the CHM grid (2^25 pixels around the globe)."""
import math, numpy as np, pandas as pd, shapely
import fusionlib as F
from rasterio.windows import Window
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage as ndi
V2 = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'; NT = 32768; Z = 10; BLK = 1024; MAR = 26
def quadkey(tx, ty, z): return ''.join(str((1 if tx & (1 << (i - 1)) else 0) + (2 if ty & (1 << (i - 1)) else 0)) for i in range(z, 0, -1))
def chm(c0, r0, w, h):
    out = np.zeros((h, w), np.uint8); nod = np.zeros((h, w), bool)
    for ty in range(r0 // NT, (r0 + h - 1) // NT + 1):
        for tx in range(c0 // NT, (c0 + w - 1) // NT + 1):
            a0, a1, b0, b1 = max(c0, tx * NT), min(c0 + w, (tx + 1) * NT), max(r0, ty * NT), min(r0 + h, (ty + 1) * NT)
            try: a = F.rd(f'{V2}/{quadkey(tx, ty, Z)}.tif', Window(a0 - tx * NT, b0 - ty * NT, a1 - a0, b1 - b0), 1)
            except Exception as e:
                if '404' in str(e): nod[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = True; continue
                raise
            bad = ~np.isfinite(a) | (a > 250); nod[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = bad; out[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = np.where(bad, 0, a)
    return out, nod
def pix(lon, lat): M = F.merc(np.asarray(lon, float), np.asarray(lat, float)); return (M[:, 0] + F.R0) / F.RES, (F.R0 - M[:, 1]) / F.RES
def blocks(gx, gy):
    k = (np.floor(gy).astype(np.int64) // BLK) * 10**7 + np.floor(gx).astype(np.int64) // BLK; u, inv = np.unique(k, return_inverse=True); o = np.argsort(inv, kind='stable'); c = np.r_[0, np.cumsum(np.bincount(inv))]; return [(int(q % 10**7) * BLK, int(q // 10**7) * BLK, o[c[i]:c[i + 1]]) for i, q in enumerate(u)]
def odd(m, g): return max(3, int(round(m / g)))
def map_features(lon, lat, g):
    """g: ground size of a pixel (m)"""
    gx, gy = pix(lon, lat); n = len(gx); R = {k: np.zeros(n, np.float32) for k in ('m5', 'm9', 'c10', 'c30', 'nodata')}
    def one(b):
        c0, r0, k = b; v, nd = chm(c0 - MAR, r0 - MAR, BLK + 2 * MAR, BLK + 2 * MAR); X, Y = np.floor(gx[k]).astype(int) - c0 + MAR, np.floor(gy[k]).astype(int) - r0 + MAR; t = (v >= 2).astype(np.float32); return k, dict(m5=ndi.maximum_filter(v, 5)[Y, X], m9=ndi.maximum_filter(v, 9)[Y, X], c10=ndi.uniform_filter(t, odd(10, g))[Y, X], c30=ndi.uniform_filter(t, odd(30, g))[Y, X], nodata=nd[Y, X])
    for k, r in F.POOL.map(one, blocks(gx, gy)):
        for q, v in r.items(): R[q][k] = v
    return pd.DataFrame(R)
def building_share(lon, lat, g, geoms_of):
    """geoms_of(box in Web Mercator) -> building polygons (Web Mercator) that may touch the box"""
    gx, gy = pix(lon, lat); n = len(gx); R = {k: np.zeros(n, np.float32) for k in ('b10', 'b30')}
    for c0, r0, k in blocks(gx, gy):
        S = BLK + 2 * MAR; T = from_origin((c0 - MAR) * F.RES - F.R0, F.R0 - (r0 - MAR) * F.RES, F.RES, F.RES); G = geoms_of(shapely.box(T.c, T.f - S * F.RES, T.c + S * F.RES, T.f)); m = rasterize(((z, 1) for z in G), out_shape=(S, S), transform=T, fill=0, dtype='uint8').astype(np.float32) if len(G) else np.zeros((S, S), np.float32); X, Y = np.floor(gx[k]).astype(int) - c0 + MAR, np.floor(gy[k]).astype(int) - r0 + MAR; R['b10'][k] = ndi.uniform_filter(m, odd(12, g))[Y, X]; R['b30'][k] = ndi.uniform_filter(m, odd(30, g))[Y, X]
    return pd.DataFrame(R)
def annual(lon, lat): C = F.composites(lon, lat, years=(2021,)); return pd.DataFrame(dict(p90=C.p90_21, p50=C.p50_21, p10=C.p10_21, p50m=C.p50m_21, vh=C.vh_21, vv=C.vv_21, p90m=C.p90m_21))
def ground(lat): return F.RES * math.cos(math.radians(float(np.median(lat))))
