# -*- coding: utf-8 -*-
"""Height above ground from open laser scanning in the windows of a city: 512 x 512 cells of half a map pixel (Web Mercator), one file per window, work/als/<city>_<window>.npy.
Providers: IGN LiDAR HD, height above ground (France); AHN, surface minus terrain model (Netherlands); PNOA-LiDAR, normalised surface model of vegetation (Spain); Scottish Public Sector LiDAR, surface minus terrain model; LINZ, surface minus terrain model (New Zealand);
USGS 3DEP height above ground of the Planetary Computer (United States, 2 m); Bavaria, surface model from aerial images minus terrain model (Wuerzburg). usage: als_windows.py <city>"""
import os, sys, time, warnings; import fusionlib as F, inventory
import numpy as np, requests, rasterio
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy import ndimage as ndi
warnings.filterwarnings('ignore')
S = requests.Session(); S.headers['User-Agent'] = 'urban-tree-chm-research/1.1'; S.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=12)); R0, RES = F.R0, F.RES
def getr(u, tif=True, **k):
    for a in range(4):
        try:
            r = S.get(u, timeout=120, **k)
            if r.status_code == 200 and (not tif or r.content[:2] in (b'II', b'MM')): return r.content
            if r.status_code in (400, 404): return None
        except Exception: pass
        time.sleep(1.5 * (a + 1))
    return None
def geom(o): c0, r0 = map(int, o[:2]); x0, y1 = c0 * RES - R0, R0 - r0 * RES; return x0, y1, from_origin(x0, y1, RES / 2, RES / 2)
def warp(buf, T, how=Resampling.bilinear):
    with rasterio.MemoryFile(buf) as m, m.open() as s, WarpedVRT(s, crs='EPSG:3857', transform=T, width=512, height=512, resampling=how, src_nodata=s.nodata, nodata=-9999) as v: a = v.read(1).astype(np.float32)
    return np.where((a < -900) | (a > 9000), np.nan, a)
def bbox(x0, y1, epsg, pad=6): tr = Transformer.from_crs(3857, epsg, always_xy=True); X, Y = tr.transform([x0, x0 + 256 * RES, x0, x0 + 256 * RES], [y1, y1, y1 - 256 * RES, y1 - 256 * RES]); return min(X) - pad, min(Y) - pad, max(X) + pad, max(Y) + pad
def fill(d): bad = ~np.isfinite(d); return d if not bad.any() or bad.all() else d[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))]
def ign(o):
    x0, y1, T = geom(o); x1, y0 = x0 + 256 * RES, y1 - 256 * RES; b = getr('https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=EPSG:3857&FORMAT=image/geotiff' f'&LAYERS=IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93&BBOX={x0},{y0},{x1},{y1}&WIDTH=512&HEIGHT=512'); return None if b is None else warp(b, T)
def ahn(o):
    x0, y1, T = geom(o); b = bbox(x0, y1, 28992); L = []
    for cid in ('dsm_05m', 'dtm_05m'):
        q = getr(f'https://service.pdok.nl/rws/ahn/wcs/v1_0?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID={cid}&FORMAT=image/tiff&SUBSET=x({b[0]:.1f},{b[2]:.1f})&SUBSET=y({b[1]:.1f},{b[3]:.1f})')
        if q is None: return None
        L.append(warp(q, T))
    return np.nan_to_num(L[0] - fill(L[1]), nan=0.0)
TOK = {}
def pc_token(coll):
    if coll not in TOK or time.time() - TOK[coll][1] > 1500: TOK[coll] = (S.get(f'https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}', timeout=60).json()['token'], time.time())
    return TOK[coll][0]
def hag_items(O):
    J = []
    def q(o):
        lo, la = F.lonlat(o[0] * RES - R0, R0 - o[1] * RES)
        for a in range(4):
            try: return S.post('https://planetarycomputer.microsoft.com/api/stac/v1/search', json=dict(collections=['3dep-lidar-hag'], bbox=[float(lo) - .001, float(la) - .004, float(lo) + .004, float(la) + .001], limit=200), timeout=120).json().get('features', [])
            except Exception: time.sleep(2 * (a + 1))
        return []
    with ThreadPoolExecutor(4) as ex: J = list({f['id']: f for l in ex.map(q, O) for f in l}.values())
    r = dict(features=J); return [(f['id'], f['bbox'], f['assets']['data']['href'], f['properties'].get('start_datetime') or f['properties'].get('datetime'), f['properties'].get('end_datetime')) for f in r.get('features', [])]
def hag(o, items):
    x0, y1, T = geom(o); lo0, la1 = F.lonlat(x0, y1); lo1, la0 = F.lonlat(x0 + 256 * RES, y1 - 256 * RES); hit = [i for i in items if i[1][0] <= lo1 and i[1][2] >= lo0 and i[1][1] <= la1 and i[1][3] >= la0]
    if not hit: return None
    prj = sorted({i[0].split('-hag')[0] for i in hit}, key=lambda p: str([i[3] for i in hit if i[0].startswith(p)][0]))[::-1]; out = np.full((512, 512), np.nan, np.float32); used = []
    for i in sorted(hit, key=lambda i: str(i[3]), reverse=True):
        if np.isfinite(out).all(): break
        for a in range(4):
            try:
                with rasterio.open(f'{i[2]}?{pc_token("3dep-lidar-hag")}') as s, WarpedVRT(s, crs='EPSG:3857', transform=T, width=512, height=512, resampling=Resampling.bilinear, src_nodata=s.nodata, nodata=-9999) as v: z = v.read(1).astype(np.float32)
                break
            except Exception: time.sleep(1.5 * (a + 1)); z = None
        if z is None: continue
        z = np.where((z < -50) | (z > 500), np.nan, z); m = ~np.isfinite(out) & np.isfinite(z); out[m] = z[m]
        if m.any(): used.append((i[0], str(i[3])[:10]))
    return out, used
def pnoa(o):
    """Spain, PNOA-LiDAR: normalised surface model of the vegetation class, 2.5 m"""
    x0, y1, T = geom(o); lon = F.lonlat(x0, y1)[0]; e = 25830 if lon < 0 else 25831; b = bbox(x0, y1, e, 10)
    for ax in (('x', 'y'), ('E', 'N'), ('Long', 'Lat')):
        q = getr(f'https://wcs-mds.idee.es/mds?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=mdsn_v025&FORMAT=image/tiff&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/{e}&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/{e}&SUBSET={ax[0]}({b[0]:.1f},{b[2]:.1f})&SUBSET={ax[1]}({b[1]:.1f},{b[3]:.1f})')
        if q is not None: return np.nan_to_num(warp(q, T, Resampling.nearest), nan=0.0)
    return None
def srsp(o):
    """Scottish Government LiDAR phase 5, 0.5 m DSM - DTM"""
    x0, y1, T = geom(o); b = bbox(x0, y1, 27700); out = np.full((512, 512), np.nan, np.float32)
    for E in range(int(b[0] // 5000), int(b[2] // 5000) + 1):
        for N_ in range(int(b[1] // 5000), int(b[3] // 5000) + 1):
            sq = {(3, 6): 'NT', (2, 6): 'NS'}.get((E * 5 // 100, N_ * 5 // 100))
            if sq is None: continue
            nm = f"{sq}{(E * 5 % 100) // 10}{(N_ * 5 % 100) // 10}{'N' if N_ % 2 else 'S'}{'E' if E % 2 else 'W'}"; L = []
            for k in ('dsm', 'dtm'):
                try:
                    with rasterio.open(f'/vsicurl/https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-5/{k}/27700/gridded/{nm}_50CM_{k.upper()}_PHASE5.tif') as s, WarpedVRT(s, crs='EPSG:3857', transform=T, width=512, height=512, resampling=Resampling.bilinear, src_nodata=s.nodata, nodata=-9999) as v: a = v.read(1).astype(np.float32); L.append(np.where((a < -900) | (a > 9000), np.nan, a))
                except Exception: L.append(None)
            if any(x is None for x in L): continue
            z = L[0] - fill(L[1]); m = ~np.isfinite(out) & np.isfinite(z); out[m] = z[m]
    return out if np.isfinite(out).any() else None
def bavaria(o):
    """Bavaria: DOM20 (0.2 m) - DGM1 (1 m), tiles of 1 km"""
    x0, y1, T = geom(o); b = bbox(x0, y1, 25832); out = np.full((512, 512), np.nan, np.float32)
    for E in range(int(b[0] // 1000), int(b[2] // 1000) + 1):
        for N_ in range(int(b[1] // 1000), int(b[3] // 1000) + 1):
            L = []
            for u in (f'https://download1.bayernwolke.de/a/dom20/DOM/32{E}_{N_}_20_DOM.tif', f'https://download1.bayernwolke.de/a/dgm/dgm1/{E}_{N_}.tif'):
                try:
                    with rasterio.open('/vsicurl/' + u) as s, WarpedVRT(s, crs='EPSG:3857', transform=T, width=512, height=512, resampling=Resampling.bilinear, src_crs=s.crs or 'EPSG:25832', src_nodata=s.nodata, nodata=-9999) as v: a = v.read(1).astype(np.float32); L.append(np.where((a < -900) | (a > 9000), np.nan, a))
                except Exception as e: L.append(None)
            if any(x is None for x in L): continue
            z = L[0] - fill(L[1]); m = ~np.isfinite(out) & np.isfinite(z); out[m] = z[m]
    return out if np.isfinite(out).any() else None
LINZ = {}
def linz_items(base):
    """tiles of the 1 m surface model of a survey with their extent in NZTM2000"""
    if base not in LINZ:
        root = f'https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}'; tr = Transformer.from_crs(4326, 2193, always_xy=True); L = [x['href'].split('/')[-1] for x in S.get(f'{root}/dsm_1m/2193/collection.json', timeout=120).json()['links'] if x.get('rel') == 'item']
        def one(n): b = S.get(f'{root}/dsm_1m/2193/{n}', timeout=120).json()['bbox']; X, Y = tr.transform([b[0], b[2], b[0], b[2]], [b[1], b[3], b[3], b[1]]); return n[:-5], min(X), min(Y), max(X), max(Y)
        with ThreadPoolExecutor(8) as ex: LINZ[base] = list(ex.map(one, L))
    return LINZ[base]
def linz(o, base):
    x0, y1, T = geom(o); b = bbox(x0, y1, 2193); out = np.full((512, 512), np.nan, np.float32)
    for n, X0, Y0, X1, Y1 in linz_items(base):
        if X0 > b[2] or X1 < b[0] or Y0 > b[3] or Y1 < b[1]: continue
        L = []
        for k in ('dsm_1m', 'dem_1m'):
            with rasterio.open(f'/vsicurl/https://nz-elevation.s3.ap-southeast-2.amazonaws.com/{base}/{k}/2193/{n}.tiff') as s, WarpedVRT(s, crs='EPSG:3857', transform=T, width=512, height=512, resampling=Resampling.bilinear, src_nodata=s.nodata, nodata=-9999) as v: a = v.read(1).astype(np.float32); L.append(np.where((a < -900) | (a > 9000), np.nan, a))
        z = L[0] - fill(L[1]); m = ~np.isfinite(out) & np.isfinite(z); out[m] = z[m]
    return out if np.isfinite(out).any() else None
USGS = ['batonrouge', 'lacounty', 'lasvegas', 'pittsburgh', 'plano', 'riverside', 'tallahassee']
PROVIDER = {**{c: ign for c in ('bordeaux', 'lyon', 'paris', 'rennes', 'strasbourg', 'toulouse', 'tours')}, **{c: ahn for c in ('amsterdam', 'breda', 'rotterdam', 'zwolle')}, 'alcobendas': pnoa, 'barcelona': pnoa, 'edinburgh': srsp, 'wuerzburg': bavaria,
            'christchurch': lambda o: linz(o, 'canterbury/christchurch-and-ashley-river_2018-2019'), 'wellington': lambda o: linz(o, 'wellington/wellington-city_2019-2020')}
def run(c, folder='work/als'):
    """writes the windows of one city that hold heights in at least half of their cells; returns their number and the surveys used"""
    O = inventory.windows(c); items = hag_items(O) if c in USGS else None; os.makedirs(folder, exist_ok=True)
    def one(i):
        p = f'{folder}/{c}_{i:02d}.npy'
        if os.path.exists(p): return 1, ''
        r = hag(O[i], items) if c in USGS else (PROVIDER[c](O[i]), ''); a, u = r if r is not None else (None, '')
        if a is None or np.isfinite(a).mean() < 0.5: return 0, 'no data'
        np.save(p, a.astype(np.float32)); return 1, u
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(one, range(len(O))))
    return sum(r[0] for r in R), sorted({str(r[1]) for r in R if r[1]})
if __name__ == '__main__': c = sys.argv[1]; t = time.time(); n, u = run(c); print(f'{c}: {n} windows, {time.time() - t:.0f} s', u[:4], flush=True); sys.stdout.flush(); os._exit(0)
