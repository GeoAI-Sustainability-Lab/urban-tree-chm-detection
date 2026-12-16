# -*- coding: utf-8 -*-
"""Fetch an orthophoto window (web-mercator XYZ/WMTS tiles) for a lon/lat box and return an RGB array with its EPSG:3857 bounds.
Services are public orthophoto tile services; each entry records the template, axis order, licence and attribution."""
import io
import math
import os
import time
import urllib.request

import numpy as np
from PIL import Image

UA = 'street-tree-chm-evaluation/1.0 (orthophoto window)'
SERVICES = {
    'nlsc': dict(url='https://wmts.nlsc.gov.tw/wmts/PHOTO2/default/GoogleMapsCompatible/{z}/{y}/{x}', zmax=20,
                 licence='政府資料開放授權條款－第 1 版（OGDL-Taiwan-1.0）', attribution='內政部國土測繪中心 正射影像（通用版）'),
    'gsi': dict(url='https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg', zmax=18,
                licence='国土地理院コンテンツ利用規約（出典明示）', attribution='国土地理院 全国最新写真（シームレス）'),
    'pdok': dict(url='https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0/Actueel_orthoHR/EPSG:3857/{z}/{x}/{y}.jpeg', zmax=21,
                 licence='CC BY 4.0', attribution='Beeldmateriaal Nederland / PDOK, Luchtfoto Actueel HR'),
    'wien': dict(url='https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg', zmax=19,
                 licence='CC BY 4.0', attribution='basemap.at, Orthofoto'),
    'ign': dict(url='https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal'
                    '&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/jpeg', zmax=20,
                licence='Licence Ouverte 2.0', attribution='IGN, BD ORTHO'),
    'ign2020': dict(url='https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS2020&STYLE=normal'
                        '&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/jpeg', zmax=19,
                    licence='Licence Ouverte 2.0', attribution='IGN, BD ORTHO 2020', year=2020),     # v42: the campaign closest to the 2019 CHM image of Lyon
    'icgc': dict(url='https://geoserveis.icgc.cat/icc_mapesmultibase/noutm/wmts/orto/GRID3857/{z}/{x}/{y}.jpeg', zmax=20,
                 licence='CC BY 4.0', attribution='Institut Cartogràfic i Geològic de Catalunya, ortofoto'),
    'six': dict(url='https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Imagery/MapServer/tile/{z}/{y}/{x}', zmax=21,
                licence='CC BY 4.0', attribution='NSW Spatial Services, NSW Imagery'),
}
R = 6378137.0


def merc(lon, lat):
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def tile_xy(X, Y, z):
    n = 2 ** z
    span = 2 * math.pi * R
    return (X + math.pi * R) / span * n, (math.pi * R - Y) / span * n


def get(url, tries=7):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read(), r.headers.get('Content-Type', '')
        except Exception as e:
            err = e
            time.sleep(2.0 * (k + 1))
    raise err


def window(service, X0, Y0, X1, Y1, z, cache=None):
    """Mosaic of tiles covering the EPSG:3857 box (X0, Y0)-(X1, Y1) at zoom z, cropped to the box."""
    S = SERVICES[service]
    fx0, fy0 = tile_xy(X0, Y1, z)
    fx1, fy1 = tile_xy(X1, Y0, z)
    tx0, ty0, tx1, ty1 = int(fx0), int(fy0), int(fx1), int(fy1)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    mos = Image.new('RGB', (W, H), (200, 200, 200))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            u = S['url'].format(z=z, x=tx, y=ty)
            fn = None
            if cache:
                fn = os.path.join(cache, f'{service}_{z}_{tx}_{ty}.img')
            if fn and os.path.exists(fn):
                b = open(fn, 'rb').read()
            else:
                b, ct = get(u)
                if fn:
                    open(fn, 'wb').write(b)
            mos.paste(Image.open(io.BytesIO(b)).convert('RGB'), ((tx - tx0) * 256, (ty - ty0) * 256))
    l, t = int(round((fx0 - tx0) * 256)), int(round((fy0 - ty0) * 256))
    r, b = int(round((fx1 - tx0) * 256)), int(round((fy1 - ty0) * 256))
    return np.asarray(mos.crop((l, t, r, b)))


NAIP_URL = 'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer'
NAIP = dict(licence='public domain (USDA NAIP via USGS The National Map)', attribution='USDA NAIP, USGS The National Map Orthoimagery')


def naip(X0, Y0, X1, Y1, w, h, cache=None):
    """NAIP mosaic for an EPSG:3857 box from the USGS image service (exportImage), w x h pixels."""
    import urllib.parse
    fn = os.path.join(cache, f'naip_{X0:.1f}_{Y0:.1f}_{w}x{h}.jpg') if cache else None
    if fn and os.path.exists(fn):
        return np.asarray(Image.open(fn).convert('RGB'))
    q = urllib.parse.urlencode(dict(bbox=f'{X0},{Y0},{X1},{Y1}', bboxSR=3857, imageSR=3857, size=f'{w},{h}', format='jpg', f='image'))
    b, ct = get(f'{NAIP_URL}/exportImage?{q}')
    assert ct.startswith('image'), ct
    if fn:
        open(fn, 'wb').write(b)
    return np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))


def naip_dates(X, Y):
    """Acquisition dates of the NAIP catalogue items under an EPSG:3857 point (identify with catalogue items)."""
    import json as _json
    import urllib.parse
    q = urllib.parse.urlencode(dict(geometry=_json.dumps(dict(x=X, y=Y, spatialReference=dict(wkid=3857))), geometryType='esriGeometryPoint',
                                    returnCatalogItems='true', returnGeometry='false', f='json'))
    b, ct = get(f'{NAIP_URL}/identify?{q}')
    d = _json.loads(b)
    return [f.get('attributes', {}) for f in (d.get('catalogItems') or {}).get('features', [])]


PC_STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
PC_SAS = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/naip'
NAIP_PC = dict(licence='public domain (USDA NAIP)', attribution='USDA NAIP, via Microsoft Planetary Computer')


def inv_merc(X, Y):
    return math.degrees(X / R), math.degrees(2 * math.atan(math.exp(Y / R)) - math.pi / 2)


def naip_pc(X0, Y0, X1, Y1, w, h, year=2020, cache=None):
    """NAIP quarter-quads of one year (Planetary Computer STAC, COGs on Azure) warped to the EPSG:3857 box, w x h pixels.
    Returns the RGB array and the list of item ids and dates used."""
    import json as _json
    import rasterio
    import fsspec
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    fn = os.path.join(cache, f'naippc{year}_{X0:.1f}_{Y0:.1f}_{w}x{h}.png') if cache else None
    meta_fn = fn[:-4] + '.json' if fn else None
    if fn and os.path.exists(fn) and os.path.exists(meta_fn):
        return np.asarray(Image.open(fn).convert('RGB')), _json.load(open(meta_fn))
    lon0, lat0 = inv_merc(X0, Y0)
    lon1, lat1 = inv_merc(X1, Y1)
    body = _json.dumps({'collections': ['naip'], 'bbox': [lon0, lat0, lon1, lat1], 'datetime': f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z',
                        'limit': 20}).encode()
    req = urllib.request.Request(PC_STAC, data=body, headers={'User-Agent': UA, 'Content-Type': 'application/json'})
    feats = _json.load(urllib.request.urlopen(req, timeout=60))['features']
    assert feats, 'no NAIP item'
    tok = _json.loads(get(PC_SAS)[0])['token']
    fs = fsspec.filesystem('https', client_kwargs={'trust_env': True})
    dst_tr = from_bounds(X0, Y0, X1, Y1, w, h)
    out = np.zeros((3, h, w), np.uint8)
    used = []
    for f in sorted(feats, key=lambda f: f['id']):
        url = f['assets']['image']['href'] + '?' + tok
        with rasterio.open(url, opener=fs.open) as src:
            for b in range(3):
                tmp = np.zeros((h, w), np.uint8)
                reproject(source=rasterio.band(src, b + 1), destination=tmp, dst_transform=dst_tr, dst_crs='EPSG:3857',
                          resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
                fill = (out[b] == 0) & (tmp > 0)
                out[b][fill] = tmp[fill]
        used.append(dict(id=f['id'], datetime=f['properties'].get('datetime'), gsd=f['properties'].get('gsd')))
    img = out.transpose(1, 2, 0)
    if fn:
        Image.fromarray(img).save(fn)
        _json.dump(used, open(meta_fn, 'w'), indent=1)
    return img, used
