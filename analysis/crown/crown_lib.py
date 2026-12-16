"""Shared code for the crown-diameter harmonisation (tools/crown).

Every loader re-reads a raw download and reproduces, record by record, what the original standardisation
scripts did (dl/cities/harvest/scripts/std_*.py, scripts/convert_trees.py, city_chm.py for Wien):
same record filter, same id, same coordinate handling, same height conversion.  That gives, for each raw
record that could have ended up in cities/<city>_canyon.csv:

    rid        position of the record in the raw file(s), 0-based, in reading order
    id         the join id exactly as the std file wrote it ('' when the source has none)
    lon, lat   WGS84 coordinates as the std file computed them (unrounded)
    h_std      height in metres as the std file computed it (unrounded; NaN = no height)
    crown_raw  the raw crown value, unchanged, as a string ('' = empty/null in the source)
    in_std     True when the std script kept the record

Nothing here writes to disk.
"""
import csv
import glob
import io
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get('CROWN_ROOT', 'data_root')
RAW = os.path.join(ROOT, 'dl', 'cities')
CIT = os.path.join(ROOT, 'cities')
MAX_CROWN_M = 40.0          # crown diameters above this are treated as implausible -> empty
FT = 0.3048                 # international foot in metres
csv.field_size_limit(10 ** 9)


# ----------------------------------------------------------------------------------------------- helpers
def num(x):
    """float(x) or None - identical to num() in the std scripts."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def hclean(h, lo=0.0, hi=80.0):
    """Height filter used by std_batch2.py."""
    return h if (h is not None and lo < h < hi) else None


def jstr(v):
    """A JSON scalar as text, exactly as parsed (None -> '')."""
    return '' if v is None else str(v)


def frame(rows, extra=()):
    cols = ['id', 'lon', 'lat', 'h_std', 'crown_raw', 'in_std'] + list(extra)
    df = pd.DataFrame(rows, columns=cols)
    df.insert(0, 'rid', np.arange(len(df)))
    df['id'] = df['id'].fillna('').astype(object)
    df['crown_raw'] = df['crown_raw'].fillna('').astype(object)
    for c in ('lon', 'lat', 'h_std'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['in_std'] = df['in_std'].astype(bool)
    return df


def jsonl(path):
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def point(ft):
    """lon, lat of a GeoJSON feature (first vertex of a MultiPoint) - as in convert_trees.py."""
    g = ft.get('geometry')
    if not g:
        return None, None
    c = g.get('coordinates')
    if g.get('type') == 'MultiPoint':
        c = c[0] if c else None
    if not c or len(c) < 2:
        return None, None
    return num(c[0]), num(c[1])


# ----------------------------------------------------------------------------------------------- loaders
def load_bordeaux():
    rows = []
    with open(os.path.join(RAW, 'bordeaux_raw', 'ec_arbre_p.csv'), encoding='utf-8-sig', newline='') as f:
        for p in csv.DictReader(f, delimiter=';'):
            lon = lat = None
            gp = p.get('geo_point_2d') or ''
            if ',' in gp:
                a, b = gp.split(',')[:2]
                lat, lon = num(a), num(b)
            h = num(p.get('hauteur'))
            if h is not None and h <= 0:
                h = None
            keep = p.get('statut') == 'VIVANT' and lon is not None and lat is not None
            rows.append((p.get('gid'), lon, lat, h, p.get('diametre_couronne') or '', keep, p.get('statut')))
    return frame(rows, ['statut'])


def load_camden():
    rows = []
    with open(os.path.join(RAW, 'camden_raw', 'trees_in_camden.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            lon, lat = num(r['longitude']), num(r['latitude'])
            keep = not (lon is None or lat is None or lon == 0 or lat == 0) and r['number_of_trees'] in ('', '1')
            h = hclean(num(r['height_in_metres']))
            rows.append((r['identifier'], lon, lat, h, r['spread_in_metres'], keep, r['crown_in_metres'],
                         r['diameter_in_centimetres_at_breast_height']))
    return frame(rows, ['crown_in_metres_raw', 'dbh_raw'])


def load_christchurch():
    rows = []
    for f in jsonl(os.path.join(RAW, 'christchurch_raw', 'christchurch_trees.jsonl')):
        p = f['properties']
        g = f.get('geometry')
        keep = bool(g) and p.get('ServiceStatus') in ('Current', 'Special tree', 'Defects Liability')
        h = hclean(num(p.get('Height')))
        rows.append((str(p.get('TreeID')), g['coordinates'][0] if g else None, g['coordinates'][1] if g else None,
                     h, jstr(p.get('CrownSpread')), keep))
    return frame(rows)


DUBLIN_H = {'00 to 05m': 2.5, '05 to 10m': 7.5, '10 to 15m': 12.5, '15 to 20m': 17.5, '20 to 25m': 22.5,
            'Over 25m': 27.5}


def load_dublin():
    import geopandas as gpd
    from pyproj import Transformer
    g = gpd.read_file(os.path.join(RAW, 'dublin_raw', 'shp', '294202416244734pt.shp'))
    tr = Transformer.from_crs('EPSG:2157', 'EPSG:4326', always_xy=True)   # shapefile has no .prj; ITM per SOURCE note
    rows = []
    for _, r in g.iterrows():
        ok = not (r.geometry is None or r.geometry.is_empty) and str(r['EntityType']) == 'Tree Inventory'
        lon, lat = tr.transform(r.geometry.x, r.geometry.y) if ok else (None, None)
        hc = r['Height'] if isinstance(r['Height'], str) else ''
        sp = r['Spread'] if isinstance(r['Spread'], str) else ''
        rows.append((str(r['Ref']), lon, lat, DUBLIN_H.get(hc), sp, ok))
    return frame(rows)


EDI_H = {'Up to 5 meters': 2.5, '5 to 10 meters': 7.5, '10 to 15 meters': 12.5, '15 to 20 meters': 17.5,
         '20 to 25 meters': 22.5, '25 to 30 meters': 27.5, '30 meters +': 32.5}


def load_edinburgh():
    rows = []
    for f in jsonl(os.path.join(RAW, 'edinburgh_raw', 'edinburgh_trees.jsonl')):
        p = f['properties']
        g = f.get('geometry')
        hc = (p.get('Height') or '').strip()
        rows.append((p.get('PrimaryKey') or '', g['coordinates'][0] if g else None, g['coordinates'][1] if g else None,
                     EDI_H.get(hc), p.get('Spread') or '', bool(g)))
    return frame(rows)


def load_hongkong():
    rows = []
    spec = [('archsd_slope_trees.jsonl', 'ARCHSD-', ('TMCP_ID', 'OBJECTID'), 'HEIGHT', 'CROWN', 'archsd'),
            ('afcd_recsite_trees.jsonl', 'AFCD-', ('TMCP_Tree_ID', 'Department_Tree_ID'), 'Height_m', 'Crown_Spread_m', 'afcd'),
            ('dsd_trees.jsonl', 'DSD-', ('TMCP_Tree_ID', 'Department_Tree_ID'), 'Height_M', 'Crown_Spread_M', 'dsd')]
    for fn, pre, (i1, i2), hf, cf, lay in spec:
        for f in jsonl(os.path.join(RAW, 'hongkong_raw', fn)):
            p = f['properties']
            g = f.get('geometry')
            h = num(p.get(hf))
            rows.append((pre + str(p.get(i1) or p.get(i2)), g['coordinates'][0] if g else None,
                         g['coordinates'][1] if g else None, h if h and h > 0 else None, jstr(p.get(cf)), bool(g), lay))
    return frame(rows, ['layer'])


def load_lacounty():
    rows = []
    for f in jsonl(os.path.join(RAW, 'lacounty_raw', 'lacounty_trees.jsonl')):
        p = f['properties']
        g = f.get('geometry')
        hft = num(p.get('EXACT_HEIG'))
        h = hclean(hft * FT if hft else None)
        rows.append((p.get('CW_ASSETID') or str(p.get('OBJECTID')), g['coordinates'][0] if g else None,
                     g['coordinates'][1] if g else None, h, jstr(p.get('CROWN')), bool(g) and p.get('Status') == 'Active',
                     jstr(p.get('EXACT_HEIG')), p.get('Status')))
    return frame(rows, ['h_raw_ft', 'status'])


def load_lyon():
    d = json.load(open(os.path.join(RAW, 'lyon_raw', 'abrarbre.geojson'), encoding='utf-8'))
    rows = []
    for ft in d['features']:
        p = ft['properties']
        lon, lat = point(ft)
        h = num(p.get('hauteurtotale_m'))
        if h is not None and h <= 0:
            h = None
        rows.append((jstr(p.get('gid')), lon, lat, h, jstr(p.get('diametrecouronne_m')),
                     lon is not None and lat is not None, jstr(p.get('rayoncouronne_m'))))
    return frame(rows, ['rayon_raw'])


def load_milano():
    rows = []
    with open(os.path.join(RAW, 'milano_raw', 'ds2484_alberi_20250331.csv'), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f, delimiter=';'):
            lon, lat = num(r['LONG_X_4326']), num(r['LAT_Y_4326'])
            rows.append((r['obj_id'], lon, lat, hclean(num(r['h_m'])), r['diam_chiom'],
                         lon is not None and lat is not None, r['diam_tronc']))
    return frame(rows, ['diam_tronc_raw'])


def load_saopaulo():
    d = json.load(open(os.path.join(RAW, 'saopaulo_raw', 'arvore_with_height.geojson'), encoding='utf-8'))
    rows = []
    for f in d['features']:
        g = f.get('geometry')
        p = f['properties']
        rows.append((jstr(p.get('cd_identificador') or f.get('id')), g['coordinates'][0] if g else None,
                     g['coordinates'][1] if g else None, hclean(num(p.get('qt_altura_arvore'))),
                     jstr(p.get('qt_diametro_copa')), bool(g)))
    return frame(rows)


def load_sydney():
    rows = []
    for f in jsonl(os.path.join(RAW, 'sydney_raw', 'sydney_trees.jsonl')):
        p = f['properties']
        g = f.get('geometry')
        rows.append((p.get('asset_id') or '', g['coordinates'][0] if g else None, g['coordinates'][1] if g else None,
                     num(p.get('TreeHeight')), jstr(p.get('TreeCanopyNS')), bool(g)))
    return frame(rows)


def load_taichung():
    rows = []
    # the file ends inside the last quoted field (no closing quote / line end); csv.reader still returns the row
    with open(os.path.join(RAW, 'taichung_raw', 'taichung_main_road_trees.csv'), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            r = {k.lstrip('﻿'): v for k, v in r.items()}
            a, b = num(r['經度']), num(r['緯度'])
            lon = lat = None
            keep = False
            if a is not None and b is not None:
                lon, lat = (a, b) if a > 100 else (b, a)      # the two columns are mislabelled in the source
                keep = 119 < lon < 123 and 21 < lat < 26
            rows.append((r['樹籍身分證'], lon, lat, hclean(num(r['樹高數值'])), r['樹冠投影面數值'], keep))
    return frame(rows)


WIEN_H = {1: 2.5, 2: 8, 3: 13, 4: 18, 5: 23, 6: 28, 7: 33, 8: 37}     # as in city_chm.py


def load_wien():
    t = pd.read_csv(os.path.join(RAW, 'wien_baum.csv'), dtype=str, keep_default_na=False)
    h = pd.to_numeric(t.BAUMHOEHE, errors='coerce').map(WIEN_H)
    lon = pd.to_numeric(t.lon, errors='coerce')
    lat = pd.to_numeric(t.lat, errors='coerce')
    df = pd.DataFrame({'id': t.OBJECTID, 'lon': lon, 'lat': lat, 'h_std': h,
                       'crown_raw': t.KRONENDURCHMESSER + '|' + t.KRONENDURCHMESSER_TXT,
                       'in_std': lon.notna() & lat.notna() & h.notna()})
    df.insert(0, 'rid', np.arange(len(df)))
    df['id'] = df['id'].astype(object)
    df['crown_raw'] = df['crown_raw'].astype(object)
    return df


def load_berlin():
    rows = []
    for layer in ('strassenbaeume', 'anlagenbaeume'):
        for fn in sorted(glob.glob(os.path.join(RAW, 'berlin_raw', f'{layer}_*.json'))):
            d = json.load(open(fn, encoding='utf-8'))
            for ft in d['features']:
                p = ft['properties']
                lon, lat = point(ft)
                h = num(p.get('baumhoehe'))
                if h is not None and h <= 0:
                    h = None
                rows.append((jstr(p.get('gisid')), lon, lat, h, jstr(p.get('kronedurch')),
                             lon is not None and lat is not None, layer, p.get('bezirk')))
            del d
    return frame(rows, ['layer', 'bezirk'])


def load_tokyo():
    rows = []
    t = open(os.path.join(RAW, 'tokyo_raw', 'tokyo_gairoju.csv'), 'rb').read().decode('cp932')
    for i, r in enumerate(csv.DictReader(io.StringIO(t))):
        lon, lat = num(r['経度']), num(r['緯度'])
        rows.append((f'ku-{i + 1}', lon, lat, num(str(r['樹高(m)']).strip()), r['枝張(m)'],
                     lon is not None and lat is not None, 'ku', r['区分']))
    t = open(os.path.join(RAW, 'tokyo_raw', 'tokyo_tama_gairoju.csv'), 'rb').read().decode('utf-8-sig')
    for i, r in enumerate(csv.DictReader(io.StringIO(t))):
        lon, lat = num(r['longitude']), num(r['latitude'])
        keep = lon is not None and lat is not None and (138.9 < lon < 140.0 and 35.4 < lat < 36.0)
        rows.append((f'tama-{i + 1}', lon, lat, num(str(r['height']).strip()), r['width'], keep, 'tama', r['type']))
    return frame(rows, ['layer', 'kubun'])


# ---------------------------------------------------------------------------- crown value -> metres
def _numeric(s, factor=1.0):
    v = pd.to_numeric(s.astype(str).str.strip().replace('', np.nan), errors='coerce') * factor
    return v


def conv_m(s):                 # value already in metres
    return _numeric(s)


def conv_ft(s):                # feet -> metres
    return _numeric(s, FT)


def conv_area_m2(s):           # crown projection area (m2) -> diameter of the circle of equal area
    a = _numeric(s)
    return np.sqrt(4.0 * a.where(a > 0) / math.pi)


DUBLIN_C = {'Up to 3m (Diameter)': 1.5, '3-6m (Diameter)': 4.5, '6-9m (Diameter)': 7.5, '9-12m (Diameter)': 10.5,
            '12-15m (Diameter)': 13.5, 'Over 15m (Diameter)': 15.0}
EDI_C = {'Up to 3 meters': 1.5, '3 to 6 meters': 4.5, '6 to 9 meters': 7.5, '9 to 12 meters': 10.5,
         'Over 12 meters': 12.0}
# Wien: crown_raw is "<code>|<label>"; a midpoint is assigned only when code and label agree
WIEN_C = {'1|0-3 m': 1.5, '2|4-6 m': 5.0, '3|7-9 m': 8.0, '4|10-12 m': 11.0, '5|13-15 m': 14.0, '6|16-18 m': 17.0,
          '7|19-21 m': 20.0, '8|>21 m': 21.0}
WIEN_UNKNOWN = {'0|nicht bekannt'}


def conv_class(mapping, unknown=('',)):
    def f(s):
        return s.map(mapping).astype(float)
    f.mapping = mapping
    f.unknown = set(unknown)
    return f


CITIES = {
    # city: id column in the canyon table, decimals of lon/lat in the std file, loader, crown conversion, kind
    'berlin': dict(idcol='src_id', nd=7, load=load_berlin, conv=conv_m, kind='numeric'),
    'bordeaux': dict(idcol='src_id', nd=7, load=load_bordeaux, conv=conv_m, kind='numeric'),
    'camden': dict(idcol='source_id', nd=7, load=load_camden, conv=conv_m, kind='numeric'),
    'christchurch': dict(idcol='source_id', nd=7, load=load_christchurch, conv=conv_m, kind='numeric'),
    'dublin': dict(idcol='source_id', nd=7, load=load_dublin, conv=conv_class(DUBLIN_C), kind='class'),
    'edinburgh': dict(idcol='source_id', nd=6, load=load_edinburgh, conv=conv_class(EDI_C), kind='class'),
    'hongkong': dict(idcol='source_id', nd=6, load=load_hongkong, conv=conv_m, kind='numeric'),
    'lacounty': dict(idcol='source_id', nd=7, load=load_lacounty, conv=conv_ft, kind='numeric'),
    'lyon': dict(idcol='src_id', nd=7, load=load_lyon, conv=conv_m, kind='numeric'),
    'milano': dict(idcol='source_id', nd=7, load=load_milano, conv=conv_m, kind='numeric'),
    'saopaulo': dict(idcol='source_id', nd=7, load=load_saopaulo, conv=conv_m, kind='numeric'),
    'sydney': dict(idcol='source_id', nd=6, load=load_sydney, conv=conv_m, kind='numeric'),
    'taichung': dict(idcol='source_id', nd=7, load=load_taichung, conv=conv_area_m2, kind='numeric'),
    'tokyo': dict(idcol='source_id', nd=6, load=load_tokyo, conv=conv_m, kind='numeric'),
    'wien': dict(idcol='OBJECTID', nd=8, load=load_wien, conv=conv_class(WIEN_C, WIEN_UNKNOWN), kind='class'),
}


def crown_m(city, crown_raw):
    """Crown diameter in metres from the raw strings; unknown / <= 0 / > 40 m -> NaN.  Rounded to 0.1 mm."""
    conv = CITIES[city]['conv']
    v = conv(crown_raw)
    v = v.where((v > 0) & (v <= MAX_CROWN_M))
    return v.round(4)


# ----------------------------------------------------------------------------------------------- canyon
def load_canyon(city):
    """Canyon table: row = 0-based position; lon/lat kept as the exact text of the file plus float copies."""
    idcol = CITIES[city]['idcol']
    k = pd.read_csv(os.path.join(CIT, f'{city}_canyon.csv'), usecols=['lon', 'lat', 'height_m', idcol],
                    dtype={'lon': str, 'lat': str, idcol: str}, keep_default_na=False, na_values=[''],
                    low_memory=False)
    k = k.rename(columns={idcol: 'id', 'lon': 'lon_txt', 'lat': 'lat_txt'})
    k.insert(0, 'row', np.arange(len(k)))
    k['id'] = k['id'].fillna('').astype(object)
    k['lon'] = k.lon_txt.astype(float)
    k['lat'] = k.lat_txt.astype(float)
    k['height_m'] = pd.to_numeric(k.height_m, errors='coerce')
    return k


# ----------------------------------------------------------------------------------------------- matching
def _ckey(lon, lat, nd):
    return [('' if (a != a or b != b) else f'{a:.{nd}f},{b:.{nd}f}') for a, b in zip(lon, lat)]


def _hkey(h):
    return [('' if v != v else f'{v:.2f}') for v in h]


def match_rows(K, R, nd):
    """One-to-one match of canyon rows K to raw records R (std-kept records only).

    Stages (a key must occur exactly once on BOTH sides among the still-unmatched rows to be accepted):
      1 'id'        source id
      2 'id+xy+h'   source id + rounded coordinates + height, for ids that are not unique on one side
      3 'xy'        rounded coordinates, for canyon rows without an id against raw records without an id
      4 'xy+h'      rounded coordinates + height, for the remaining id-less rows
      5 'dup'       exact duplicates: canyon rows and raw records sharing id + coordinates + height are paired
                    in file order only if all those raw records carry the same raw crown value and there are
                    at least as many of them as canyon rows (the crown value is then unambiguous)
    Everything else stays unmatched and is reported as 'ambiguous' (a candidate key exists in the raw data
    but not one-to-one) or 'not_found'.
    Returns (M, info): M has columns row, rid, method.
    """
    K = K[['row', 'id', 'lon', 'lat', 'height_m']].copy()
    R = R[['rid', 'id', 'lon', 'lat', 'h_std', 'crown_raw']].copy()
    K['kc'] = _ckey(K.lon.values, K.lat.values, nd)
    R['kc'] = _ckey(R.lon.values, R.lat.values, nd)
    K['kh'] = _hkey(K.height_m.values)
    R['kh'] = _hkey(R.h_std.values)
    out = []

    def stage(method, cols, kmask, rmask):
        nonlocal K, R
        ks = K[kmask(K)]
        rs = R[rmask(R)]
        if not len(ks) or not len(rs):
            return 0
        kk = ks[cols].astype(str).agg('\x1f'.join, axis=1)
        rk = rs[cols].astype(str).agg('\x1f'.join, axis=1)
        kc, rc = kk.value_counts(), rk.value_counts()
        good = kc.index[kc == 1].intersection(rc.index[rc == 1])
        if not len(good):
            return 0
        a = pd.DataFrame({'key': kk[kk.isin(good)], 'row': ks.row[kk.isin(good)]})
        b = pd.DataFrame({'key': rk[rk.isin(good)], 'rid': rs.rid[rk.isin(good)]})
        m = a.merge(b, on='key', validate='one_to_one')[['row', 'rid']]
        m['method'] = method
        out.append(m)
        K = K[~K.row.isin(m.row)]
        R = R[~R.rid.isin(m.rid)]
        return len(m)

    has_id = lambda d: d.id != ''
    no_id = lambda d: d.id == ''
    n = {}
    n['id'] = stage('id', ['id'], has_id, has_id)
    n['id+xy+h'] = stage('id+xy+h', ['id', 'kc', 'kh'], has_id, has_id)
    n['xy'] = stage('xy', ['kc'], no_id, no_id)
    n['xy+h'] = stage('xy+h', ['kc', 'kh'], no_id, no_id)

    # stage 5: exact duplicates with an unambiguous crown value
    n['dup'] = 0
    if len(K) and len(R):
        cols = ['id', 'kc', 'kh']
        K['key'] = K[cols].astype(str).agg('\x1f'.join, axis=1)
        R['key'] = R[cols].astype(str).agg('\x1f'.join, axis=1)
        rg = R[R.key.isin(set(K.key))].groupby('key').agg(n_raw=('rid', 'size'), n_val=('crown_raw', 'nunique'))
        kg = K.groupby('key').size().rename('n_can')
        ok = rg.join(kg, how='inner')
        ok = ok[(ok.n_val == 1) & (ok.n_can <= ok.n_raw)].index
        if len(ok):
            a = K[K.key.isin(ok)].sort_values(['key', 'row']).copy()
            b = R[R.key.isin(ok)].sort_values(['key', 'rid']).copy()
            a['ord'] = a.groupby('key').cumcount()
            b['ord'] = b.groupby('key').cumcount()
            m = a.merge(b, on=['key', 'ord'], validate='one_to_one')[['row', 'rid']]
            m['method'] = 'dup'
            out.append(m)
            n['dup'] = len(m)
            K = K[~K.row.isin(m.row)]
            R = R[~R.rid.isin(m.rid)]

    M = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=['row', 'rid', 'method'])
    assert M.row.is_unique and M.rid.is_unique, 'matching is not one-to-one'
    # why were the rest left out?
    rid_ids = set(R.id[R.id != ''])
    rid_xy = set(R.kc[R.kc != ''])
    amb = K[(K.id.isin(rid_ids) & (K.id != '')) | ((K.id == '') & K.kc.isin(rid_xy))]
    info = dict(by_method=n, unmatched=int(len(K)), ambiguous=int(len(amb)), not_found=int(len(K) - len(amb)),
                unmatched_rows=K.row.tolist(), ambiguous_rows=amb.row.tolist())
    return M.sort_values('row').reset_index(drop=True), info
