#!/usr/bin/env python3 -I
"""Step 4 - independent verification of cities/<city>_crown.csv.

Usage (from tools/crown):   python3 -I 04_verify_outputs.py [city ...]  > verify_outputs.log

Deliberately shares NO code with crown_lib.py / 02_build_crown.py: raw files are re-read with separate,
minimal readers, the canyon table is re-read with the csv module (not pandas), class midpoints are derived
from the label text with a regular expression, and unit conversions are re-typed here.  Checks per city:
  A  file layout: header, 'row' strictly increasing, unique, inside the canyon table
  B  lon / lat are character-for-character the canyon values at that row position
  C  crown_raw is a raw crown value of the raw record(s) carrying the canyon row's id (for rows without an
     id: of the raw record(s) at the same rounded coordinates)
  D  crown_m equals the independently converted crown_raw; blank exactly when the raw value is unknown,
     zero, negative or above 40 m; crown_kind is the expected constant
  E  no raw record is used for more canyon rows than it has copies in the raw data
The script exits with status 1 if any check fails.
"""
import csv
import glob
import io
import json
import math
import os
import re
import struct
import sys
from collections import Counter, defaultdict

ROOT = os.environ.get('CROWN_ROOT', 'data_root')
RAW = os.path.join(ROOT, 'dl', 'cities')
CIT = os.path.join(ROOT, 'cities')
csv.field_size_limit(10 ** 9)


def js(v):
    return '' if v is None else str(v)


def lines(path):
    with open(path, encoding='utf-8') as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def dbf_records(path, encoding='latin-1'):
    """Plain dBase III reader (no GDAL)."""
    with open(path, 'rb') as fh:
        hdr = fh.read(32)
        nrec, hlen, rlen = struct.unpack('<xxxxIHH', hdr[:12])
        fields = []
        while True:
            d = fh.read(32)
            if d[0] == 0x0D:
                break
            fields.append((d[:11].split(b'\x00', 1)[0].decode('latin-1'), d[16]))
        fh.seek(hlen)
        for _ in range(nrec):
            rec = fh.read(rlen)
            pos, out = 1, {}
            for name, ln in fields:
                out[name] = rec[pos:pos + ln].decode(encoding).strip()
                pos += ln
            yield out


# ---- independent raw readers: yield (id, crown string, lon, lat)
def r_berlin():
    for fn in sorted(glob.glob(os.path.join(RAW, 'berlin_raw', '*baeume_*.json'))):
        for f in json.load(open(fn, encoding='utf-8'))['features']:
            c = (f.get('geometry') or {}).get('coordinates') or [None, None]
            yield f['properties']['gisid'], js(f['properties'].get('kronedurch')), c[0], c[1]


def r_bordeaux():
    for r in csv.DictReader(open(os.path.join(RAW, 'bordeaux_raw', 'ec_arbre_p.csv'), encoding='utf-8-sig', newline=''),
                            delimiter=';'):
        la, lo = (r['geo_point_2d'].split(',') + [None, None])[:2] if r['geo_point_2d'] else (None, None)
        yield r['gid'], r['diametre_couronne'], lo, la


def r_camden():
    for r in csv.DictReader(open(os.path.join(RAW, 'camden_raw', 'trees_in_camden.csv'), encoding='utf-8')):
        yield r['identifier'], r['spread_in_metres'], r['longitude'] or None, r['latitude'] or None


def r_christchurch():
    for f in lines(os.path.join(RAW, 'christchurch_raw', 'christchurch_trees.jsonl')):
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield str(f['properties']['TreeID']), js(f['properties'].get('CrownSpread')), c[0], c[1]


def r_dublin():
    for r in dbf_records(os.path.join(RAW, 'dublin_raw', 'shp', '294202416244734pt.dbf')):
        yield r['Ref'], r['Spread'], None, None


def r_edinburgh():
    for f in lines(os.path.join(RAW, 'edinburgh_raw', 'edinburgh_trees.jsonl')):
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield f['properties']['PrimaryKey'], f['properties'].get('Spread') or '', c[0], c[1]


def r_hongkong():
    for fn, pre, idf, cf in (('archsd_slope_trees.jsonl', 'ARCHSD-', 'TMCP_ID', 'CROWN'),
                             ('afcd_recsite_trees.jsonl', 'AFCD-', 'TMCP_Tree_ID', 'Crown_Spread_m'),
                             ('dsd_trees.jsonl', 'DSD-', 'TMCP_Tree_ID', 'Crown_Spread_M')):
        for f in lines(os.path.join(RAW, 'hongkong_raw', fn)):
            c = (f.get('geometry') or {}).get('coordinates') or [None, None]
            yield pre + str(f['properties'][idf]), js(f['properties'].get(cf)), c[0], c[1]


def r_lacounty():
    for f in lines(os.path.join(RAW, 'lacounty_raw', 'lacounty_trees.jsonl')):
        p = f['properties']
        if p.get('Status') != 'Active':
            continue
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield p.get('CW_ASSETID') or str(p['OBJECTID']), js(p.get('CROWN')), c[0], c[1]


def r_lyon():
    for f in json.load(open(os.path.join(RAW, 'lyon_raw', 'abrarbre.geojson'), encoding='utf-8'))['features']:
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield str(f['properties']['gid']), js(f['properties'].get('diametrecouronne_m')), c[0], c[1]


def r_milano():
    for r in csv.DictReader(open(os.path.join(RAW, 'milano_raw', 'ds2484_alberi_20250331.csv'), encoding='utf-8-sig'),
                            delimiter=';'):
        yield r['obj_id'], r['diam_chiom'], r['LONG_X_4326'], r['LAT_Y_4326']


def r_saopaulo():
    for f in json.load(open(os.path.join(RAW, 'saopaulo_raw', 'arvore_with_height.geojson'), encoding='utf-8'))['features']:
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield str(f['properties']['cd_identificador']), js(f['properties'].get('qt_diametro_copa')), c[0], c[1]


def r_sydney():
    for f in lines(os.path.join(RAW, 'sydney_raw', 'sydney_trees.jsonl')):
        c = (f.get('geometry') or {}).get('coordinates') or [None, None]
        yield f['properties'].get('asset_id') or '', js(f['properties'].get('TreeCanopyNS')), c[0], c[1]


def r_taichung():
    rd = csv.reader(open(os.path.join(RAW, 'taichung_raw', 'taichung_main_road_trees.csv'), encoding='utf-8-sig'))
    head = [h.lstrip('﻿') for h in next(rd)]
    i_id, i_a, i_p, i_q = head.index('樹籍身分證'), head.index('樹冠投影面數值'), head.index('緯度'), head.index('經度')
    for r in rd:
        a, b = r[i_p], r[i_q]                       # mislabelled columns: the larger value is the longitude
        lo, la = (a, b) if float(a or 0) > 100 else (b, a)
        yield r[i_id], r[i_a], lo, la


def r_tokyo():
    t = open(os.path.join(RAW, 'tokyo_raw', 'tokyo_gairoju.csv'), 'rb').read().decode('cp932')
    rd = csv.reader(io.StringIO(t))
    head = next(rd)
    ic, ix, iy = head.index('枝張(m)'), head.index('経度'), head.index('緯度')
    for n, r in enumerate(rd, 1):
        yield f'ku-{n}', r[ic], r[ix], r[iy]
    t = open(os.path.join(RAW, 'tokyo_raw', 'tokyo_tama_gairoju.csv'), 'rb').read().decode('utf-8-sig')
    rd = csv.reader(io.StringIO(t))
    head = next(rd)
    ic, ix, iy = head.index('width'), head.index('longitude'), head.index('latitude')
    for n, r in enumerate(rd, 1):
        yield f'tama-{n}', r[ic], r[ix], r[iy]


def r_wien():
    for r in csv.DictReader(open(os.path.join(RAW, 'wien_baum.csv'), encoding='utf-8')):
        yield r['OBJECTID'], r['KRONENDURCHMESSER'] + '|' + r['KRONENDURCHMESSER_TXT'], r['lon'], r['lat']


# ---- independent conversions
def numeric(factor=1.0):
    def f(s):
        try:
            v = float(s.strip())
        except ValueError:
            return None
        v *= factor
        return v if 0 < v <= 40 else None
    return f


def area(s):
    try:
        a = float(s.strip())
    except ValueError:
        return None
    if a <= 0:
        return None
    d = 2.0 * math.sqrt(a / math.pi)
    return d if d <= 40 else None


def label_mid(s):
    """Midpoint from the label text: 'a-b' / 'a to b' -> (a+b)/2, 'Up to b' -> b/2, 'Over a' / '>a' -> a."""
    m = re.match(r'^\s*(\d+)\s*(?:-|to)\s*(\d+)', s)
    if m:
        return (int(m.group(1)) + int(m.group(2))) / 2
    m = re.match(r'^\s*Up to\s*(\d+)', s)
    if m:
        return int(m.group(1)) / 2
    m = re.match(r'^\s*(?:Over|>)\s*(\d+)', s)
    if m:
        return float(m.group(1))
    return None


WIEN_ORDER = ['nicht bekannt', '0-3 m', '4-6 m', '7-9 m', '10-12 m', '13-15 m', '16-18 m', '19-21 m', '>21 m']


def wien(s):
    code, _, txt = s.partition('|')
    if not code.isdigit() or int(code) >= len(WIEN_ORDER) or WIEN_ORDER[int(code)] != txt:
        return None                              # code and label disagree -> unknown
    return label_mid(txt)


SPEC = {  # city: (canyon id column, raw reader, converter, kind, decimals of std coordinates)
    'berlin': ('src_id', r_berlin, numeric(), 'numeric', 7),
    'bordeaux': ('src_id', r_bordeaux, numeric(), 'numeric', 7),
    'camden': ('source_id', r_camden, numeric(), 'numeric', 7),
    'christchurch': ('source_id', r_christchurch, numeric(), 'numeric', 7),
    'dublin': ('source_id', r_dublin, label_mid, 'class', 7),
    'edinburgh': ('source_id', r_edinburgh, label_mid, 'class', 6),
    'hongkong': ('source_id', r_hongkong, numeric(), 'numeric', 6),
    'lacounty': ('source_id', r_lacounty, numeric(0.3048), 'numeric', 7),
    'lyon': ('src_id', r_lyon, numeric(), 'numeric', 7),
    'milano': ('source_id', r_milano, numeric(), 'numeric', 7),
    'saopaulo': ('source_id', r_saopaulo, numeric(), 'numeric', 7),
    'sydney': ('source_id', r_sydney, numeric(), 'numeric', 6),
    'taichung': ('source_id', r_taichung, area, 'numeric', 7),
    'tokyo': ('source_id', r_tokyo, numeric(), 'numeric', 6),
    'wien': ('OBJECTID', r_wien, wien, 'class', 8),
}


def verify(city):
    idcol, reader, conv, kind, nd = SPEC[city]
    path = os.path.join(CIT, f'{city}_crown.csv')
    if not os.path.exists(path):
        print(f'[{city}] no output file')
        return True
    with open(os.path.join(CIT, f'{city}_canyon.csv'), encoding='utf-8', newline='') as fh:
        rd = csv.reader(fh)
        head = next(rd)
        i_id, i_lon, i_lat = head.index(idcol), head.index('lon'), head.index('lat')
        can = [(r[i_id], r[i_lon], r[i_lat]) for r in rd]
    by_id, by_xy = defaultdict(Counter), defaultdict(Counter)
    for rid, crown, lo, la in reader():
        by_id[rid][crown] += 1
        if rid == '' and lo not in (None, '') and la not in (None, ''):
            by_xy[(f'{float(lo):.{nd}f}', f'{float(la):.{nd}f}')][crown] += 1
    with open(path, encoding='utf-8', newline='') as fh:
        rd = csv.reader(fh)
        ohead = next(rd)
        out = list(rd)
    err = Counter()
    if ohead != ['row', 'lon', 'lat', 'crown_m', 'crown_kind', 'crown_raw']:
        err['A header'] += 1
    prev = -1
    used = Counter()
    n_valid = 0
    for row, lon, lat, cm, ck, craw in out:
        row = int(row)
        if not (prev < row < len(can)):
            err['A row order/range'] += 1
        prev = row
        cid, clon, clat = can[row]
        if lon != clon or lat != clat:
            err['B lon/lat text'] += 1
        if cid != '':
            pool, key = by_id.get(cid), ('id', cid)
        else:
            k = (f'{float(clon):.{nd}f}', f'{float(clat):.{nd}f}')
            pool, key = by_xy.get(k), ('xy', k)
        if not pool or craw not in pool:
            err['C crown_raw not a raw value of this tree'] += 1
        used[(key, craw)] += 1
        exp = conv(craw)
        if ck != kind:
            err['D crown_kind'] += 1
        if exp is None:
            if cm != '':
                err['D crown_m should be blank'] += 1
        else:
            n_valid += 1
            if cm == '' or abs(float(cm) - exp) > 5.1e-5 or not (0 < float(cm) <= 40):
                err['D crown_m value'] += 1
    for (key, craw), n in used.items():
        pool = by_id.get(key[1]) if key[0] == 'id' else by_xy.get(key[1])
        if pool and n > pool[craw]:
            err['E raw value used more often than it exists'] += n - pool[craw]
    ok = not err
    print(f"[{city}] canyon rows {len(can)}, output rows {len(out)}, valid crown_m {n_valid}: "
          f"{'ALL CHECKS PASSED' if ok else 'FAILED ' + str(dict(err))}", flush=True)
    return ok


if __name__ == '__main__':
    res = [verify(c) for c in (sys.argv[1:] or sorted(SPEC))]
    sys.exit(0 if all(res) else 1)
