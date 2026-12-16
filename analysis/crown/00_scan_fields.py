#!/usr/bin/env python3 -I
"""Step 0 - list every attribute name found in every raw tree download (CSV, JSON/GeoJSON, JSON-lines,
shapefile DBF, and files inside ZIP archives) and flag names that could hold a crown dimension.

Read-only.  Usage:  python3 -I 00_scan_fields.py [ROOT]  > scan_fields.log

The flag is a deliberately broad multilingual pattern (crown / spread / canopy / couronne / houppier /
Krone / chioma / copa / corona / kroon / capcada / 樹冠 / 枝張 / radius / rayon / csr ...).  A flagged name is
only a candidate: meaning and unit are verified separately (01_profile_crown.py).
"""
import csv, glob, io, json, os, re, struct, sys, zipfile

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'data_root'
RAW = os.path.join(ROOT, 'dl', 'cities')
csv.field_size_limit(10 ** 9)

PAT = re.compile(r'(?i)crown|spread|canop|couronn|houppier|kron|chiom|copa|coron|kroon|cap[cç]ad|樹冠|树冠|冠|枝張|枝张|'
                 r'radius|rayon|raggio|radio|\bcsr\b|projec|proiez|proyec|envergure|ampiezza|breedte|durchm|diam')


def flag(names):
    return [n for n in names if PAT.search(n)]


def sniff_delim(head):
    return max([';', ',', '\t', '|'], key=lambda d: head.count(d))


def csv_header(raw_bytes):
    for enc in ('utf-8-sig', 'cp932', 'latin-1'):
        try:
            txt = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = txt.split('\n', 1)[0]
    first = first.lstrip('﻿')
    return next(csv.reader(io.StringIO(first), delimiter=sniff_delim(first)))


def dbf_fields(fh):
    """Read field names straight from a dBase header (no dependency on GDAL)."""
    hdr = fh.read(32)
    nrec, hlen = struct.unpack('<xxxxIH', hdr[:10])
    names = []
    while True:
        d = fh.read(32)
        if not d or d[0] == 0x0D:
            break
        names.append(d[:11].split(b'\x00', 1)[0].decode('latin-1'))
    return nrec, names


def json_keys(path_or_fh, name):
    """Union of property keys in a GeoJSON FeatureCollection, an ArcGIS JSON, or JSON-lines file."""
    keys, n = {}, 0
    if name.endswith('.jsonl'):
        fh = open(path_or_fh, encoding='utf-8') if isinstance(path_or_fh, str) else io.TextIOWrapper(path_or_fh, 'utf-8')
        for line in fh:
            if not line.strip():
                continue
            p = json.loads(line).get('properties') or {}
            n += 1
            for k in p:
                keys[k] = keys.get(k, 0) + (p[k] not in (None, ''))
        return n, keys, 'jsonl'
    d = json.load(open(path_or_fh, encoding='utf-8')) if isinstance(path_or_fh, str) else json.load(path_or_fh)
    if isinstance(d, dict) and isinstance(d.get('features'), list):
        for f in d['features']:
            p = f.get('properties') or f.get('attributes') or {}
            n += 1
            for k in p:
                keys[k] = keys.get(k, 0) + (p[k] not in (None, ''))
        return n, keys, 'features'
    return 0, {}, 'other-json'


def report(label, n, names, filled=None):
    fl = flag(names)
    print(f'\n### {label}\n    records: {n}   fields ({len(names)}): {", ".join(names)}')
    if fl:
        if filled:
            print('    CANDIDATE crown-like fields: ' + ', '.join(f'{k} (non-empty in {filled[k]})' for k in fl))
        else:
            print('    CANDIDATE crown-like fields: ' + ', '.join(fl))
    else:
        print('    candidate crown-like fields: none')


def scan_file(path, label):
    low = path.lower()
    try:
        if low.endswith('.csv'):
            with open(path, 'rb') as fh:
                head = fh.read(200000)
            n = sum(1 for _ in open(path, 'rb')) - 1
            report(label, n, csv_header(head))
        elif low.endswith('.dbf'):
            with open(path, 'rb') as fh:
                n, names = dbf_fields(fh)
            report(label, n, names)
        elif low.endswith(('.jsonl', '.geojson', '.json')):
            if os.path.getsize(path) < 200000:      # metadata / test snippets, not tree tables
                return
            n, keys, kind = json_keys(path, low)
            if kind == 'other-json':
                print(f'\n### {label}\n    (JSON without a feature list - skipped)')
            else:
                report(label, n, list(keys), keys)
        elif low.endswith('.zip'):
            with zipfile.ZipFile(path) as z:
                for zi in z.infolist():
                    zl = zi.filename.lower()
                    lab = f'{label} :: {zi.filename}'
                    if zl.endswith('.dbf'):
                        with z.open(zi) as fh:
                            n, names = dbf_fields(fh)
                        report(lab, n, names)
                    elif zl.endswith('.csv'):
                        with z.open(zi) as fh:
                            head = fh.read(200000)
                        report(lab, zi.file_size and '(zipped; rows not counted)', csv_header(head))
                    elif zl.endswith(('.json', '.geojson')):
                        with z.open(zi) as fh:
                            n, keys, kind = json_keys(fh, zl)
                        report(lab, n, list(keys), keys)
                    else:
                        print(f'\n### {lab}\n    (not a table: {zi.file_size} bytes)')
    except Exception as e:          # keep scanning; report what could not be read
        print(f'\n### {label}\n    !! could not be read: {type(e).__name__}: {e}')


targets = []
for d in sorted(glob.glob(os.path.join(RAW, '*_raw'))):
    for dp, _, fns in os.walk(d):
        for fn in sorted(fns):
            targets.append(os.path.join(dp, fn))
targets += [os.path.join(RAW, 'paris_arbres.csv'), os.path.join(RAW, 'vancouver_trees.csv'),
            os.path.join(RAW, 'wien_baum.csv'), os.path.join(ROOT, 'dl', 'TaipeiTree.csv'),
            os.path.join(ROOT, 'dl', 'TaipeiParkTree.csv'), os.path.join(ROOT, 'dl', 'taichung_mainroad.csv')]
for p in targets:
    if p.lower().endswith(('.csv', '.dbf', '.jsonl', '.geojson', '.json', '.zip')):
        scan_file(p, os.path.relpath(p, ROOT))
