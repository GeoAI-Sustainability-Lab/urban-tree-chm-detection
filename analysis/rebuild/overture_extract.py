"""Extract Overture Maps buildings (release 2026-11-18.0) around the analysis trees of each city.
Keeps footprints whose bbox lower-left falls in a 0.01-degree cell that holds trees or neighbours one.
Usage: python3 -I overture_extract.py <data_root> <city> [<city> ...]"""
import os, sys, time, json, hashlib, urllib.request, urllib.parse, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, duckdb
REL = '2026-11-18.0'; BASE = 'https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com'; PRE = f'release/{REL}/theme=buildings/type=building/'
D = sys.argv[1]; OUT = os.path.join(D, 'dl', 'overture_20261118')
def keys():
    k, tok = [], None
    while True:
        u = f'{BASE}/?list-type=2&prefix={PRE}&max-keys=1000' + (f'&continuation-token={urllib.parse.quote(tok)}' if tok else '')
        x = ET.fromstring(urllib.request.urlopen(u, timeout=60).read()); ns = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
        k += [e.text for e in x.findall('.//s:Key', ns)]; t = x.find('s:NextContinuationToken', ns); tok = t.text if t is not None else None
        if not tok: return [z for z in k if z.endswith('.parquet')]
def trees(c):
    if c == 'taipei':
        import pyproj
        T = pd.read_csv(os.path.join(D, 'trees_canyon.csv.gz'), usecols=['TWD97X', 'TWD97Y'])
        lon, lat = pyproj.Transformer.from_crs(3826, 4326, always_xy=True).transform(T.TWD97X.values, T.TWD97Y.values)
        return np.asarray(lon), np.asarray(lat)
    T = pd.read_csv(os.path.join(D, 'cities', f'{c}_canyon.csv.gz'), usecols=['lon', 'lat'])
    return T.lon.values, T.lat.values
U = [f'{BASE}/{k}' for k in keys()]; print('files', len(U), flush=True)
for c in sys.argv[2:]:
    pq = os.path.join(OUT, f'{c}.parquet')
    if os.path.exists(pq): print(c, 'exists'); continue
    lon, lat = trees(c); cx = np.floor(lon / 0.01).astype(int); cy = np.floor(lat / 0.01).astype(int)
    cells = set(zip(cx.tolist(), cy.tolist())); cells |= {(x + i, y + j) for x, y in list(cells) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    x0, x1, y0, y1 = lon.min() - 0.02, lon.max() + 0.02, lat.min() - 0.02, lat.max() + 0.02
    con = duckdb.connect(); px = os.environ.get('HTTPS_PROXY', '')
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    if px: con.execute(f"SET http_proxy='{px}'")
    ca = os.environ.get('SSL_CERT_FILE', '')
    if os.path.exists(ca): con.execute(f"SET ca_cert_file='{ca}'")
    con.execute('CREATE TABLE cells(cx INTEGER, cy INTEGER)'); con.executemany('INSERT INTO cells VALUES (?,?)', list(cells))
    t0 = time.time(); tmp = pq + '.tmp'
    con.execute(f"""COPY (SELECT id, height, num_floors, subtype, class, sources[1].dataset AS src, ST_AsWKB(geometry) AS wkb
        FROM (SELECT *, CAST(floor(bbox.xmin/0.01) AS INTEGER) AS cx, CAST(floor(bbox.ymin/0.01) AS INTEGER) AS cy FROM read_parquet(?)
              WHERE bbox.xmin > {x0} AND bbox.xmax < {x1} AND bbox.ymin > {y0} AND bbox.ymax < {y1}) b JOIN cells USING (cx, cy))
        TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)""", [U])
    os.rename(tmp, pq)
    n = con.execute(f"SELECT count(*), avg((height IS NOT NULL)::INT), avg((num_floors IS NOT NULL)::INT) FROM '{pq}'").fetchone()
    h = hashlib.sha256(open(pq, 'rb').read()).hexdigest()
    rec = dict(city=c, release=REL, file=os.path.basename(pq), bytes=os.path.getsize(pq), sha256=h, n_buildings=int(n[0]), share_height=float(n[1] or 0),
               share_floors=float(n[2] or 0), bbox=[x0, y0, x1, y1], cells=len(cells), seconds=round(time.time() - t0))
    open(os.path.join(OUT, 'RECEIPTS.jsonl'), 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True)
