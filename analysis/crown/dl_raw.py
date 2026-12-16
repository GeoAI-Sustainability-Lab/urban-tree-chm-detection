"""Re-download the raw street-tree inventories of the crown cities (v23, item 11) exactly as served, with receipts.

Each file: URL, UTC time, HTTP status, bytes, SHA-256 -> <city>/RECEIPTS.jsonl. ArcGIS layers are paged as GeoJSON lines,
WFS layers as GeoJSON pages, files (CSV, ZIP) as served. Run: python3 -I dl_raw.py <city> [...]
"""
import sys, os, json, time, hashlib, urllib.parse
import requests
OUT = 'raw_inventories/data'
S = requests.Session(); S.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) tree-inventory-archive/1.0'})


def receipt(city, rec):
    with open(f'{OUT}/{city}/RECEIPTS.jsonl', 'a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def fetch(city, url, name, params=None, timeout=900):
    os.makedirs(f'{OUT}/{city}', exist_ok=True); p = f'{OUT}/{city}/{name}'
    for k in range(4):
        try:
            r = S.get(url, params=params, timeout=timeout, stream=True)
            h = hashlib.sha256(); n = 0
            with open(p + '.part', 'wb') as f:
                for ch in r.iter_content(1 << 20):
                    f.write(ch); h.update(ch); n += len(ch)
            if r.status_code == 200 and n > 0:
                os.replace(p + '.part', p)
                receipt(city, dict(file=name, url=r.url, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), status=r.status_code, bytes=n, sha256=h.hexdigest()))
                return p
            print(city, 'HTTP', r.status_code, url[:100], flush=True)
        except Exception as e:
            print(city, 'ERR', e, flush=True)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f'{city}: download failed {url}')


def arcgis(city, layer, name, where='1=1'):
    meta = S.get(layer, params={'f': 'json'}, timeout=120).json()
    maxrec = min(meta.get('maxRecordCount', 1000) or 1000, 2000)
    oid = next((f['name'] for f in meta['fields'] if f['type'] == 'esriFieldTypeOID'), 'OBJECTID')
    os.makedirs(f'{OUT}/{city}', exist_ok=True)
    json.dump(meta, open(f'{OUT}/{city}/{name}_layer_meta.json', 'w'), ensure_ascii=False)
    p = f'{OUT}/{city}/{name}.jsonl'; h = hashlib.sha256(); n = 0; offset = 0
    with open(p, 'w', encoding='utf-8') as fh:
        while True:
            for k in range(4):
                try:
                    d = S.get(layer + '/query', params={'f': 'geojson', 'where': where, 'outFields': '*', 'outSR': '4326', 'resultOffset': offset,
                                                        'resultRecordCount': maxrec, 'orderByFields': oid}, timeout=300).json(); break
                except Exception as e:
                    print(city, 'retry', e, flush=True); time.sleep(5 * (k + 1))
            feats = d.get('features', [])
            if not feats: break
            for f in feats:
                line = json.dumps(f, ensure_ascii=False) + '\n'; fh.write(line); h.update(line.encode()); n += 1
            offset += len(feats)
            if not d.get('properties', {}).get('exceededTransferLimit', len(feats) == maxrec): break
    receipt(city, dict(file=f'{name}.jsonl', url=layer, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), features=n, bytes=os.path.getsize(p),
                       sha256=h.hexdigest(), note='ArcGIS FeatureServer query, f=geojson, outSR=4326, paged by ' + oid))
    print(city, name, n, 'features', flush=True)


def wfs_pages(city, base, typename, name, step=50000, sortby=None):
    hits = S.get(base, params={'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature', 'TYPENAMES': typename, 'RESULTTYPE': 'hits'}, timeout=300).text
    import re
    total = int(re.search(r'numberMatched="(\d+)"', hits).group(1)); print(city, typename, 'total', total, flush=True)
    for start in range(0, total, step):
        prm = {'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature', 'TYPENAMES': typename, 'SRSNAME': 'EPSG:4326',
               'OUTPUTFORMAT': 'application/json', 'COUNT': step, 'STARTINDEX': start}
        if sortby: prm['SORTBY'] = sortby
        fetch(city, base, f'{name}_{start:07d}.json', params=prm, timeout=1800)


JOBS = {
    'berlin': lambda: [wfs_pages('berlin', 'https://gdi.berlin.de/services/wfs/baumbestand', f'baumbestand:{l}', l, sortby='gisid') for l in ('strassenbaeume', 'anlagenbaeume')],
    'camden': lambda: fetch('camden', 'https://opendata.camden.gov.uk/resource/csqp-kdss.csv', 'trees_in_camden.csv', params={'$limit': 200000}),
    'christchurch': lambda: arcgis('christchurch', 'https://gis.ccc.govt.nz/server/rest/services/OpenData/Tree/FeatureServer/0', 'ccc_trees'),
    'dublin': lambda: fetch('dublin', 'https://data.smartdublin.ie/dataset/9db57181-c6e7-4069-b9ec-d7d316ace784/resource/1ad731c9-4377-43c8-9d7f-942723a9e3cf/download/tree.shapefile.zip', 'tree.shapefile.zip'),
    'edinburgh': lambda: arcgis('edinburgh', 'https://services-eu1.arcgis.com/FgpikkYuSUOuITxp/arcgis/rest/services/Trees/FeatureServer/41', 'edinburgh_trees'),
    'hongkong': lambda: [arcgis('hongkong', f'https://portal.csdi.gov.hk/server/rest/services/common/{i}/FeatureServer/0', n)
                         for i, n in (('archsd_rcd_1629267205233_1276', 'archsd_slope_trees'), ('afcd_rcd_1728897424022_55263', 'afcd_recsite_trees'),
                                      ('dsd_rcd_1728458555477_44280', 'dsd_trees'))],
    'lacounty': lambda: arcgis('lacounty', 'https://services.arcgis.com/RmCCgQtiZLDCtblq/arcgis/rest/services/Public_Works_Road_Maintenance_Division_Tree_Inventory_(Public_View)/FeatureServer/0', 'lacdpw_trees'),
    'lyon': lambda: fetch('lyon', 'https://data.grandlyon.com/geoserver/metropole-de-lyon/ows', 'abrarbre.geojson',
                          params={'SERVICE': 'WFS', 'VERSION': '2.0.0', 'REQUEST': 'GetFeature', 'TYPENAMES': 'metropole-de-lyon:abr_arbres_alignement.abrarbre',
                                  'SRSNAME': 'EPSG:4326', 'OUTPUTFORMAT': 'application/json'}, timeout=1800),
    'saopaulo': lambda: fetch('saopaulo', 'https://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs', 'arvore_with_height.geojson',
                              params={'service': 'WFS', 'version': '1.0.0', 'request': 'GetFeature', 'typeName': 'geoportal:arvore', 'srsName': 'EPSG:4326',
                                      'outputFormat': 'application/json', 'cql_filter': 'qt_altura_arvore IS NOT NULL AND qt_altura_arvore > 0'}),
    'sydney': lambda: arcgis('sydney', 'https://services1.arcgis.com/cNVyNtjGVZybOQWZ/arcgis/rest/services/Trees/FeatureServer/0', 'sydney_trees'),
    'tokyo': lambda: [fetch('tokyo', f'https://www.opendata.metro.tokyo.lg.jp/kensetsu/{n}', n) for n in ('tokyo_gairoju.csv', 'tokyo_tama_gairoju.csv')],
    'wien': lambda: fetch('wien', 'https://data.wien.gv.at/daten/geo', 'BAUMKATOGD.json',
                          params={'service': 'WFS', 'request': 'GetFeature', 'version': '1.1.0', 'typeName': 'ogdwien:BAUMKATOGD', 'srsName': 'EPSG:4326',
                                  'outputFormat': 'json'}, timeout=1800),
}

if __name__ == '__main__':
    for c in sys.argv[1:]:
        t = time.time()
        try:
            JOBS[c](); print(c, 'DONE', round(time.time() - t), 's', flush=True)
        except Exception as e:
            print(c, 'FAILED', e, flush=True)
