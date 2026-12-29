# -*- coding: utf-8 -*-
"""Public tree inventories of cities that are not among the 25 study cities: lon, lat, height (m). Read from the open data services of the cities; no map value is read here.
Heights given in classes take the class midpoint; the open top class takes its lower limit plus half the width of the class below. Feet are converted to metres."""
import io, os, re, sys, json, time, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); S.headers['User-Agent'] = 'urban-tree-chm-research/1.1'; S.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=16)); FT = 0.3048
OUT = 'work/fusion/inv'; os.makedirs(OUT, exist_ok=True)
def get(u, tmo=300, **p):
    err = None
    for a in range(5):
        try:
            r = S.get(u, params=p or None, timeout=tmo)
            if r.status_code == 200: return r
            err = r.status_code
        except requests.RequestException as e: err = repr(e)[:120]
        time.sleep(2 * (a + 1))
    raise RuntimeError(f'{u[:90]} {err}')
num = lambda s: pd.to_numeric(pd.Series(s).astype(str).str.replace(',', '.').str.strip(), errors='coerce')
def arc(u, fields, where='1=1', page=None):
    m = get(u, f='json').json(); n = get(u + '/query', where=where, returnCountOnly='true', f='json').json()['count']; k = min(page or 2000, m.get('maxRecordCount') or 1000); oid = m.get('objectIdField') or next((f['name'] for f in m['fields'] if f['type'] == 'esriFieldTypeOID'), 'OBJECTID'); ids = sorted(get(u + '/query', where=where, returnIdsOnly='true', f='json').json()['objectIds']); fl = ','.join(fields)
    def one(i):
        a = ids[i:i + k]; w = f'({where}) AND {oid} >= {a[0]} AND {oid} <= {a[-1]}'; j = get(u + '/query', where=w, outFields=fl, returnGeometry='true', outSR=4326, f='json', resultRecordCount=k).json()
        if 'features' not in j: raise RuntimeError(str(j)[:200])
        return [(q['geometry'].get('x'), q['geometry'].get('y')) + tuple(q['attributes'].get(x) for x in fields) for q in j['features'] if q.get('geometry')]
    with ThreadPoolExecutor(5) as ex: L = [r for b in ex.map(one, range(0, len(ids), k)) for r in b]
    return pd.DataFrame(L, columns=['lon', 'lat'] + list(fields)), n
def ods(base, ds, sel, where=None): return pd.read_csv(io.StringIO(get(f'https://{base}/api/explore/v2.1/catalog/datasets/{ds}/exports/csv', select=sel, delimiter=';', **({'where': where} if where else {})).content.decode('utf-8-sig')), sep=';', low_memory=False)
def pt(d, c='geo_point_2d'): q = d[c].astype(str).str.split(',', expand=True); return num(q[1]).values, num(q[0]).values
def classes(s, unit=1.0):
    """midpoint of classes such as '15-30', '6 tot 12 m', '<6 m', '> 24 m', '60+', 'De 3 a 6 m'"""
    def f(x):
        x = str(x); n = [float(v.replace(',', '.')) for v in re.findall(r'\d+(?:[.,]\d+)?', x)]
        if not n: return np.nan
        if len(n) >= 2: return (n[0] + n[1]) / 2 * unit
        if re.search(r'<|under|menos|t/m', x, re.I): return n[0] / 2 * unit
        if re.search(r'>|\+|over|≥|más|mas', x, re.I): return ('top', n[0])
        return n[0] * unit
    s = pd.Series(s).map(lambda x: '' if x is None or x != x else str(x)).astype(object); u = list(pd.unique(s)); m = {k: f(k) for k in u}; w = [v for v in (sorted(float(z.replace(',', '.')) for z in re.findall(r'\d+(?:[.,]\d+)?', k)) for k in u) if len(v) >= 2]; wid = max((b[1] - b[0] for b in w), default=6); return s.map({k: ((v[1] + wid / 2) * unit if isinstance(v, tuple) else v) for k, v in m.items()}).astype(float).values
def sanjose(): d, n = arc('https://geo.sanjoseca.gov/server/rest/services/OPN/OPN_OpenDataService/MapServer/510', ['HEIGHT']); return d.assign(h=num(d.HEIGHT) * FT)
def riverside(): d, n = arc('https://services.arcgis.com/Fu2oOWg1Aw7azh41/arcgis/rest/services/Street_Trees/FeatureServer/0', ['Height']); return d.assign(h=classes(d.Height, FT))
def siouxfalls(): d, n = arc('https://gis.siouxfalls.gov/arcgis/rest/services/Data/Trees/MapServer/10', ['Height', 'SiteType', 'RemovalYear']); return d.assign(h=num(d.Height) * FT)
def tempe(): d, n = arc('https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/Tempe_iTreeResults_TempeAZJuly2024_WebMap_WFL1/FeatureServer/0', ['Height']); return d.assign(h=classes(d.Height, FT))
def oakville(): d, n = arc('https://maps.oakville.ca/oakgis/rest/services/PGIS_BULK/Parks_Tree_Forestry/FeatureServer/0', ['HEIGHT', 'STATUS', 'STUMPING_DATE']); return d.assign(h=num(d.HEIGHT))
def nottingham(): d, n = arc('https://services.arcgis.com/yvqphKcf9bBSnjX1/arcgis/rest/services/Trees__NCC_Maintained_/FeatureServer/63', ['Height_m']); return d.assign(h=num(d.Height_m))
def rotterdam(): d, n = arc('https://services.arcgis.com/zP1tGdLpGvt2qNJ6/arcgis/rest/services/Droogtegevoelige_bomen_WUR_methode/FeatureServer/0', ['HOOGTE', 'BOOMSTATUS']); return d.assign(h=classes(d.HOOGTE))
def breda(): d, n = arc('https://services-eu1.arcgis.com/SgHNk1qzR4I13Wum/arcgis/rest/services/BMN_Bomen_GeoWeb_P/FeatureServer/0', ['HB_VAR_hoogteklasse', 'HB_ADM_typeeigenaar']); return d.assign(h=classes(d.HB_VAR_hoogteklasse))
def zwolle(): d, n = arc('https://gisservices.zwolle.nl/ArcGIS/rest/services/BOR_groen_wegen/FeatureServer/2', ['HOOGTE', 'BOOMSTATUS']); return d.assign(h=classes(d.HOOGTE))
def bratislava(): d, n = arc('https://services-eu1.arcgis.com/9TfFDKe8C35aqkPU/arcgis/rest/services/Inventarizácia_StromyZeleň_Ružinov_MAG/FeatureServer/0', ['VYS_S']); return d.assign(h=num(d.VYS_S))
def alcobendas(): d, n = arc('https://services-eu1.arcgis.com/WgZwkwkGbyIu2gle/arcgis/rest/services/arbolado/FeatureServer/0', ['altura']); return d.assign(h=classes(d.altura))
def maipu(): d, n = arc('https://services6.arcgis.com/dPivrbIaflr2oHb4/arcgis/rest/services/ARBOLADO___COBERTURA_WFL1/FeatureServer/0', ['ALTURA']); return d.assign(h=num(d.ALTURA))
def pereira(): d, n = arc('https://services7.arcgis.com/rj2OxTXNOhx8aSDc/arcgis/rest/services/Arbolado_Pereira/FeatureServer/0', ['altura']); return d.assign(h=num(d.altura))
def portland(): d, n = arc('https://services.arcgis.com/quVN97tn06YNGj9s/arcgis/rest/services/Park_Tree_Assessment/FeatureServer/0', ['TreeHeight']); return d.assign(h=num(d.TreeHeight) * FT)
def plano(): d, n = arc('https://services2.arcgis.com/1DyhsVa6rviDKn5t/arcgis/rest/services/Shade_Map_WSL1/FeatureServer/0', ['Tree_Height']); return d.assign(h=classes(d.Tree_Height, FT))
def hub(city, cnt, fields, f):
    Q = json.load(open('work/fusion/hub_height_layers.json')); u = [r[1] for r in Q if r[2] == cnt and city.lower() in str(r[5]).lower()][0].rstrip('/'); d, n = arc(u, fields); return d.assign(h=f(d))
def batonrouge(): return hub('Baton Rouge', 71374, ['HeightClass'], lambda d: classes(d.HeightClass, FT))
def tallahassee(): return hub('Tallahassee', 57914, ['EXACT_HGT', 'HEIGHT'], lambda d: np.where(num(d.EXACT_HGT) > 0, num(d.EXACT_HGT) * FT, classes(d.HEIGHT, FT)))
def lasvegas(): return hub('Las Vegas', 43764, ['HEIGHT'], lambda d: np.where(num(d.HEIGHT).notna(), num(d.HEIGHT) * FT, classes(d.HEIGHT, FT)))
def geelong(): d = ods('www.geelongdataexchange.com.au', 'plaprodplacestreepoints_prod', 'geo_point_2d,height,height_range'); x, y = pt(d); return pd.DataFrame(dict(lon=x, lat=y, h=num(d.height)))
def dortmund(): d = ods('open-data.dortmund.de', 'baumkataster', 'geo_point_2d,baumhoehe'); x, y = pt(d); return pd.DataFrame(dict(lon=x, lat=y, h=num(d.baumhoehe)))
def wuerzburg(): d = ods('opendata.wuerzburg.de', 'baumkataster_stadt_wuerzburg', 'geo_punkt,baumhoehe,baumtyp'); x, y = pt(d, 'geo_punkt'); return pd.DataFrame(dict(lon=x, lat=y, h=num(d.baumhoehe)))
def neuss(): d = ods('opendata.rhein-kreis-neuss.de', 'stadt-neuss-baumbestand', 'berechnung2,column_10'); x, y = pt(d, 'berechnung2'); return pd.DataFrame(dict(lon=x, lat=y, h=num(d.column_10)))
def tours(): d = ods('data.tours-metropole.fr', 'arbres-tours', 'geo_point_2d,hauteur,hauteur_mini,hauteur_maxi'); x, y = pt(d); return pd.DataFrame(dict(lon=x, lat=y, h=num(d.hauteur).fillna((num(d.hauteur_mini) + num(d.hauteur_maxi)) / 2)))
def ckan(base, ident): return get(f'{base}/api/3/action/package_show', id=ident).json()['result']['resources']
def belfast():
    r = [x for x in ckan('https://admin.opendatani.gov.uk', 'belfast-trees') if x['format'].upper() == 'CSV'][0]; d = pd.read_csv(io.BytesIO(get(r['url']).content), low_memory=False, encoding_errors='replace'); c = {k.upper(): k for k in d}; return pd.DataFrame(dict(lon=num(d[c['LONGITUDE']]), lat=num(d[c['LATITUDE']]), h=num(d[[k for k in d if 'HEIGHT' in k.upper()][0]])))
def cali():
    L = []
    for x in ckan('https://datos.cali.gov.co', 'censo-arboreo-de-santiago-de-cali'):
        if x['format'].upper() == 'CSV': b = get(x['url']).content; d = pd.read_csv(io.BytesIO(b), low_memory=False, encoding='utf-8-sig', encoding_errors='replace', sep=';' if b[:3000].count(b';') > b[:3000].count(b',') else ','); L.append(d)
    return L
def recife():
    r = [x for x in ckan('http://dados.recife.pe.gov.br', 'censo-arboreo')][0]; j = json.loads(get(r['url'], 900).content); P = [(f['geometry']['coordinates'][0], f['geometry']['coordinates'][1], f['properties']) for f in j['features'] if f.get('geometry')]; return P
FN = {k: v for k, v in list(globals().items()) if callable(v) and k in 'sanjose riverside siouxfalls tempe oakville nottingham rotterdam breda zwolle bratislava alcobendas maipu pereira portland plano batonrouge tallahassee lasvegas geelong dortmund wuerzburg neuss tours belfast cali recife'.split()}
