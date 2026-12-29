# -*- coding: utf-8 -*-
"""Title, publisher, licence and date of the 31 further inventories, read from the metadata of their open data services. Writes sources56.json and sources56.log."""
import json, re, time, html, requests
from concurrent.futures import ThreadPoolExecutor
OUT = 'work/fusion'; S = requests.Session(); S.headers['User-Agent'] = 'urban-tree-chm-research/1.1'
def get(u, **p):
    e = None
    for a in range(3):
        try:
            r = S.get(u, params=p or None, timeout=60)
            if r.status_code == 200: return r
            e = r.status_code
        except requests.RequestException as x: e = repr(x)[:100]
        time.sleep(1.5 * (a + 1))
    raise RuntimeError(f'{u[:90]} {e}')
txt = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', str(s or '')))).strip()
day = lambda ms: time.strftime('%Y-%m-%d', time.gmtime(ms / 1000)) if ms else None
def item(i): j = get(f'https://www.arcgis.com/sharing/rest/content/items/{i}', f='json').json(); return dict(title=j.get('title'), owner=j.get('owner'), credits=txt(j.get('accessInformation')), licence=txt(j.get('licenseInfo'))[:400], modified=day(j.get('modified')), item=i, snippet=txt(j.get('snippet'))[:200])
def arc(u):
    m = get(u, f='json').json(); o = dict(layer=m.get('name'), copyright=txt(m.get('copyrightText')), edited=day((m.get('editingInfo') or {}).get('lastEditDate')), url=u); i = m.get('serviceItemId'); base = u.rsplit('/', 1)[0]
    if not i: i = get(base, f='json').json().get('serviceItemId')
    o['items'] = [item(i)] if i else []
    j = get('https://www.arcgis.com/sharing/rest/search', q=f'url:"{base}"', num=10, f='json').json(); o['items'] += [item(r['id']) for r in j.get('results', []) if r['id'] != i][:5]; return o
def ods(b, d): j = get(f'https://{b}/api/explore/v2.1/catalog/datasets/{d}').json()['metas']; k = j['default']; return dict(title=k.get('title'), owner=k.get('publisher'), licence=k.get('license'), licence_url=k.get('license_url'), modified=k.get('modified') or k.get('data_processed'), url=f'https://{b}/explore/dataset/{d}/', references=k.get('references'))
def ckan(b, i): j = get(f'{b}/api/3/action/package_show', id=i).json()['result']; return dict(title=j.get('title'), owner=(j.get('organization') or {}).get('title'), licence=j.get('license_title') or j.get('license_id'), licence_url=j.get('license_url'), modified=j.get('metadata_modified'), url=f'{b}/dataset/{i}', extras={e['key']: e['value'] for e in j.get('extras', []) if any(k in e['key'].lower() for k in ('licen', 'publisher', 'modified'))})
def ckfind(b, q): j = get(f'{b}/api/3/action/package_search', q=q, rows=8).json()['result']['results']; return dict(found=[dict(name=x['name'], title=x.get('title'), licence=x.get('license_title'), owner=(x.get('organization') or {}).get('title'), modified=x.get('metadata_modified'), res=[r.get('license') for r in x.get('resources', [])][:3]) for x in j])
A = 'https://services.arcgis.com'; JOB = dict(
 sanjose=lambda: arc('https://geo.sanjoseca.gov/server/rest/services/OPN/OPN_OpenDataService/MapServer/510'), sanjose_ckan=lambda: ckfind('https://data.sanjoseca.gov', 'street tree'), riverside=lambda: arc(f'{A}/Fu2oOWg1Aw7azh41/arcgis/rest/services/Street_Trees/FeatureServer/0'), siouxfalls=lambda: arc('https://gis.siouxfalls.gov/arcgis/rest/services/Data/Trees/MapServer/10'), tempe=lambda: arc(f'{A}/lQySeXwbBg53XWDi/arcgis/rest/services/Tempe_iTreeResults_TempeAZJuly2024_WebMap_WFL1/FeatureServer/0'), oakville=lambda: arc('https://maps.oakville.ca/oakgis/rest/services/PGIS_BULK/Parks_Tree_Forestry/FeatureServer/0'), nottingham=lambda: arc(f'{A}/yvqphKcf9bBSnjX1/arcgis/rest/services/Trees__NCC_Maintained_/FeatureServer/63'),
 rotterdam=lambda: arc(f'{A}/zP1tGdLpGvt2qNJ6/arcgis/rest/services/Droogtegevoelige_bomen_WUR_methode/FeatureServer/0'), breda=lambda: arc('https://services-eu1.arcgis.com/SgHNk1qzR4I13Wum/arcgis/rest/services/BMN_Bomen_GeoWeb_P/FeatureServer/0'), zwolle=lambda: arc('https://gisservices.zwolle.nl/ArcGIS/rest/services/BOR_groen_wegen/FeatureServer/2'), bratislava=lambda: arc('https://services-eu1.arcgis.com/9TfFDKe8C35aqkPU/arcgis/rest/services/Inventarizácia_StromyZeleň_Ružinov_MAG/FeatureServer/0'), alcobendas=lambda: arc('https://services-eu1.arcgis.com/WgZwkwkGbyIu2gle/arcgis/rest/services/arbolado/FeatureServer/0'), maipu=lambda: arc('https://services6.arcgis.com/dPivrbIaflr2oHb4/arcgis/rest/services/ARBOLADO___COBERTURA_WFL1/FeatureServer/0'),
 pereira=lambda: arc('https://services7.arcgis.com/rj2OxTXNOhx8aSDc/arcgis/rest/services/Arbolado_Pereira/FeatureServer/0'), plano=lambda: arc('https://services2.arcgis.com/1DyhsVa6rviDKn5t/arcgis/rest/services/Shade_Map_WSL1/FeatureServer/0'), batonrouge=lambda: arc(f'{A}/KYvXadMcgf0K1EzK/arcgis/rest/services/Tree_Inventory_Map1/FeatureServer/7'), tallahassee=lambda: arc('https://cotinter.leoncountyfl.gov/cotinter/rest/services/Vector/COT_Cityworks_Trees_D_SP/MapServer/0'), lasvegas=lambda: arc('https://services1.arcgis.com/F1v0ufATbBQScMtY/arcgis/rest/services/CLV_Tree_Sites/FeatureServer/0'), victoria=lambda: arc('https://maps.victoria.ca/server/rest/services/OpenData/OpenData_Parks/MapServer/15'),
 geelong=lambda: ods('www.geelongdataexchange.com.au', 'plaprodplacestreepoints_prod'), dortmund=lambda: ods('open-data.dortmund.de', 'baumkataster'), wuerzburg=lambda: ods('opendata.wuerzburg.de', 'baumkataster_stadt_wuerzburg'), neuss=lambda: ods('opendata.rhein-kreis-neuss.de', 'stadt-neuss-baumbestand'), tours=lambda: ods('data.tours-metropole.fr', 'arbres-tours'), strasbourg=lambda: ods('data.strasbourg.eu', 'patrimoine_arbore'), rennes=lambda: ods('data.rennesmetropole.fr', 'arbre'), toulouse=lambda: ods('data.toulouse-metropole.fr', 'arbres-urbains'),
 belfast=lambda: ckan('https://admin.opendatani.gov.uk', 'belfast-trees'), cali=lambda: ckan('https://datos.cali.gov.co', 'censo-arboreo-de-santiago-de-cali'), recife=lambda: ckan('http://dados.recife.pe.gov.br', 'censo-arboreo'), pittsburgh=lambda: ckfind('https://data.wprdc.org', 'city trees'), leipzig=lambda: ckfind('https://opendata.leipzig.de', 'baumkataster'))
def one(k):
    try: return k, JOB[k]()
    except Exception as e: return k, dict(error=repr(e)[:300])
if __name__ == '__main__':
    with ThreadPoolExecutor(6) as ex: R = dict(ex.map(one, JOB))
    json.dump(R, open(f'{OUT}/sources56.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False)[:14000])
