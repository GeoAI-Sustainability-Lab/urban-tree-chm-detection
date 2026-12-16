"""v23 item 11: crown detection function from per-tree crown diameters of the re-downloaded raw inventories.

For each crown city: join the raw crown field to the analysis population (vlib.load rules: height 1-40 m, both CHM values,
non-tree records removed) by the inventory identifier used in the standardised tables, fit an increasing isotonic regression of
CHM detection (window max >= 2 m) on the per-tree crown diameter, subtract the city's gap-midpoint rate g with the Abbott
correction p' = (p - g) / (1 - g), and read the crown diameter at 50 % and 90 % adjusted detection. The v22 values (crown-class
midpoints, register S24.crown_adj) are listed for comparison.
"""
import sys, os, json, math, io, csv, zipfile, collections
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, './verify')
from vlib import nontree_mask  # noqa
RAW = 'raw_inventories/data'
CAN = 'project/results/cities'
F = json.load(open('./outputs/verified_facts.json'))['facts']
ADJ = F['S24.crown_adj']['value']; GSD = F['S24.crown_gsd']['value']['per_city']


def num(x):
    try:
        v = float(x); return v if math.isfinite(v) else np.nan
    except Exception:
        return np.nan


def jl(p):
    return [json.loads(l)['properties'] for l in open(p, encoding='utf-8')]


def cls_mid(s):
    """midpoint of a class label such as '9-12m (Diameter)', '4-6 m', '3 to 6 meters', 'Up to 3 meters', 'Over 12 meters', '>21 m'"""
    if s is None: return np.nan
    t = str(s).lower().replace('meters', '').replace('metres', '').replace('(diameter)', '').replace('m', ' ').strip()
    import re
    n = [float(v) for v in re.findall(r'\d+(?:\.\d+)?', t)]
    if not n: return np.nan
    if t.startswith('up to') or t.startswith('<'): return n[0] / 2
    if t.startswith('over') or t.startswith('>'): return n[0] + 1.5
    return (n[0] + n[1]) / 2 if len(n) >= 2 else n[0]


def raw_crowns(c):
    """DataFrame(id, crown_m, kind) from the raw inventory as served"""
    if c == 'christchurch':
        P = jl(f'{RAW}/christchurch/ccc_trees.jsonl'); return pd.DataFrame({'id': [str(p['TreeID']) for p in P], 'crown_m': [num(p.get('CrownSpread')) for p in P]}), 'numeric'
    if c == 'sydney':
        P = jl(f'{RAW}/sydney/sydney_trees.jsonl'); return pd.DataFrame({'id': [str(p['asset_id']) for p in P], 'crown_m': [num(p.get('TreeCanopyNS')) for p in P]}), 'numeric'
    if c == 'camden':
        D = pd.read_csv(f'{RAW}/camden/trees_in_camden.csv', dtype=str); return pd.DataFrame({'id': D.identifier.astype(str), 'crown_m': D.spread_in_metres.map(num)}), 'numeric'
    if c == 'lyon':
        P = [f['properties'] for f in json.load(open(f'{RAW}/lyon/abrarbre.geojson'))['features']]
        return pd.DataFrame({'id': [str(p['gid']) for p in P], 'crown_m': [num(p.get('diametrecouronne_m')) for p in P]}), 'numeric'
    if c == 'saopaulo':
        P = [f['properties'] for f in json.load(open(f'{RAW}/saopaulo/arvore_with_height.geojson'))['features']]
        return pd.DataFrame({'id': [str(p['cd_identificador']) for p in P], 'crown_m': [num(p.get('qt_diametro_copa')) for p in P]}), 'numeric'
    if c == 'bordeaux':
        D = pd.read_csv('raw_inventories/bordeaux/ec_arbre_p.csv', sep=';', dtype=str)
        return pd.DataFrame({'id': D.gid.astype(str), 'crown_m': D.diametre_couronne.map(num)}), 'numeric'
    if c == 'hongkong':
        a = jl(f'{RAW}/hongkong/archsd_slope_trees.jsonl'); b = jl(f'{RAW}/hongkong/afcd_recsite_trees.jsonl'); d = jl(f'{RAW}/hongkong/dsd_trees.jsonl')
        ids = ['ARCHSD-' + str(p.get('TMCP_ID') or p.get('OBJECTID')) for p in a] + ['AFCD-' + str(p.get('TMCP_Tree_ID') or p.get('Department_Tree_ID')) for p in b] + \
              ['DSD-' + str(p.get('TMCP_Tree_ID') or p.get('Department_Tree_ID')) for p in d]
        cr = [num(p.get('CROWN')) for p in a] + [num(p.get('Crown_Spread_m')) for p in b] + [num(p.get('Crown_Spread_M')) for p in d]
        return pd.DataFrame({'id': ids, 'crown_m': cr}), 'numeric'
    if c == 'taichung':
        D = pd.read_csv('raw_inventories/Taiwan_StreetTree_OpenData_20261103/raw/taichung_main_road_trees_108167.csv', dtype=str,
                        encoding='utf-8-sig', on_bad_lines='skip', engine='python')
        D.columns = [x.replace('﻿', '') for x in D.columns]
        A = D['樹冠投影面數值'].map(num)
        return pd.DataFrame({'id': D['樹籍身分證'].astype(str), 'crown_m': 2 * np.sqrt(A / np.pi)}), 'area'
    if c == 'tokyo':
        t = open(f'{RAW}/tokyo/tokyo_gairoju.csv', 'rb').read().decode('cp932')
        r1 = [(f'ku-{i + 1}', num(r['枝張(m)'])) for i, r in enumerate(csv.DictReader(io.StringIO(t)))]
        t = open(f'{RAW}/tokyo/tokyo_tama_gairoju.csv', 'rb').read().decode('utf-8-sig')
        r2 = [(f'tama-{i + 1}', num(r['width'])) for i, r in enumerate(csv.DictReader(io.StringIO(t)))]
        D = pd.DataFrame(r1 + r2, columns=['id', 'crown_m']); return D, 'numeric'
    if c == 'edinburgh':
        P = jl(f'{RAW}/edinburgh/edinburgh_trees.jsonl'); return pd.DataFrame({'id': [str(p.get('PrimaryKey') or '') for p in P], 'crown_m': [cls_mid(p.get('Spread')) for p in P]}), 'class'
    if c == 'dublin':
        import shapefile
        r = shapefile.Reader(f'{RAW}/dublin/shp/294202416244734pt.shp'); fl = [f[0] for f in r.fields[1:]]
        R = [dict(zip(fl, x)) for x in r.records()]
        return pd.DataFrame({'id': [str(x['Ref']) for x in R], 'crown_m': [cls_mid(x['Spread']) for x in R]}), 'class'
    if c == 'wien':
        P = [f['properties'] for f in json.load(open(f'{RAW}/wien/BAUMKATOGD.json'))['features']]
        return pd.DataFrame({'id': [str(p['BAUM_ID']) for p in P], 'oid': [str(p['OBJECTID']) for p in P],
                             'crown_m': [cls_mid(p.get('KRONENDURCHMESSER_TXT')) if p.get('KRONENDURCHMESSER') not in (0, None) else np.nan for p in P]}), 'class'
    if c == 'lacounty':
        P = jl(f'{RAW}/lacounty/lacdpw_trees.jsonl'); return P, 'pending'
    if c == 'berlin':
        rows = []
        for fn in sorted(os.listdir(f'{RAW}/berlin')):
            if fn.endswith('.json'):
                for f in json.load(open(f'{RAW}/berlin/{fn}'))['features']:
                    p = f['properties']; k = num(p.get('kronedurch'))
                    rows.append((str(p.get('gisid')), k if k and k > 0 else np.nan))
        return pd.DataFrame(rows, columns=['id', 'crown_m']), 'numeric'
    raise KeyError(c)


def population(c):
    if c == 'berlin':
        import gzip
        b = open(f'{CAN}/berlin_canyon.csv.gz.part00', 'rb').read() + open(f'{CAN}/berlin_canyon.csv.gz.part01', 'rb').read()
        T = pd.read_csv(io.BytesIO(gzip.decompress(b)), low_memory=False)
    else:
        T = pd.read_csv(f'{CAN}/{c}_canyon.csv.gz', low_memory=False)
    T = T[T.height_m.between(1, 40) & T.v1_max5.notna() & T.v2_max5.notna()].copy()
    if 'species' in T: T = T[~nontree_mask(T.species)].copy()
    idc = 'source_id' if 'source_id' in T else ('src_id' if 'src_id' in T else 'BAUM_ID')
    T['id'] = T[idc].astype(str)
    return T


def crossing(x, y, level):
    """smallest x at which the increasing step/linear curve y(x) reaches level (linear between fitted points)"""
    if y[0] >= level: return float(x[0]), 'left'
    for i in range(1, len(x)):
        if y[i] >= level:
            x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
            return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else float(x1), 'ok'
    return np.nan, 'not_reached'


def analyse(c):
    R, kind = raw_crowns(c)
    T = population(c)
    if c == 'wien':
        R = R.drop(columns=['oid'])
    R = R.drop_duplicates('id')
    D = T.merge(R, on='id', how='left')
    ok = D.crown_m.between(0.01, 40)
    D = D[ok]
    g = ADJ['per_city'][c]['gap_5px'] if c in ADJ['per_city'] else GSD.get(c, {}).get('gap_5px')
    out = dict(city=c, kind=kind, n_pop=int(len(T)), n_crown=int(len(D)), coverage=float(len(D) / len(T)) if len(T) else np.nan, g=g,
               median_crown=float(D.crown_m.median()))
    for v in ('v1', 'v2'):
        det = (D[f'{v}_max5'] >= 2).astype(float).values; x = D.crown_m.values
        o = np.argsort(x, kind='mergesort'); xs, ds = x[o], det[o]
        ux, inv = np.unique(xs, return_inverse=True)
        w = np.bincount(inv); m = np.bincount(inv, weights=ds) / w
        iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(ux, m, sample_weight=w).predict(ux)
        out[f'{v}_det'] = float(det.mean())
        out[f'{v}_c50_raw'], out[f'{v}_c50_raw_flag'] = crossing(ux, iso, 0.5)
        if g is not None:
            adj = np.clip((iso - g) / (1 - g), 0, 1)
            out[f'{v}_c50_adj'], out[f'{v}_c50_adj_flag'] = crossing(ux, adj, 0.5)
            out[f'{v}_c90_adj'], out[f'{v}_c90_adj_flag'] = crossing(ux, adj, 0.9)
    pc = ADJ['per_city'].get(c, {})
    out['v22_c50_adj_bins'] = (ADJ.get('c50_adj') or {}).get(c) if isinstance(ADJ.get('c50_adj'), dict) else pc.get('c50_adj')
    out['v22_c50_raw_bins'] = GSD.get(c, {}).get('c50')
    return out


if __name__ == '__main__':
    res = []
    for c in sys.argv[1:]:
        try:
            r = analyse(c); res.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print(c, 'FAILED', e, flush=True)
    json.dump(res, open('raw_inventories/crown_pertree_results.json', 'w'), ensure_ascii=False, indent=1)
