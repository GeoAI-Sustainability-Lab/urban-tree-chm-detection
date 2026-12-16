# -*- coding: utf-8 -*-
"""Reference tables of CHM v2 detection by genus and species (full versions of Tables D7 and D8) from the register (facts S27.*).
Writes outputs/taxa_reference/{genera,species,genus_by_city,species_by_city,names}.csv and
outputs/taxa_reference/CHM_detection_by_taxon_reference.xlsx (same tables, one sheet each, with a README sheet).
usage: python3 code/taxa_reference_tables.py"""
import os, json
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = {k: v['value'] for k, v in json.load(open(os.path.join(ROOT, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts'].items()}
G, S, CR, NM = F['S27.genus'], F['S27.species'], F['S27.crown']['genus'], F['S27.names']
CITY = F['S1.city']
OUT = os.path.join(ROOT, 'outputs', 'taxa_reference'); os.makedirs(OUT, exist_ok=True)


HAB = dict(D='deciduous', E='evergreen', S='semi-deciduous', U='unclassified')


def habit(h):
    k = max(h, key=h.get) if isinstance(h, dict) and h else None
    return f"{HAB.get(k, k)} ({h[k]:.0%})" if k else ''


def table(D, crown=None):
    rows = []
    for t, v in sorted(D.items(), key=lambda kv: -kv[1]['O']):
        c = v['comp']; pcs = [r['det'] for r in v['per_city'].values() if r['n'] >= 200]
        r = {'taxon': t, 'trees': v['n'], 'cities_ge200': v['n_cities_200'], 'detection_v2': v['O'], 'detection_v1': v['det_v1'],
             'detection_v2_trees_ge8m': v['det_ge8'], 'trees_ge8m': v['n_ge8'], 'height_median_m': v['height_median'], 'share_ge8m': v['share_ge8'],
             'city_min_detection': min(pcs) if pcs else None, 'city_max_detection': max(pcs) if pcs else None, 'top_city': CITY[v['top_city']]['name'],
             'top_city_share': v['top_share'], 'palm': bool(v['palm']), 'leaf_habit': habit(v['habit']), 'share_deciduous_leafoff': v['lodec'], 'share_sunside_flag': v['sun'],
             'E0_other_trees_pooled': v['E'][0], 'E1_other_trees_same_cities': v['E'][1],
             'city_pp': 100 * c['city'], 'height_class_pp': 100 * c['size'], 'season_pp': 100 * c['season'], 'shadow_pp': 100 * c['shadow'], 'remaining_pp': 100 * c['form'],
             'city_pp_height_first': 100 * v['size_first']['city'], 'height_class_pp_height_first': 100 * v['size_first']['size']}
        if crown is not None:
            r['remaining_pp_height_classes_crown_cities'] = 100 * crown[t]['form_height'] if t in crown else None
            r['remaining_pp_crown_classes_crown_cities'] = 100 * crown[t]['form_crown'] if t in crown else None
            r['crown_median_m_crown_cities'] = crown[t]['crown_median'] if t in crown else None
        rows.append(r)
    return pd.DataFrame(rows)


def by_city(D):
    rows = []
    for t, v in D.items():
        for c, r in v['per_city'].items():
            if r['n'] >= 200:
                rows.append({'taxon': t, 'city': CITY[c]['name'], 'trees': r['n'], 'detection_v2': r['det'], 'detection_v2_trees_ge8m': r.get('det_ge8')})
    return pd.DataFrame(rows).sort_values(['taxon', 'detection_v2'], ascending=[True, False])


TG, TS = table(G, CR), table(S)
GC, SC = by_city(G), by_city(S)
NC = pd.read_csv(os.path.join(ROOT, 'outputs', 'taxa_names.csv'), keep_default_na=False)      # written by verify/verify_26b_names.py
for name, d in (('genera', TG), ('species', TS), ('genus_by_city', GC), ('species_by_city', SC), ('names', NC)):
    d.to_csv(os.path.join(OUT, f'{name}.csv'), index=False, encoding='utf-8')

HEAD = {'taxon': 'Genus / species', 'trees': 'Trees', 'cities_ge200': 'Cities with >=200 trees', 'detection_v2': 'CHM v2 detection', 'detection_v1': 'CHM v1 detection',
        'detection_v2_trees_ge8m': 'CHM v2 detection, trees >=8 m', 'trees_ge8m': 'Trees >=8 m', 'height_median_m': 'Median inventory height (m)', 'share_ge8m': 'Share of trees >=8 m',
        'city_min_detection': 'Lowest city detection (cities >=200 trees)', 'city_max_detection': 'Highest city detection (cities >=200 trees)', 'top_city': 'City with most trees',
        'top_city_share': 'Share of trees in that city', 'palm': 'Palm', 'leaf_habit': 'Leaf habit', 'share_deciduous_leafoff': 'Share deciduous and imaged leaf-off',
        'share_sunside_flag': 'Share with sun-side building flag', 'E0_other_trees_pooled': 'E0: other trees, all cities', 'E1_other_trees_same_cities': 'E1: other trees, same cities',
        'city_pp': 'City term (pp)', 'height_class_pp': 'Height-class term (pp)', 'season_pp': 'Season term (pp)', 'shadow_pp': 'Shadow term (pp)', 'remaining_pp': 'Remaining difference (pp)',
        'city_pp_height_first': 'City term, height class first (pp)', 'height_class_pp_height_first': 'Height-class term, height class first (pp)',
        'remaining_pp_height_classes_crown_cities': 'Remaining difference, height classes, 14 crown cities (pp)',
        'remaining_pp_crown_classes_crown_cities': 'Remaining difference, crown classes, 14 crown cities (pp)', 'crown_median_m_crown_cities': 'Median crown diameter, 14 crown cities (m)',
        'city': 'City'}
PCT = {'detection_v2', 'detection_v1', 'detection_v2_trees_ge8m', 'share_ge8m', 'city_min_detection', 'city_max_detection', 'top_city_share', 'share_deciduous_leafoff',
       'share_sunside_flag', 'E0_other_trees_pooled', 'E1_other_trees_same_cities'}
PP = {'city_pp', 'height_class_pp', 'season_pp', 'shadow_pp', 'remaining_pp', 'city_pp_height_first', 'height_class_pp_height_first',
      'remaining_pp_height_classes_crown_cities', 'remaining_pp_crown_classes_crown_cities'}
FONT, BOLD = Font(name='Arial', size=10), Font(name='Arial', size=10, bold=True)
wb = Workbook(); ws = wb.active; ws.title = 'README'
readme = [
    'CHM v2 detection by genus and species: reference tables (supplementary data of the manuscript, full versions of Tables D7 and D8)',
    '',
    'Detection: the maximum of the global 1 m canopy height map (CHM v2, Meta and World Resources Institute, DINOv3 backbone) in the 5 x 5 pixel window around the inventory point is at least 2 m.',
    'Population: 3,358,655 inventoried trees in 25 cities (height 1-40 m, both CHM versions sampled, non-tree records removed). Genera and species with at least 500 trees are listed.',
    'Terms: for every taxon t the difference between its detection rate O and the pooled rate of all other trees (E0) is split, with stratum rates of the other trees, into',
    '  city term = E1 - E0 (other trees of the same cities), height-class term = E2 - E1 (same city and inventory height class 1-4, 4-8, 8-12, 12-16, 16-20, 20-40 m; each class includes its upper bound),',
    '  season term = E3 - E2 (also same leaf-off status: deciduous tree imaged in a leaf-off month), shadow term = E4 - E3 (also same sun-side building flag),',
    '  remaining difference = O - E4. The five terms sum to O - E0; height-class + season + shadow + remaining = O - E1 (the within-city difference, column formula).',
    '  The order of the first two steps matters; the columns "height class first" give the other order (height class over all cities first, then city and height class).',
    'Crown check: in 14 cities with per-tree crown diameters the same split with crown-diameter classes (0-2, 2-4, 4-6, 6-8, 8-10, 10-14, >14 m; each class includes its upper bound) instead of height classes.',
    'Units: detection rates and shares as percentages (stored as fractions); terms in percentage points (pp).',
    'Names: Latin names as recorded, with spelling variants and synonyms merged. Tokyo, Taipei, Taichung, Bogotá and São Paulo record common names; the scientific name of each of their',
    f"  {NM['all']['n']:,} labels was determined from name authorities and documents of the inventory holders: {NM['all']['n_species']:,} labels to a species, {NM['all']['n_genus']} to a genus, {NM['all']['n_none']} without a name",
    '  (sheet names: label, trees, name assigned, rule that applied and evidence; rules and sources in verify/name_evidence/README.md of the code archive; the evidence column is in Chinese).',
    'Source: register outputs/verified_facts.json, facts S27.genus, S27.species, S27.crown, S27.names (verify/verify_26_species.py, verify/verify_26b_names.py).',
    'Per-city sheets list the taxa with at least 200 trees in a city.',
]
for i, t in enumerate(readme, 1):
    ws.cell(row=i, column=1, value=t).font = BOLD if i == 1 else FONT
ws.column_dimensions['A'].width = 160


def sheet(title, d, formula=False):
    w = wb.create_sheet(title)
    cols = list(d.columns)
    heads = [HEAD.get(c, c) for c in cols] + (['Within-city difference O - E1 (pp)'] if formula else [])
    for j, h in enumerate(heads, 1):
        cl = w.cell(row=1, column=j, value=h); cl.font = BOLD; cl.alignment = Alignment(wrap_text=True, vertical='top')
        cl.fill = PatternFill('solid', fgColor='EEEEEE')
    for i, rec in enumerate(d.itertuples(index=False), 2):
        for j, (c, v) in enumerate(zip(cols, rec), 1):
            v = None if (isinstance(v, float) and pd.isna(v)) else v
            cl = w.cell(row=i, column=j, value=v); cl.font = FONT
            if c in PCT: cl.number_format = '0.0%'
            elif c in PP: cl.number_format = '+0.0;-0.0;0.0'
            elif c in ('height_median_m', 'crown_median_m_crown_cities'): cl.number_format = '0.0'
            elif c in ('trees', 'trees_ge8m'): cl.number_format = '#,##0'
            if c == 'taxon': cl.font = Font(name='Arial', size=10, italic=True)
        if formula:
            col = {c: get_column_letter(cols.index(c) + 1) for c in ('detection_v2', 'E1_other_trees_same_cities')}
            cl = w.cell(row=i, column=len(cols) + 1, value=f"=100*({col['detection_v2']}{i}-{col['E1_other_trees_same_cities']}{i})")
            cl.font = FONT; cl.number_format = '+0.0;-0.0;0.0'
    w.freeze_panes = 'B2'
    for j in range(1, len(heads) + 1):
        w.column_dimensions[get_column_letter(j)].width = 28 if j == 1 else 14
    w.row_dimensions[1].height = 54
    return w


sheet('genera', TG, formula=True); sheet('species', TS, formula=True); sheet('genus_by_city', GC); sheet('species_by_city', SC)
w = sheet('names', NC)
p = os.path.join(OUT, 'CHM_detection_by_taxon_reference.xlsx'); wb.save(p)
print('written', OUT, len(TG), 'genera', len(TS), 'species', len(GC), 'genus-city rows', len(SC), 'species-city rows', len(NC), 'names')
