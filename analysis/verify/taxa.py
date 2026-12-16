# -*- coding: utf-8 -*-
"""Scientific genus and species of inventory records (definition of 2026-11-24, manuscript v28).

taxon(city, row) -> (genus, species), species = 'Genus epithet' (hybrid sign kept as ' x '), or 'Genus sp.' when only the genus
is known; ('', '') when the record cannot be assigned.

Sources of the names
  * Latin binomials as given by the inventory (20 cities); Paris from the genre/espece fields, Vancouver from genus_name/species_name.
    Cultivar names, authors, parenthesised common names, 'subsp.'/'var.' parts and 'sp./spp.' are dropped; obvious spelling variants
    and synonyms used in street-tree inventories are merged (SYN_SPECIES, SYN_GENUS).
  * Common names (five inventories: Taipei, Taichung, Tokyo, Bogotá, São Paulo): scientific name of every label as determined in
    verify/name_evidence (taxa_determination.csv; rules, sources and evidence in its README.md and in scripts/determine.py).
    Chinese labels follow the Catalogue of Life in Taiwan and Plants of Taiwan, Japanese labels YList, Bogotá labels the names
    that the botanical garden and the district environment authority record for the label, São Paulo labels the accepted name of
    the binomial formed by the common name and the recorded epithet. A label is assigned to a species when the sources point to
    one species, to a genus when they agree on the genus only, and left unassigned (None) when the genus is not determined.
"""
import re

# ---------------------------------------------------------------- Latin parsing
SYN_GENUS = {'pirus': 'pyrus', 'gleditschia': 'gleditsia', 'gingko': 'ginkgo', 'liquidamber': 'liquidambar', 'lagestroemia': 'lagerstroemia',
             'koelreutaria': 'koelreuteria', 'parrottia': 'parrotia', 'eleagnus': 'elaeagnus', 'albizzia': 'albizia', 'thuia': 'thuja',
             'trachicarpus': 'trachycarpus', 'arecastrum': 'syagrus', 'chorisia': 'ceiba', 'chrysalidocarpus': 'dypsis', 'gleditisia': 'gleditsia',
             'xchitalpa': 'chitalpa', 'brassaia': 'schefflera', 'bizmarckia': 'bismarckia',
             'eucaliptus': 'eucalyptus', 'tilla': 'tilia', 'sapium': 'triadica', 'pongamia': 'millettia',
             'evodia': 'tetradium', 'euodia': 'tetradium', 'alectyron': 'alectryon', 'liriodendrum': 'liriodendron', 'camelia': 'camellia'}
SYN_SPECIES = {  # binomial -> binomial (lower case)
    'platanus acerifolia': 'platanus x hispanica', 'platanus x acerifolia': 'platanus x hispanica', 'platanus hispanica': 'platanus x hispanica',
    'platanus hybrida': 'platanus x hispanica', 'platanus x hybrida': 'platanus x hispanica', 'platanus x': 'platanus x hispanica',
    'tilia europaea': 'tilia x europaea', 'tilia x vulgaris': 'tilia x europaea', 'tilia vulgaris': 'tilia x europaea', 'tilia intermedia': 'tilia x europaea',
    'tilia x intermedia': 'tilia x europaea', 'tilia argentea': 'tilia tomentosa', 'tilia moltkei': 'tilia x moltkei', 'tilia euchlora': 'tilia x euchlora',
    'sophora japonica': 'styphnolobium japonicum', 'melia azederach': 'melia azedarach', 'syagrus romanzoffianum': 'syagrus romanzoffiana',
    'arecastrum romanzoffianum': 'syagrus romanzoffiana', 'syagrus romanzoffianum': 'syagrus romanzoffiana', 'jacaranda mimosaefolia': 'jacaranda mimosifolia',
    'tabebuia chrysotricha': 'handroanthus chrysotrichus', 'tabebuia impetiginosa': 'handroanthus impetiginosus', 'tabebuia heptaphylla': 'handroanthus heptaphyllus',
    'tabebuia avellanedae': 'handroanthus impetiginosus', 'tabebuia chrysantha': 'handroanthus chrysanthus', 'tabebuia pentaphylla': 'tabebuia rosea',
    'chorisia speciosa': 'ceiba speciosa', 'sapium sebiferum': 'triadica sebifera', 'pongamia pinnata': 'millettia pinnata', 'koelreuteria henryi': 'koelreuteria elegans',
    'aesculus carnea': 'aesculus x carnea', 'prunus yedoensis': 'prunus x yedoensis', 'acer freemanii': 'acer x freemanii', 'prunus cerasifera pissardii': 'prunus cerasifera',
    'fraxinus americana': 'fraxinus americana', 'gleditsia triacanthos': 'gleditsia triacanthos', 'robinia pseudacacia': 'robinia pseudoacacia',
    'liquidambar styraciflora': 'liquidambar styraciflua', 'magnolia soulangeana': 'magnolia x soulangeana', 'malus floribunda': 'malus x floribunda',
    'pyrus calleryana': 'pyrus calleryana', 'ulmus resista': 'ulmus sp.', 'schinus terebinthifolius': 'schinus terebinthifolia', 'callistemon viminalis': 'callistemon viminalis',
    'brassaia actinophylla': 'schefflera actinophylla', 'heptapleurum actinophyllum': 'schefflera actinophylla', 'caesalpinia peltophoroides': 'cenostigma pluviosum',
    'caesalpinia pluviosa': 'cenostigma pluviosum', 'poincianella pluviosa': 'cenostigma pluviosum', 'pleroma granulosum': 'tibouchina granulosa',
    'ligustrum lucidum': 'ligustrum lucidum', 'cercis siliquastrum': 'cercis siliquastrum', 'zelkova carpinifolia': 'zelkova carpinifolia',
    'pinus pinea': 'pinus pinea', 'quercus ilex': 'quercus ilex', 'washingtonia filifera': 'washingtonia filifera',
    'caesalpinia ferrea': 'libidibia ferrea',            # accepted name in World Flora Online and Flora e Funga do Brasil (v28)
    'malus pumila': 'malus domestica',                   # Malus pumila Mill. is a synonym of Malus domestica in World Flora Online (v28)
}
DROP = {'sp', 'sp.', 'spp', 'spp.', 'species', 'hybrid', 'hybride', 'cv', 'cv.', 'var', 'var.', 'subsp', 'subsp.', 'ssp', 'ssp.', 'x/sp', 'n/a', 'unknown',
        'non', 'nn', 'indet', 'indet.', '?', 'ex', 'f.', 'group', 'grp', 'cultivar'}
NOT_TAXON = {'vacant', 'stump', 'dead', 'unknown', 'unidentified', 'other', 'not', 'planting', 'site', 'emplacement', 'souche', 'non', 'divers',
             'inconnu', 'nan', 'none', 'n/a', 'na', 'otro', 'nn', 'mixed', 'various', 'shrub', 'shrubs', 'hedge', 'unbekannt', 'sonstige', 'baum',
             'arbre', 'arbuste', 'conifer', 'conifere', 'broadleaf', 'tree', 'palm', 'palmier', 'jeune'}


def _clean(s):
    s = str(s).strip()
    s = re.sub(r"[\"'“”‘’].*?[\"'“”‘’]", ' ', s)          # cultivar names in quotes
    s = re.sub(r'\(.*?\)', ' ', s)                         # parenthesised common names
    s = s.replace('×', ' x ').replace('_', ' ')
    s = re.sub(r'\s+', ' ', s).strip().lower()
    return s


def latin(raw):
    """(genus, species) from a Latin name string; ('', '') when the string is not a Latin name."""
    if raw is None:
        return '', ''
    s = _clean(raw)
    if not s or s in ('nan', 'none'):
        return '', ''
    tok = [t.strip('.') if t not in DROP else t for t in re.split(r'[\s,;/]+', s) if t]
    hybrid_genus = False
    if tok and tok[0] == 'x' and len(tok) > 1:            # intergeneric hybrid, e.g. 'x Cupressocyparis leylandii'
        hybrid_genus = True; tok = tok[1:]
    if not tok or not re.fullmatch(r'[a-zë-]{3,}', tok[0]) or tok[0] in NOT_TAXON:
        return '', ''
    g = SYN_GENUS.get(tok[0], tok[0])
    if g.startswith('x '):
        hybrid_genus = True; g = g[2:]
    rest = tok[1:]
    ep = ''
    if rest and rest[0] == 'x':
        nxt = [t for t in rest[1:] if t not in DROP]
        if nxt and re.fullmatch(r'[a-z-]{3,}', nxt[0]):
            ep = 'x ' + nxt[0]
    elif rest and re.fullmatch(r'[a-z-]{3,}', rest[0]) and rest[0] not in DROP:
        ep = rest[0]
    sp = f'{g} {ep}' if ep else ''
    sp = SYN_SPECIES.get(sp, sp)
    if sp.endswith(' sp.'):
        g, sp = sp.split()[0], ''
    elif sp:
        g = sp.split()[0]
    G = g.capitalize()                                     # intergeneric hybrids are listed under the nothogenus without the sign
    S = (sp[0].upper() + sp[1:]) if sp else ''
    return G, S


# ---------------------------------------------------------------- common names
def _sp(v):
    """'Genus epithet' or 'Genus sp.' -> (genus, species); None -> ('', '')"""
    if v is None:
        return '', ''
    g = v.split()[0]
    return g, ('' if v.endswith(' sp.') else v)

def _load_names():
    """{list: {label: 'Genus epithet' | 'Genus sp.' | None}} from verify/name_evidence/taxa_determination.csv."""
    import csv, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'name_evidence', 'taxa_determination.csv')
    out = {'JA': {}, 'ZH': {}, 'ES_BOG': {}, 'PT_SP': {}}
    with open(p, encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            out[r['list']][r['name']] = r['assigned'] or None
    return out


_N = _load_names()
JA = _N['JA']            # Tokyo (都道街路樹, 樹種)
ZH = _N['ZH']            # Taipei, Taichung
ES_BOG = _N['ES_BOG']    # Bogotá (common names of the census)
PT_SP = _N['PT_SP']      # São Paulo ('<nome vulgar> <epíteto>' as given)
PALM_GENERA = {'Washingtonia', 'Syagrus', 'Archontophoenix', 'Phoenix', 'Trachycarpus', 'Chamaerops', 'Butia', 'Brahea', 'Livistona', 'Roystonea', 'Howea',
               'Chamaedorea', 'Caryota', 'Sabal', 'Dypsis', 'Ravenea', 'Wodyetia', 'Jubaea', 'Bismarckia', 'Cocos', 'Areca', 'Rhopalostylis', 'Ptychosperma',
               'Veitchia', 'Hyophorbe', 'Ceroxylon', 'Parajubaea', 'Euterpe', 'Elaeis', 'Arenga', 'Licuala', 'Pritchardia', 'Rhapis'}


def taxon(city, sp, extra=None):
    """(genus, species) for one record; extra = dict of further inventory fields (Paris genre/espece, Vancouver genus/species)."""
    if city == 'paris' and extra is not None:
        g, e = str(extra.get('genre') or '').strip(), str(extra.get('espece') or '').strip()
        if g and g.lower() not in ('nan', 'none', 'non renseigne', 'non identifie'):
            return latin(f'{g} {e}' if e.lower() not in ('nan', 'none', 'non renseigne', 'n. sp.', 'sp.') else g)
        return '', ''
    if city == 'vancouver' and extra is not None:
        g, e = str(extra.get('genus_name') or '').strip(), str(extra.get('species_name') or '').strip()
        if g and g.lower() not in ('nan', 'none'):
            return latin(f'{g} {e}' if e and e.lower() not in ('nan', 'none', 'species', 'sp', 'spp', 'xx') else g)
        return '', ''
    if sp is None:
        return '', ''
    s = str(sp).strip()
    if city == 'tokyo':
        return _sp(JA.get(s))
    if city in ('taipei', 'taichung'):
        return _sp(ZH.get(s))
    if city == 'bogota':
        return _sp(ES_BOG.get(s))
    if city == 'saopaulo':
        if s in PT_SP:
            return _sp(PT_SP[s])
        return '', ''
    return latin(s)
