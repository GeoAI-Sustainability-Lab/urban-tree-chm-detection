# -*- coding: utf-8 -*-
"""Stage 00b  Barcelona inventory against the official release (fact S0.barcelona, class B).

The Barcelona records of the analysis (cities/barcelona_canyon.csv, hash registered in S0.sources) come from a third-party merge
(Mapcolabora, OpenStreetMap import preparation) of the two municipal registers of early 2020, street trees (arbrat-viari) and zone
trees (arbrat-zona). The merge does not keep the register of a record; street trees were taken as the records whose code is absent
from the 2026 zone and park registers (scope 'street' in vlib.META).

The official quarterly files 2020_1T and 2020_2T of both registers (Open Data BCN, Ajuntament de Barcelona, CC BY 4.0; downloaded
2026-11-25 on the author's computer; dl/barcelona_official with RECEIPTS.jsonl and the CKAN package metadata) are compared record by
record with the analysis population: code present, coordinates (WGS84; distance in metres), height class (ALCADA), trunk-perimeter
class (CATEGORIA_ARBRAT), scientific name (NOM_CIENTIFIC), planting date (DATA_PLANTACIO), and the register that holds the record.
Also reported: official street-register records with a height class that are not in the analysis population, and CHM detection of
the analysis population by register.
usage: python3 code/run_stage.py verify/verify_00b_barcelona.py
"""
import os, sys, io, json, hashlib, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

OD = os.path.join(DATA, 'dl', 'barcelona_official')
QUARTERS = ('2020_1T', '2020_2T')
SAME_M = 0.05                                  # coordinates rounded to 7 decimals in both files: identical points are within a few cm
log('stage 00b  Barcelona inventory against the official 2020 release')

# ------------------------------------------------------------------ official files, checked against the download receipts
REC = {json.loads(l)['file']: json.loads(l) for l in open(os.path.join(OD, 'RECEIPTS.jsonl'), encoding='utf-8')}
for f, r in REC.items():
    h = hashlib.sha256(open(os.path.join(OD, f), 'rb').read()).hexdigest()
    assert h == r['sha256'] and os.path.getsize(os.path.join(OD, f)) == r['bytes'], f


def official(q, kind):
    with zipfile.ZipFile(os.path.join(OD, f'{q}_arbrat_{kind}.csv.zip')) as z:
        n = z.namelist(); assert len(n) == 1
        D = pd.read_csv(io.BytesIO(z.read(n[0])), dtype=str, encoding='utf-8-sig', keep_default_na=False)
    return D.assign(register=kind)


# ------------------------------------------------------------------ analysis population with its source codes
T = load('barcelona')
SRC = pd.read_csv(table_path('barcelona'), usecols=['src_id', 'height_cls', 'dbh_cls', 'planted_date', 'species'], dtype=str, keep_default_na=False)
T = T.drop(columns=[c for c in ('src_id', 'height_cls', 'dbh_cls', 'planted_date') if c in T]).join(SRC.drop(columns='species').iloc[T.row.values].set_index(T.index))
T['species_raw'] = SRC.species.values[T.row.values]
log(f'analysis population {len(T)} trees')

Q = {}
for q in QUARTERS:
    V, Z = official(q, 'viari'), official(q, 'zona')
    assert not (set(V.CODI) & set(Z.CODI))
    A = pd.concat([V, Z], ignore_index=True).drop_duplicates('CODI', keep='first').set_index('CODI')
    M = A.reindex(T.src_id.values)
    found = M.register.notna().values
    lat = pd.to_numeric(M.LATITUD_WGS84, errors='coerce').values; lon = pd.to_numeric(M.LONGITUD_WGS84, errors='coerce').values
    d = np.hypot((lon - T.lon.values) * 111320 * np.cos(np.radians(T.lat.median())), (lat - T.lat.values) * 110540)
    same = lambda a, b: (pd.Series(a).fillna('').astype(str).str.strip().values == pd.Series(b).fillna('').astype(str).str.strip().values) & found
    e = dict(official=dict(viari=int(len(V)), viari_with_height=int((V.ALCADA.str.strip() != '').sum()), zona=int(len(Z)), zona_with_height=int((Z.ALCADA.str.strip() != '').sum()),
                           tipus={k: int(v) for k, v in pd.concat([V, Z]).TIPUS_ELEMENT.value_counts().items()}),
             found=int(found.sum()), coord_same=int((found & (d <= SAME_M)).sum()), coord_moved_gt1m=int((found & (d > 1)).sum()),
             coord_moved_max_m=float(np.nanmax(np.where(found, d, np.nan))),
             height_same=int(same(M.ALCADA.values, T.height_cls.values).sum()), trunk_same=int(same(M.CATEGORIA_ARBRAT.values, T.dbh_cls.values).sum()),
             species_same=int(same(M.NOM_CIENTIFIC.values, T.species_raw.values).sum()), planted_same=int(same(M.DATA_PLANTACIO.values, T.planted_date.values).sum()),
             in_viari=int((M.register.values == 'viari').sum()), in_zona=int((M.register.values == 'zona').sum()),
             zona_tipus={k: int(v) for k, v in M.TIPUS_ELEMENT[M.register.values == 'zona'].value_counts().items()})
    Vh = V[V.ALCADA.str.strip() != '']
    e['viari_with_height_not_in_population'] = int((~Vh.CODI.isin(set(T.src_id))).sum())
    Q[q] = (e, M.register.values)
    log(f"{q}: found {e['found']}, coordinates same {e['coord_same']}, height class same {e['height_same']}, trunk class same {e['trunk_same']}, "
        f"species same {e['species_same']}; register viari {e['in_viari']} zona {e['in_zona']}; official viari with height not in population {e['viari_with_height_not_in_population']}")
best = max(QUARTERS, key=lambda q: (Q[q][0]['height_same'], Q[q][0]['coord_same']))
e, reg = Q[best]
n = len(T)


def det(S):
    return dict(n=int(len(S)), v1=float(1 - S.miss1.mean()), v2=float(1 - S.miss2.mean()), v2_ge12=float(1 - S.miss2[S.height_m >= 12].mean()))


val = dict(n_population=int(n), quarters={q: Q[q][0] for q in QUARTERS}, best_quarter=best,
           share_found=e['found'] / n, share_coord_same=e['coord_same'] / n, share_height_same=e['height_same'] / n, share_trunk_same=e['trunk_same'] / n,
           share_species_same=e['species_same'] / n, n_viari=e['in_viari'], n_zona=e['in_zona'], share_zona=e['in_zona'] / n,
           n_viari_missing=e['viari_with_height_not_in_population'], share_viari_missing=e['viari_with_height_not_in_population'] / e['official']['viari_with_height'],
           detection=dict(all=det(T), viari=det(T[reg == 'viari']), zona=det(T[reg == 'zona'])),
           receipts={f: dict(bytes=r['bytes'], sha256=r['sha256'], url=r['url'], retrieved_utc=r['retrieved_utc']) for f, r in REC.items()})
assert e['found'] + 0 <= n and e['in_viari'] + e['in_zona'] == e['found']
fact('S0.barcelona', val,
     'Barcelona analysis population (third-party merge of the 2020 street- and zone-tree registers, street trees = codes absent from the 2026 zone and park registers) '
     'against the official quarterly files 2020_1T and 2020_2T: records found by code, identical coordinates (within 0.05 m), identical height class, trunk-perimeter class, '
     'scientific name and planting date, register of each record (viari = street trees, zona = zone trees); official street-register records with a height class missing '
     'from the population; CHM v1/v2 detection by register. best_quarter = quarter with the most identical height classes',
     'dl/barcelona_official (Open Data BCN arbrat-viari, arbrat-zona; RECEIPTS.jsonl); cities/barcelona_canyon.csv', 'B')
log(f"best quarter {best}: zone-register share {val['share_zona']:.4f}; v2 detection all {val['detection']['all']['v2']:.4f} viari {val['detection']['viari']['v2']:.4f} zona {val['detection']['zona']['v2']:.4f}")
save()
