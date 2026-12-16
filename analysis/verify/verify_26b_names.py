# -*- coding: utf-8 -*-
"""Stage 26b  Scientific names of the common-name labels (fact S27.names, class B).

Five inventories record trees by common name only (Taipei, Taichung, Tokyo, Bogotá, São Paulo). verify/name_evidence holds the
determination of every label (taxa_determination.csv), the evidence tables and the scripts that produce it (README.md there gives
the rules and the sources); taxa.py reads the table. This stage
  1. re-runs verify/name_evidence/scripts/determine.py from the stored evidence tables and requires the stored table to be
     reproduced byte for byte;
  2. requires every label of the analysis population of the five cities (vlib.load, species field stripped of outer blanks) to be
     in the table with the same number of trees, and taxa.taxon to return the assignment of the table for every label;
  3. writes outputs/taxa_names.csv (the table without the columns that compare it with manuscript v27) and the counts of
     fact S27.names: labels and trees by rank assigned (species, genus, none), per list and pooled; labels that are not taxa;
     labels whose genus the sources do not fix.
usage: python3 code/run_stage.py verify/verify_26b_names.py
"""
import os, sys, json, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import taxa

HERE = os.path.dirname(os.path.abspath(__file__)); NE = os.path.join(HERE, 'name_evidence')
CITY_LIST = {'taipei': 'ZH', 'taichung': 'ZH', 'tokyo': 'JA', 'bogota': 'ES_BOG', 'saopaulo': 'PT_SP'}
MIN_RESEARCH = 20                      # labels left without a name by the rules were researched further from this number of trees
log('stage 26b  scientific names of the common-name labels')

# ------------------------------------------------------------------ 1  the stored table is what the rules give
with tempfile.TemporaryDirectory() as tmp:
    r = subprocess.run([sys.executable, os.path.join(NE, 'scripts', 'determine.py'), tmp], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert open(os.path.join(tmp, 'taxa_determination.csv'), 'rb').read() == open(os.path.join(NE, 'taxa_determination.csv'), 'rb').read(), \
        'verify/name_evidence/taxa_determination.csv is not reproduced by scripts/determine.py'
log('determination table reproduced from the evidence tables')
D = pd.read_csv(os.path.join(NE, 'taxa_determination.csv'), keep_default_na=False)
assert not D.duplicated(['list', 'name']).any()
TAB = {(l, n): (a, t) for l, n, a, t in zip(D.list, D.name, D.assigned, D.trees)}

# ------------------------------------------------------------------ 2  table against the analysis population
cnt, n_city, n_nolabel = {}, {}, {}
for c, lst in CITY_LIST.items():
    T = load(c)
    n_city[c] = int(len(T)); n_nolabel[c] = int(T.species.isna().sum())
    for k, v in T.species.dropna().astype(str).str.strip().value_counts().items():
        cnt[(lst, k)] = cnt.get((lst, k), 0) + int(v)
        a = TAB[(lst, k)][0]                                   # KeyError = a label of the population without a row in the table
        assert taxa.taxon(c, k) == ((a.split()[0], '' if a.endswith(' sp.') else a) if a else ('', '')), (c, k, a, taxa.taxon(c, k))
miss = [k for k in cnt if k not in TAB]; assert not miss, miss[:10]
diff = [(k, cnt.get(k, 0), t) for k, (a, t) in TAB.items() if cnt.get(k, 0) != t]; assert not diff, diff[:10]
log(f"{len(cnt)} labels on {sum(cnt.values())} trees in the five cities; {sum(n_nolabel.values())} trees without a label; table rows {len(D)}")

# ------------------------------------------------------------------ 3  counts
P = D[D.trees > 0].copy()
P['kind'] = np.where(P['rank'] != 'unassigned', P['rank'], np.where(P.basis == 'not a taxon', 'not_taxon', 'undetermined'))


def counts(G):
    o = dict(n=int(len(G)), trees=int(G.trees.sum()))
    for k in ('species', 'genus', 'not_taxon', 'undetermined'):
        g = G[G.kind == k]; o[f'n_{k}'] = int(len(g)); o[f'trees_{k}'] = int(g.trees.sum())
    o['n_none'] = o['n_not_taxon'] + o['n_undetermined']; o['trees_none'] = o['trees_not_taxon'] + o['trees_undetermined']
    big = G[(G.kind == 'undetermined') & (G.trees >= MIN_RESEARCH)]
    o['n_undetermined_ge20'] = int(len(big)); o['trees_undetermined_ge20'] = int(big.trees.sum())
    o['share_species'] = o['trees_species'] / o['trees']; o['share_named'] = (o['trees_species'] + o['trees_genus']) / o['trees']
    return o


val = dict(all=counts(P), by_list={l: counts(g) for l, g in P.groupby('list')},
           cities={c: dict(n=n_city[c], no_label=n_nolabel[c]) for c in CITY_LIST}, trees_five=int(sum(n_city.values())),
           trees_no_label=int(sum(n_nolabel.values())), rows=int(len(D)), rows_zero=int((D.trees == 0).sum()), min_research=MIN_RESEARCH,
           not_taxon=sorted(P.name[P.kind == 'not_taxon'].tolist()),
           undetermined_ge20=[dict(list=r.list, name=r.name, trees=int(r.trees), basis=r.basis) for r in
                              P[(P.kind == 'undetermined') & (P.trees >= MIN_RESEARCH)].sort_values('trees', ascending=False).itertuples()],
           basis={l: {b: dict(n=int(len(x)), trees=int(x.trees.sum())) for b, x in g.groupby('basis')} for l, g in P.groupby('list')})
A = val['all']
assert A['n'] == len(cnt) and A['trees'] == sum(cnt.values()) and A['n_species'] + A['n_genus'] + A['n_none'] == A['n']
assert val['trees_five'] == A['trees'] + val['trees_no_label']
fact('S27.names', val, 'common-name labels of the five inventories that record common names (analysis population): labels and trees by the rank of the '
     'scientific name assigned (species, genus, none), per list (ZH Taipei and Taichung, JA Tokyo, ES_BOG Bogotá, PT_SP São Paulo) and pooled; '
     'none = labels that are not taxa (not_taxon) and labels whose genus the sources do not fix (undetermined); basis = rule that applied',
     'verify/name_evidence/taxa_determination.csv (rules and sources in its README.md); canyon tables', 'B')
P.drop(columns=['previous', 'change', 'kind']).sort_values(['list', 'trees'], ascending=[True, False]).to_csv(os.path.join(MS, 'outputs', 'taxa_names.csv'), index=False, encoding='utf-8')
log(f"labels {A['n']}: species {A['n_species']} ({A['trees_species']} trees), genus {A['n_genus']} ({A['trees_genus']}), none {A['n_none']} ({A['trees_none']}; "
    f"not taxa {A['n_not_taxon']}, undetermined {A['n_undetermined']} of which {A['n_undetermined_ge20']} with >= {MIN_RESEARCH} trees)")
save()
