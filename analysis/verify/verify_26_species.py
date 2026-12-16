# -*- coding: utf-8 -*-
"""Stage 26  Detection by genus and species, and what the differences between taxa come from (facts S27.*, class B).

Taxon of every tree: taxa.taxon (scientific genus and species; Latin names as recorded, common names of five inventories matched
by hand, see taxa.py). CHM v2 detection as in vlib (window maximum >= 2 m).

Sequential standardisation (S27.genus, S27.species). For every taxon t the difference between its detection rate O_t and the pooled
rate of all other trees is split into five parts with leave-taxon-out stratum rates, i.e. the detection rate of the other trees of
the same stratum:
    E0  pooled rate of the other trees
    E1  rate of the other trees in the same city                                   city    = E1 - E0
    E2  ... same city and inventory height class (1-4, 4-8, ..., 20-40 m)           size    = E2 - E1
    E3  ... and same leaf-off status (deciduous tree imaged in a leaf-off block)    season  = E3 - E2
    E4  ... and same sun-side building flag                                         shadow  = E4 - E3
                                                                                    form    = O_t - E4
Each E is the mean over the taxon's trees of the stratum rate of that tree (strata with fewer than MIN_CELL other trees take the
rate of the next coarser level). 'form' is the part not explained by city, height, leaf-off imaging or the shadow flag, i.e. what
trees of this taxon show relative to other trees of the same height, city and imaging condition.
The order of the first two steps matters: size_first gives the other order (E1' = rate of the other trees of the same height class
in all cities, size = E1' - E0, city = E2 - E1'); season, shadow and form do not depend on it.
Between-taxon variance shares (S27.summary): for taxa with >= MIN_RANK trees, weighted by tree count, the share of the variance of
O_t - E0 carried by each part (covariance of the part with the total divided by the variance of the total; the shares sum to 1).
Crown check (S27.crown): in the cities with per-tree crown diameters (raw inventories, crown_pertree.raw_crowns; crown_pertree.py
is kept with the raw inventories in manuscript/v23_work/raw_inv and imported from raw_inventories here), the same
decomposition with crown-diameter classes (0-2, 2-4, 4-6, 6-8, 8-10, 10-14, 14-40 m) in place of height classes, against the
height-class decomposition of the same trees.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
import taxa

MIN_CELL = 20; MIN_REPORT = 500; MIN_RANK = 1000; MIN_CITY = 200
CB = [0, 2, 4, 6, 8, 10, 14, 40]; CBL = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-14', '14-40']
EXTRA = ('genre', 'espece', 'genus_name', 'species_name', 'source_id', 'src_id', 'BAUM_ID')
log('stage 26  detection by genus and species')

# ------------------------------------------------------------------ population and taxa
parts, cov = [], {}
for c in CITIES:
    T = load(c, cols_extra=EXTRA)
    sp = T.species.astype(object).where(T.species.notna(), None)
    if c in ('paris', 'vancouver'):
        cols = ['genre', 'espece'] if c == 'paris' else ['genus_name', 'species_name']
        keys = list(zip(sp.astype(str), *[T[k].astype(str) for k in cols])); cache = {}
        for k in set(keys):
            cache[k] = taxa.taxon(c, k[0], dict(zip(cols, k[1:])))
        GS = [cache[k] for k in keys]
    else:
        m = {x: taxa.taxon(c, None if x == 'None' else x) for x in pd.unique(sp.astype(str))}
        GS = list(sp.astype(str).map(m))
    T['genus'] = [g for g, s in GS]; T['spec'] = [s for g, s in GS]
    T['lh'] = leaf(T)
    idc = 'source_id' if 'source_id' in T else ('src_id' if 'src_id' in T else ('BAUM_ID' if 'BAUM_ID' in T else None))
    T['tid'] = T[idc].astype(str) if idc else ''
    cov[c] = dict(n=int(len(T)), genus=float((T.genus != '').mean()), species=float((T.spec != '').mean()))
    parts.append(T[['city', 'row', 'tid', 'lon', 'lat', 'height_m', 'hc', 'miss1', 'miss2', 'leafoff', 'lh', 'shaded', 'genus', 'spec', 'species']])
A = pd.concat(parts, ignore_index=True); del parts
A['det'] = 1 - A.miss2; A['det1'] = 1 - A.miss1
A['lodec'] = ((A.leafoff == 1) & (A.lh == 'D')).astype(int); A['sun'] = (A.shaded == 1).astype(int)
A['hc'] = A.hc.astype(str)
A['palm'] = A.genus.isin(taxa.PALM_GENERA)
log(f"population {len(A)}  genus assigned {(A.genus != '').mean():.4f}  species assigned {(A.spec != '').mean():.4f}")
fact('S27.coverage', dict(per_city=cov, n=int(len(A)), genus=float((A.genus != '').mean()), species=float((A.spec != '').mean()),
                          n_genera=int(A.genus[A.genus != ''].nunique()), n_species=int(A.spec[A.spec != ''].nunique())),
     'share of trees of the analysis population with a scientific genus and species (taxa.taxon), per city and pooled', 'canyon tables; taxa.py', 'B')


def strata(D, stratum_cols):
    """keys of the four nested strata for frame D (stratum_cols = (size column))"""
    s = stratum_cols
    return [D.city, D.city + '|' + D[s], D.city + '|' + D[s] + '|' + D.lodec.astype(str), D.city + '|' + D[s] + '|' + D.lodec.astype(str) + '|' + D.sun.astype(str)]


def decompose(D, tax, size_col='hc', min_n=MIN_REPORT):
    """sequential leave-taxon-out standardisation for every taxon in column tax of D (rows with tax == '' are reference only)"""
    keys = strata(D, size_col)
    det = D.det.values.astype(float); tx = D[tax].values
    out = {}
    tot_S, tot_N = det.sum(), len(det)
    lev = []
    for k in keys + [D[size_col].astype(str)]:          # the last key (size class alone) gives the other order of the first two steps
        g = pd.DataFrame({'k': k.values, 'd': det}).groupby('k').d.agg(['sum', 'count'])
        lev.append(g)
    kalt = D[size_col].astype(str)
    counts = pd.Series(tx).value_counts()
    taxa_list = [t for t, n in counts.items() if t != '' and n >= min_n]
    idx_by = pd.Series(np.arange(len(D))).groupby(tx).apply(lambda s: s.values)
    cities_all = D.city.values
    for t in taxa_list:
        ii = idx_by[t]; dt = det[ii]
        E = [(tot_S - dt.sum()) / (tot_N - len(ii))]
        prev = np.full(len(ii), E[0]); R = []
        for L, k in enumerate(keys):
            kk = k.values[ii]
            own = pd.DataFrame({'k': kk, 'd': dt}).groupby('k').d.agg(['sum', 'count'])
            g = lev[L].loc[own.index]
            rem_n = (g['count'] - own['count']).values; rem_s = (g['sum'] - own['sum']).values
            rate = pd.Series(np.where(rem_n >= MIN_CELL, rem_s / np.maximum(rem_n, 1), np.nan), index=own.index)
            r = rate.reindex(kk).values
            r = np.where(np.isnan(r), prev, r)
            E.append(float(r.mean())); prev = r; R.append(r)
        O = float(dt.mean())
        comp = dict(city=E[1] - E[0], size=E[2] - E[1], season=E[3] - E[2], shadow=E[4] - E[3], form=O - E[4])
        # other order of the first two steps: size class first (leave-taxon-out rate of the size class in all cities), then city x size
        kk = kalt.values[ii]; own = pd.DataFrame({'k': kk, 'd': dt}).groupby('k').d.agg(['sum', 'count']); g = lev[len(keys)].loc[own.index]
        rem_n = (g['count'] - own['count']).values; rem_s = (g['sum'] - own['sum']).values
        ra = pd.Series(np.where(rem_n >= MIN_CELL, rem_s / np.maximum(rem_n, 1), np.nan), index=own.index).reindex(kk).values
        E1a = float(np.where(np.isnan(ra), E[0], ra).mean())
        alt = dict(size=E1a - E[0], city=E[2] - E1a)
        # the same parts within each city with >= MIN_CITY trees of the taxon (within-city difference rel = O_c - E1_c)
        cc = pd.DataFrame({'c': cities_all[ii], 'd': dt, 'r1': R[0], 'r2': R[1], 'r3': R[2], 'r4': R[3]}).groupby('c').agg(
            n=('d', 'size'), O=('d', 'mean'), r1=('r1', 'mean'), r2=('r2', 'mean'), r3=('r3', 'mean'), r4=('r4', 'mean'))
        cc = cc[cc.n >= MIN_CITY]
        by_city = {c: dict(n=int(v.n), rel=float(v.O - v.r1), size=float(v.r2 - v.r1), season=float(v.r3 - v.r2), shadow=float(v.r4 - v.r3), form=float(v.O - v.r4))
                   for c, v in cc.iterrows()}
        out[t] = dict(n=int(len(ii)), O=O, E=[float(e) for e in E], comp={k: float(v) for k, v in comp.items()}, by_city=by_city,
                      size_first={k: float(v) for k, v in alt.items()})
    return out


def describe(D, tax, dec):
    res = {}
    grp = {t: g for t, g in D[D[tax].isin(list(dec))].groupby(tax)}
    for t, v in dec.items():
        g = grp[t]
        cities = g.city.value_counts()
        ge8 = g[g.height_m >= 8]
        lh = g.lh.value_counts(normalize=True)
        per_city = {}
        for c, n in cities.items():
            if n >= MIN_CITY:
                gc = g[g.city == c]
                per_city[c] = dict(n=int(n), det=float(gc.det.mean()), det_ge8=(float(gc.det[gc.height_m >= 8].mean()) if (gc.height_m >= 8).sum() >= 50 else None))
        res[t] = dict(v, n_cities=int(len(cities)), n_cities_200=int((cities >= MIN_CITY).sum()), top_city=str(cities.index[0]),
                      top_share=float(cities.iloc[0] / len(g)), det_v1=float(g.det1.mean()),
                      det_ge8=(float(ge8.det.mean()) if len(ge8) >= 100 else None), n_ge8=int(len(ge8)), height_median=float(g.height_m.median()),
                      share_ge8=float((g.height_m >= 8).mean()), share_lt4=float((g.height_m < 4).mean()),
                      habit={k: float(lh.get(k, 0.0)) for k in ('D', 'E', 'S', 'U')}, lodec=float(g.lodec.mean()), sun=float(g.sun.mean()),
                      palm=bool(g.palm.iloc[0]), genus=str(g.genus.iloc[0]), per_city=per_city)
    return res


def shares(dec, min_n=MIN_RANK):
    keys = [t for t, v in dec.items() if v['n'] >= min_n]
    w = np.array([dec[t]['n'] for t in keys], float)
    tot = np.array([dec[t]['O'] - dec[t]['E'][0] for t in keys])
    mu = np.average(tot, weights=w); var = np.average((tot - mu) ** 2, weights=w)
    out, alt = {}, {}
    for p in ('city', 'size', 'season', 'shadow', 'form'):
        x = np.array([dec[t]['comp'][p] for t in keys]); mx = np.average(x, weights=w)
        out[p] = float(np.average((x - mx) * (tot - mu), weights=w) / var)
        if p in ('city', 'size'):
            x = np.array([dec[t]['size_first'][p] for t in keys]); mx = np.average(x, weights=w)
            alt[p] = float(np.average((x - mx) * (tot - mu), weights=w) / var)
    return dict(n_taxa=len(keys), n_trees=int(w.sum()), var_total=float(var), share=out, share_size_first=alt)


Gd = decompose(A, 'genus'); Sd = decompose(A, 'spec')
G = describe(A, 'genus', Gd); S = describe(A, 'spec', Sd)
log(f'genera reported {len(G)}  species reported {len(S)}')
fact('S27.genus', G, 'per genus with >= 500 trees: CHM v2 detection O, leave-genus-out expected rates E0-E4 and the five parts city / size / season / '
     'shadow / form (sequential standardisation, see module docstring), CHM v1 detection, detection of trees >= 8 m, height, leaf habit, share imaged '
     'leaf-off (deciduous), sun-side flag share, palm genus, per-city detection (cities with >= 200 trees)', 'canyon tables; taxa.py; leafhabit.py', 'B')
fact('S27.species', S, 'the same per species with >= 500 trees', 'canyon tables; taxa.py; leafhabit.py', 'B')

# ------------------------------------------------------------------ summary
rank = {t: v for t, v in G.items() if v['n'] >= MIN_RANK}
order = sorted(rank, key=lambda t: rank[t]['O'], reverse=True)
multi = [t for t in order if rank[t]['n_cities_200'] >= 3]
summ = dict(genus_shares=shares(Gd), species_shares=shares(Sd), n_genera_rank=len(rank), n_species_rank=int(sum(1 for v in S.values() if v['n'] >= MIN_RANK)),
            n_genera_multi=len(multi), pooled=float(A.det.mean()), pooled_assigned=float(A.det[A.genus != ''].mean()),
            top_multi=multi[:12], bottom_multi=multi[-12:][::-1],
            spearman_O_size=float(pd.Series([rank[t]['O'] for t in order]).corr(pd.Series([rank[t]['comp']['size'] for t in order]), method='spearman')),
            spearman_O_form=float(pd.Series([rank[t]['O'] for t in order]).corr(pd.Series([rank[t]['comp']['form'] for t in order]), method='spearman')),
            form_negative_multi=[t for t in multi if rank[t]['comp']['form'] < -0.05], form_positive_multi=[t for t in multi if rank[t]['comp']['form'] > 0.05],
            form_sign_multi={t: dict(n_cities=len(rank[t]['by_city']), n_neg=int(sum(1 for c in rank[t]['by_city'].values() if c['form'] < 0)),
                                     n_rel_neg=int(sum(1 for c in rank[t]['by_city'].values() if c['rel'] < 0))) for t in multi})
P = A[A.palm]; NP = A[~A.palm & (A.genus != '')]
summ['palms'] = dict(n=int(len(P)), genera=sorted(P.genus.unique().tolist()), det=float(P.det.mean()), det_ge8=float(P.det[P.height_m >= 8].mean()),
                     others_det_ge8=float(NP.det[NP.height_m >= 8].mean()))
fact('S27.summary', summ, 'between-taxon variance shares of the five parts (genera and species with >= 1,000 trees, weighted by trees), ranking of genera '
     'with >= 1,000 trees, genera recorded with >= 200 trees in >= 3 cities, palms', 'S27.genus, S27.species', 'B')
log(f"variance shares genera {summ['genus_shares']['share']}  species {summ['species_shares']['share']}")

# ------------------------------------------------------------------ crown check
sys.path.insert(0, 'raw_inventories')
try:
    import crown_pertree as CP
    crs = []
    for c in ['berlin', 'bordeaux', 'camden', 'christchurch', 'dublin', 'edinburgh', 'hongkong', 'lacounty', 'lyon', 'saopaulo', 'sydney', 'tokyo', 'wien', 'taichung']:
        R, kind = CP.raw_crowns(c)
        R = R[['id', 'crown_m']].drop_duplicates('id')
        R = R[R.crown_m.between(0.01, 40)]
        sub = A[A.city == c][['city', 'tid']].reset_index()
        m = sub.merge(R, left_on='tid', right_on='id', how='inner')
        crs.append(m[['index', 'crown_m']]); log(f'crown {c}: {len(m)} of {len(sub)}')
    CR = pd.concat(crs).set_index('index')
    A['crown_m'] = np.nan; A.loc[CR.index, 'crown_m'] = CR.crown_m.values
    C = A[A.crown_m.notna()].copy()
    C['cb'] = pd.cut(C.crown_m, CB, labels=CBL, include_lowest=True).astype(str)
    Gh = decompose(C, 'genus', 'hc'); Gc = decompose(C, 'genus', 'cb')
    common = [t for t in Gh if t in Gc]
    crown_out = dict(n_trees=int(len(C)), cities=sorted(C.city.unique().tolist()), shares_height=shares({t: Gh[t] for t in common}),
                     shares_crown=shares({t: Gc[t] for t in common}),
                     genus={t: dict(n=Gh[t]['n'], O=Gh[t]['O'], form_height=Gh[t]['comp']['form'], form_crown=Gc[t]['comp']['form'],
                                    size_height=Gh[t]['comp']['size'], size_crown=Gc[t]['comp']['size'],
                                    crown_median=float(C.crown_m[C.genus == t].median())) for t in common})
    fact('S27.crown', crown_out, 'cities with per-tree crown diameters: the genus decomposition with crown-diameter classes in place of height classes, '
         'against the height-class decomposition of the same trees (genera with >= 500 trees in this subset)', 'raw inventories (crown_pertree.raw_crowns); S27.genus', 'B')
    log(f"crown subset {len(C)} trees; form share height {crown_out['shares_height']['share']['form']:.3f} crown {crown_out['shares_crown']['share']['form']:.3f}")
except Exception as e:
    import traceback; traceback.print_exc(); log(f'crown check skipped: {e}')

A[['city', 'row', 'tid', 'lon', 'lat', 'height_m', 'genus', 'spec', 'species', 'det', 'det1', 'lodec', 'sun', 'lh'] + (['crown_m'] if 'crown_m' in A else [])].to_parquet(
    os.path.join(DATA, 'species_trees.parquet'), index=False)
save()
