# -*- coding: utf-8 -*-
"""Stage 3: within-city contrasts between acquisition blocks (same inventory, different imagery dates) and the
local comparison near the boundary between two blocks (geographic regression-discontinuity style bandwidths).

Blocks: acquisition month periods with >= 3,000 trees. Reference block: largest block not in the leaf-off season.
Model: logit P(v2 omission) = log(H) + block + sunward flag + H/W + log(1 + d_bld) + species (20 most frequent, rest pooled);
cluster-robust SE (250-m cells). Boundary comparison: trees of the two blocks whose nearest tree of the other block is
within d in {1000, 500, 250} m; estimated when each side has >= 200 trees."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree

log('stage 3  acquisition blocks')
blocks = {}; contr = {}
FORM = 'miss2 ~ logH + t + shaded + hw + lbd + C(sp)'
def fit(D):
    m = smf.logit(FORM, data=D).fit(disp=0, maxiter=300, cov_type='cluster', cov_kwds={'groups': D.cell250.values})
    ci = np.exp(m.conf_int().loc['t'])
    return dict(OR=float(np.exp(m.params.t)), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues.t))
for c in CITIES:
    T = load(c)
    if len(T) < 5000: continue
    vc = T.blk.value_counts(); keep = [b for b in vc.index if vc[b] >= 3000 and b != 'NaT']
    if len(keep) < 2: continue
    T = T[T.blk.isin(keep)].copy()
    sp = T.species.astype(str); top = sp.value_counts().index[:20]; T['sp'] = np.where(sp.isin(top), sp, 'other')
    lo = T.groupby('blk').leafoff.first()
    lon = [b for b in keep if lo[b] == 0]; ref = max(lon, key=lambda b: vc[b]) if lon else keep[0]
    blocks[c] = {b: dict(n=int(vc[b]), leafoff=int(lo[b]), ref=(b == ref), om_v2=float(T.miss2[T.blk == b].mean()),
                         om_v2_ge8=float(T.miss2[(T.blk == b) & (T.height_m >= 8)].mean()),
                         om_v2_ge12=float(T.miss2[(T.blk == b) & (T.height_m >= 12)].mean()) if ((T.blk == b) & (T.height_m >= 12)).sum() >= 100 else None,
                         n_ge12=int(((T.blk == b) & (T.height_m >= 12)).sum()), median_h=float(T.height_m[T.blk == b].median())) for b in keep}
    R = T[T.blk == ref]; kdR = cKDTree(R[['x', 'y']].values)
    for b in keep:
        if b == ref: continue
        B = T[T.blk == b]; kdB = cKDTree(B[['x', 'y']].values)
        dB, _ = kdR.query(B[['x', 'y']].values); dR, _ = kdB.query(R[['x', 'y']].values)
        D = pd.concat([B.assign(t=1, dseam=dB), R.assign(t=0, dseam=dR)], ignore_index=True)
        out = dict(block=b, ref=ref, leafoff=int(lo[b]), ref_leafoff=int(lo[ref]))
        for bw in ['all', 1000, 500, 250]:
            S = D if bw == 'all' else D[D.dseam <= bw]
            n1, n0 = int(S.t.sum()), int((S.t == 0).sum())
            e = dict(n1=n1, n0=n0)
            if n1 >= 200 and n0 >= 200:
                try:
                    e.update(fit(S))
                except Exception as ex:
                    e['error'] = str(ex)[:80]
                g8 = S.height_m >= 8
                e['om_ge8_blk'] = float(S.miss2[g8 & (S.t == 1)].mean()); e['om_ge8_ref'] = float(S.miss2[g8 & (S.t == 0)].mean())
            out[str(bw)] = e
        contr[f'{c}|{b}'] = out
        a = out['all']; f5 = out['500']
        log(f"{c} {b} vs {ref}: all {a.get('OR', float('nan')):.2f}  500 m {f5.get('OR', float('nan')):.2f} (n {f5['n1']}/{f5['n0']})")
fact('S3.blocks', blocks, 'acquisition blocks with >= 3000 trees per city: size, leaf-off flag (calendar rule), reference flag, v2 omission overall, >= 8 m and >= 12 m',
     'cities/<city>_canyon.csv, trees_canyon.csv', 'B')
fact('S3.contrasts', contr, 'block versus reference block odds ratio of v2 omission (species fixed effects, cluster-robust 95% CI) for all trees and for trees within 1000/500/250 m of the other block; om_ge8_* = omission of trees >= 8 m on each side',
     'same', 'B')
save()
