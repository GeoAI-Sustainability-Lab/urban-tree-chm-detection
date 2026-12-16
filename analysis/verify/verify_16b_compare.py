# -*- coding: utf-8 -*-
"""Stage 16b  Does the stage-16 result depend on the rater?

Stratum presence shares and within-city ratios (omitted / detected; LiDAR-unconfirmed / LiDAR-confirmed) are recomputed from
the pass-1 labels of each rater on the same 600 images, with the definitions of verify_16_presence.cmd_analyze
(share = P among cells labelled P or N; Y counted as P, A as N; ratio bootstrapped over trees, 4000 resamples):
  claude_pass1   stage-16 pass-1 labels (analysis assistant)
  author_pass1   the author's labels from the labelling page
  agreed         cells that both raters judged and labelled alike
  claude_final   stage-16 final labels (pass 1 plus round 2), the values in the manuscript, for reference
Per stratum it also reports agreement between the raters on cells both judged, and each rater's U share.
Usage: python3 verify/verify_16b_compare.py <database dump dir or csv>
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import DATA
import verify_16b_author as A

D16 = os.path.join(DATA, 'streetview16'); OUT = os.path.join(D16, 'author_tool')
B = 4000
PAIRS = (('taipei', 'omitted', 'detected'), ('taipei', 'omitted_sunward', 'detected'), ('dublin', 'omitted', 'detected'),
         ('tokyo', 'omitted', 'detected'), ('lacounty', 'lidar_unconfirmed', 'lidar_present'))


def ratios(df, col, rng):
    J = df[df[col].isin(['P', 'N'])]; out = {}
    for c, num, den in PAIRS:
        a = (J[(J.city == c) & (J.stratum == num)][col] == 'P').values.astype(float)
        b = (J[(J.city == c) & (J.stratum == den)][col] == 'P').values.astype(float)
        R = []
        for _ in range(B):
            ra = rng.choice(a, len(a)).mean(); rb = rng.choice(b, len(b)).mean()
            if rb > 0: R.append(ra / rb)
        out[f'{c}|{num}/{den}'] = dict(ratio=float(a.mean() / b.mean()), lo=float(np.percentile(R, 2.5)), hi=float(np.percentile(R, 97.5)),
                                       n_num=int(len(a)), n_den=int(len(b)))
    return out


def shares(df, col):
    out = {}
    for (c, s), g in df.groupby(['city', 'stratum']):
        P = int((g[col] == 'P').sum()); N = int((g[col] == 'N').sum()); p, lo, hi = A.wilson(P, P + N)
        out[f'{c}|{s}'] = dict(n=int(len(g)), P=P, N=N, U=int((g[col] == 'U').sum()), p=p, lo=lo, hi=hi)
    return out


def main(src):
    rater, L = next(iter(A.read_source(src).items()))
    K = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str})
    F = pd.read_csv(os.path.join(D16, 'labels_final.csv'), dtype={'idx': str})[['code', 'label', 'final']]
    M = K.merge(F, on='code').merge(L[['code', 'label', 'note', 'edits']].rename(columns={'label': 'author'}), on='code', how='left')
    assert M.author.notna().all() and len(M) == 600
    M['claude_pass1'] = M.label.map(A.MAP); M['author_pass1'] = M.author.map(A.MAP); M['claude_final'] = M.final.map(A.MAP)
    both = M.claude_pass1.isin(['P', 'N']) & M.author_pass1.isin(['P', 'N'])
    M['agreed'] = np.where(both & (M.claude_pass1 == M.author_pass1), M.author_pass1, 'U')
    rng = np.random.default_rng(A.SEED + 17)
    res = dict(rater=rater, label_sets={})
    for col in ('claude_pass1', 'author_pass1', 'agreed', 'claude_final'):
        res['label_sets'][col] = dict(judged=int(M[col].isin(['P', 'N']).sum()), shares=shares(M, col), ratios=ratios(M, col, rng))
    per = {}
    for (c, s), g in M.groupby(['city', 'stratum']):
        bj = g[g.claude_pass1.isin(['P', 'N']) & g.author_pass1.isin(['P', 'N'])]
        per[f'{c}|{s}'] = dict(n=int(len(g)), n_both_judged=int(len(bj)), agree_PN=float((bj.claude_pass1 == bj.author_pass1).mean()) if len(bj) else None,
                               kappa_PN=A.kappa(bj.author_pass1, bj.claude_pass1, ['P', 'N']) if len(bj) else None,
                               U_author=float((g.author_pass1 == 'U').mean()), U_claude=float((g.claude_pass1 == 'U').mean()),
                               author_P_claude_N=int(((bj.author_pass1 == 'P') & (bj.claude_pass1 == 'N')).sum()),
                               author_N_claude_P=int(((bj.author_pass1 == 'N') & (bj.claude_pass1 == 'P')).sum()))
    res['per_stratum_agreement'] = per
    notes = M[M.note.fillna('').str.len() > 0][['code', 'author', 'claude_pass1', 'note']]
    res['n_notes'] = int(len(notes))
    M[['code', 'city', 'stratum', 'claude_pass1', 'author_pass1', 'claude_final', 'agreed', 'edits', 'note']].to_csv(os.path.join(OUT, 'compare_cells.csv'), index=False)
    json.dump(res, open(os.path.join(OUT, 'compare_raters.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(notes.to_string())


if __name__ == '__main__':
    main(sys.argv[1])
