# -*- coding: utf-8 -*-
"""Stage 16c  Consensus pass-1 labels of the 600 cells.

consensus label = the author's decision for the 211 reviewed cells (verify/build_16c_consensus.py), otherwise the label both
raters gave (Y counted as P, A as N). Reports how the 185 disagreements were resolved (as the author's pass-1 label, as the
analysis assistant's, or neither), how many noted agreements changed, the decision basis (rules A, B, C, earlier rules,
other), and the trees whose consensus label is U with a second image candidate (round 2).
Input: the review-page database dump (directory with judges/<id>/cells/<code>.json) or its CSV export.
Output: streetview16/consensus/labels_consensus_pass1.csv, consensus_summary.json
"""
import os, sys, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import DATA

D16 = os.path.join(DATA, 'streetview16'); OUT = os.path.join(D16, 'consensus')
MAP = {'P': 'P', 'Y': 'P', 'N': 'N', 'A': 'N', 'U': 'U'}


def read_decisions(src):
    if os.path.isdir(src):
        rows = []
        for f in glob.glob(os.path.join(src, '**', 'cells', '*.json'), recursive=True):
            d = json.load(open(f, encoding='utf-8')); rows.append(d.get('data', d))
        return pd.DataFrame(rows)
    C = pd.read_csv(src, dtype={'note': str, 'basis': str}); return C.rename(columns={'decided_at': 'at'})


def main(src):
    D = read_decisions(src)[['code', 'final', 'basis', 'note', 'edits']].rename(columns={'note': 'judge_note'})
    R = pd.read_csv(os.path.join(OUT, 'review_set.csv'))
    A = pd.read_csv(os.path.join(D16, 'author_tool', 'author_labels_Q_2026-11-04.csv'), dtype={'note': str})
    L1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv')).rename(columns={'label': 'claude'})
    M = A[['order', 'code', 'label', 'note']].rename(columns={'label': 'author'}).merge(L1, on='code')
    M['a'] = M.author.map(MAP); M['c'] = M.claude.map(MAP)
    assert set(D.code) == set(R.code) and len(D) == len(R), 'review incomplete: %d of %d' % (len(D), len(R))
    M = M.merge(D, on='code', how='left'); M['reviewed'] = M.final.notna()
    M['kind'] = M.code.map(dict(zip(R.code, R.kind))).fillna('agreed')
    M['f'] = np.where(M.reviewed, M.final.map(MAP), M.a)
    assert (M[~M.reviewed].a == M[~M.reviewed].c).all()
    dis = M[M.kind == 'disagree']; nt = M[M.kind == 'noted']
    res = dict(n=int(len(M)), reviewed=int(M.reviewed.sum()), disagreements=int(len(dis)), noted=int(len(nt)),
               resolved_as_author=int(((dis.f == dis.a) & (dis.f != dis.c)).sum()),
               resolved_as_claude=int(((dis.f == dis.c) & (dis.f != dis.a)).sum()),
               resolved_neither=int(((dis.f != dis.a) & (dis.f != dis.c)).sum()),
               noted_kept=int((nt.f == nt.a).sum()), noted_changed=int((nt.f != nt.a).sum()),
               noted_changed_to={k: int(v) for k, v in nt[nt.f != nt.a].f.value_counts().items()},
               basis={str(k or 'none'): int(v) for k, v in M[M.reviewed].basis.fillna('').replace('', 'none').value_counts().items()},
               consensus_counts={k: int(v) for k, v in M.f.value_counts().items()},
               author_counts={k: int(v) for k, v in M.a.value_counts().items()}, claude_counts={k: int(v) for k, v in M.c.value_counts().items()})
    # direction by type of disagreement
    typ = np.where(dis.a.isin(['P', 'N']) & dis.c.isin(['P', 'N']), 'P/N opposite', np.where(dis.a == 'U', 'author U', 'Claude U'))
    res['by_type'] = {t: dict(n=int((typ == t).sum()), as_author=int(((dis.f == dis.a) & (typ == t)).sum()), as_claude=int(((dis.f == dis.c) & (typ == t)).sum()),
                              neither=int(((dis.f != dis.a) & (dis.f != dis.c) & (typ == t)).sum())) for t in ('P/N opposite', 'author U', 'Claude U')}
    # round 2: consensus U trees with a second image candidate
    K = pd.read_csv(os.path.join(D16, 'cells_key.csv'), dtype={'idx': str})
    S = pd.read_csv(os.path.join(D16, 'sample.csv'), dtype={'idx': str}); S = S[S.used == 1]
    MK = M.merge(K[['code', 'city', 'idx']], on='code').merge(S[['city', 'idx', 'n_cand']], on=['city', 'idx'])
    U = MK[MK.f == 'U']; res['consensus_U'] = int(len(U)); res['consensus_U_with_second_image'] = int((U.n_cand > 1).sum())
    M[['order', 'code', 'author', 'claude', 'kind', 'reviewed', 'final', 'basis', 'judge_note', 'f']].rename(columns={'f': 'consensus'}) \
        .to_csv(os.path.join(OUT, 'labels_consensus_pass1.csv'), index=False)
    json.dump(res, open(os.path.join(OUT, 'consensus_summary.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
