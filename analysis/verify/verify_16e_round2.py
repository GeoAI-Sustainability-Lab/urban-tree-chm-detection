# -*- coding: utf-8 -*-
"""Stage 16e  Round-2 agreement and the author's repeat agreement.

Inputs: the author's round-2 labels (page database dump or CSV export) and the assistant's labels
(streetview16/round2c/labels_claude_r2.csv). Codes map to trees through streetview16/round2c/round2_key.csv
(kind r2 = second image of a consensus-U tree, kind rep = re-rendered stage-16 pass-1 cell).
Reports
  round 2 (95 second images): 3-class agreement and kappa, judged-only agreement and kappa (bootstrap 2000), and the list
  of cells to settle (labels differ, Y counted as P);
  author repeat (60 cells): the author's repeat label against the author's own pass-1 label on the same image, measured
  as the assistant's stage-16 repeat (cells judged P or N both times: agreement and kappa).
Output: streetview16/round2c/round2_agreement.json, round2_to_settle.csv
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import DATA
import verify_16b_author as A

D16 = os.path.join(DATA, 'streetview16'); R2 = os.path.join(D16, 'round2c')


def main(src):
    rater, L = next(iter(A.read_source(src).items()))
    K = pd.read_csv(os.path.join(R2, 'round2_key.csv'))
    C = pd.read_csv(os.path.join(R2, 'labels_claude_r2.csv'))
    M = K.merge(L[['code', 'label', 'note']].rename(columns={'label': 'author'}), on='code', how='left')
    assert M.author.notna().all(), 'author round 2 incomplete: %d of %d' % (M.author.notna().sum(), len(M))
    M['a'] = M.author.map(A.MAP)
    rng = np.random.default_rng(A.SEED + 19)
    # round 2 between raters
    T = M[M.kind == 'r2'].merge(C.rename(columns={'label': 'claude'}), on='code')
    assert len(T) == 95
    T['c'] = T.claude.map(A.MAP)
    J = T[T.a.isin(['P', 'N']) & T.c.isin(['P', 'N'])]
    res = dict(rater=rater, round2=dict(
        n=int(len(T)), agree_3class=float((T.a == T.c).mean()), kappa_3class=A.kappa(T.a, T.c, ['P', 'N', 'U']),
        kappa_3class_ci=A.boot_kappa(T.a.values, T.c.values, ['P', 'N', 'U'], rng),
        n_both_judged=int(len(J)), agree_PN=float((J.a == J.c).mean()) if len(J) else None,
        kappa_PN=A.kappa(J.a, J.c, ['P', 'N']) if len(J) else None, kappa_PN_ci=A.boot_kappa(J.a.values, J.c.values, ['P', 'N'], rng),
        author_counts={k: int(v) for k, v in T.a.value_counts().items()}, claude_counts={k: int(v) for k, v in T.c.value_counts().items()},
        to_settle=int((T.a != T.c).sum())))
    T[T.a != T.c][['code', 'orig_code', 'author', 'claude', 'note', 'reason']].to_csv(os.path.join(R2, 'round2_to_settle.csv'), index=False)
    # author's repeat against the author's own pass 1
    P1 = pd.read_csv(os.path.join(D16, 'author_tool', 'author_labels_Q_2026-11-04.csv'))[['code', 'label']].rename(columns={'code': 'orig_code', 'label': 'p1'})
    Rp = M[M.kind == 'rep'].merge(P1, on='orig_code'); Rp['b'] = Rp.p1.map(A.MAP)
    assert len(Rp) == 60
    B = Rp[Rp.a.isin(['P', 'N']) & Rp.b.isin(['P', 'N'])]
    res['author_repeat'] = dict(n=int(len(Rp)), agree_3class=float((Rp.a == Rp.b).mean()), n_both_judged=int(len(B)),
                                agree_PN=float((B.a == B.b).mean()) if len(B) else None, kappa_PN=A.kappa(B.a, B.b, ['P', 'N']) if len(B) else None)
    json.dump(res, open(os.path.join(R2, 'round2_agreement.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main(sys.argv[1])
