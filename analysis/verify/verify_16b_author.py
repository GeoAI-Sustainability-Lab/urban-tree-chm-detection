# -*- coding: utf-8 -*-
"""Stage 16b  Agreement between an author's labels (labelling page) and the stage-16 pass-1 labels.

Input, either
  * a directory written by the artifact database read (out_dir): <dir>/raters/<rater id>/labels/<code>.json, one file per cell, or
  * the CSV exported from the page (order, code, label, first_label, note, seconds, labelled_at, edits, rater).
The author's labels are compared with the pass-1 labels on the same image (labels_pass1.csv; A counted as N, Y as P).

Reported for each rater
  n cells and whether they are the first n of the fixed order (the page does not allow skipping, so they should be);
  3-class agreement (P, N, U) and Cohen's kappa, both raters' U shares, agreement on judgeable versus not;
  among cells both raters judged (P or N): agreement and Cohen's kappa (the measure used for the stage-16 repeat),
  each rater's share of P, and the discordant counts (author P / pass-1 N and the reverse);
  bootstrap 95 % intervals for the kappas (2000 resamples, seed SEED + 16), Wilson intervals for the agreements;
  median seconds per cell and the number of edited labels.
Results go to streetview16/author_tool/agreement_<rater>.json; nothing is written to the fact register here.
Usage: python3 verify/verify_16b_author.py <dir or csv> [<dir or csv> ...]
"""
import os, sys, json, glob, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import DATA

D16 = os.path.join(DATA, 'streetview16'); OUT = os.path.join(D16, 'author_tool')
SEED = 20261104
MAP = {'P': 'P', 'Y': 'P', 'N': 'N', 'A': 'N', 'U': 'U'}


def wilson(k, n, z=1.96):
    if n == 0: return None, None, None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def kappa(a, b, cats):
    a = np.asarray(a); b = np.asarray(b); n = len(a)
    if n == 0: return None
    po = float((a == b).mean()); pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def boot_kappa(a, b, cats, rng, B=2000):
    a = np.asarray(a); b = np.asarray(b); n = len(a); ks = []
    if n < 2: return None, None
    for _ in range(B):
        i = rng.integers(0, n, n); k = kappa(a[i], b[i], cats)
        if k is not None and not math.isnan(k): ks.append(k)
    return (float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))) if ks else (None, None)


def read_source(src):
    """-> dict rater -> DataFrame(code, label, first, i, ms, edits, note)"""
    out = {}
    if os.path.isdir(src):
        for f in glob.glob(os.path.join(src, '**', 'labels', '*.json'), recursive=True):
            rater = os.path.basename(os.path.dirname(os.path.dirname(f)))
            d = json.load(open(f, encoding='utf-8')); d = d.get('data', d)
            out.setdefault(rater, []).append(dict(code=d['code'], label=d['label'], first=d.get('first', d['label']), i=int(d['i']),
                                                  ms=float(d.get('ms', 0)), edits=int(d.get('edits', 0)), note=d.get('note', '')))
        return {r: pd.DataFrame(v) for r, v in out.items()}
    C = pd.read_csv(src, dtype={'code': str, 'note': str})
    rater = str(C.rater.dropna().iloc[0]) if 'rater' in C and C.rater.notna().any() else os.path.splitext(os.path.basename(src))[0]
    C = C.rename(columns={'first_label': 'first', 'order': 'i'}); C['ms'] = C.seconds.astype(float) * 1000
    return {rater: C[['code', 'label', 'first', 'i', 'ms', 'edits', 'note']]}


def analyse(rater, A):
    L1 = pd.read_csv(os.path.join(D16, 'labels_pass1.csv'))
    order = pd.read_csv(os.path.join(OUT, 'order_key.csv'))
    M = A.merge(L1.rename(columns={'label': 'ref'}), on='code', how='left')
    assert M.ref.notna().all(), 'codes not in pass 1: %s' % M[M.ref.isna()].code.tolist()[:5]
    M['a'] = M.label.map(MAP); M['b'] = M.ref.map(MAP)
    n = len(M); first_n = set(order.code[:n]) == set(M.code)
    rng = np.random.default_rng(SEED + 16)
    cats3 = ['P', 'N', 'U']
    agree3 = int((M.a == M.b).sum()); k3 = kappa(M.a, M.b, cats3); k3ci = boot_kappa(M.a.values, M.b.values, cats3, rng)
    ja = M.a != 'U'; jb = M.b != 'U'
    J = M[ja & jb]; nj = len(J)
    agreePN = int((J.a == J.b).sum()); kPN = kappa(J.a, J.b, ['P', 'N']); kPNci = boot_kappa(J.a.values, J.b.values, ['P', 'N'], rng)
    conf = pd.crosstab(pd.Categorical(M.a, cats3), pd.Categorical(M.b, cats3)).reindex(index=cats3, columns=cats3, fill_value=0)
    res = dict(rater=rater, n=int(n), first_n_of_order=bool(first_n),
               agree_3class=dict(zip(('p', 'lo', 'hi'), wilson(agree3, n))), k=agree3, kappa_3class=k3, kappa_3class_ci=k3ci,
               U_share_author=float((M.a == 'U').mean()), U_share_pass1=float((M.b == 'U').mean()),
               judgeable_agree=float((ja == jb).mean()), kappa_judgeable=kappa(ja.astype(int), jb.astype(int), [0, 1]),
               n_both_judged=int(nj), agree_PN=dict(zip(('p', 'lo', 'hi'), wilson(agreePN, nj))), k_PN=agreePN, kappa_PN=kPN, kappa_PN_ci=kPNci,
               P_share_author_judged=float((J.a == 'P').mean()) if nj else None, P_share_pass1_judged=float((J.b == 'P').mean()) if nj else None,
               author_P_pass1_N=int(((J.a == 'P') & (J.b == 'N')).sum()), author_N_pass1_P=int(((J.a == 'N') & (J.b == 'P')).sum()),
               confusion_author_rows_pass1_cols={r: {c: int(conf.loc[r, c]) for c in cats3} for r in cats3},
               seconds_median=float(np.median(M.ms) / 1000), n_edited=int((M.edits > 0).sum()), n_young=int((M.label == 'Y').sum()))
    return res


def main(srcs):
    os.makedirs(OUT, exist_ok=True)
    for src in srcs:
        for rater, A in read_source(src).items():
            r = analyse(rater, A.sort_values('i').reset_index(drop=True))
            fn = os.path.join(OUT, 'agreement_%s.json' % ''.join(ch for ch in rater if ch.isalnum() or ch in '_-')[:40])
            json.dump(r, open(fn, 'w'), ensure_ascii=False, indent=1, default=float)
            print(json.dumps(r, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main(sys.argv[1:])
