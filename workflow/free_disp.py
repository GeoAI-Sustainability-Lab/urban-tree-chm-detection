# -*- coding: utf-8 -*-
"""Displacement per image date from the windows of the regular grid (coreg_free.py), with constant offsets of the other ALS cities, against the main analysis (windows around inventoried trees) and against ALS.
Writes disp_free.pkl (offsets of all other ALS cities) and disp_bench.pkl (offsets of the benchmark ALS cities only; windows around the inventory in the benchmark cities, grid windows in the further cities), free_disp.json and free_disp.log."""
import sys, os, json, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from coreg_fit import peak, mean, OUT; from coreg_apply import constants, AGREE; from scipy.stats import wilcoxon
CS = 'work'; O51 = f'{CS}/validation'; SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 51
def est(q, c, mn=3):
    L = q['L']; d = np.asarray(q['date']).astype(str); g = float(np.median([r['g'] for _, r in L])); lat = float(np.median(q['lat'])); R = []
    for b in pd.unique(d):
        ix = np.where(d == b)[0]; e = dict(city=c, date=b, windows=len(ix), g=g, lat=lat)
        for k in ('ndvi90', 'bld'):
            S, n = mean(L, ix, k)
            if n >= mn: x, y, v = peak(S); e.update({k + '_x': x * g, k + '_y': -y * g, k + '_v': v})
        R.append(e)
    return R
def disp(R, K):
    """R: estimates; K(city): table that gives the constant offsets"""
    out = []
    for c, r in R.groupby('city'):
        C = constants(K(c)); s = np.sign(r.lat.iloc[0])
        for q in r.itertuples():
            v = [(getattr(q, n + '_x') - C[n][0], getattr(q, n + '_y') - s * C[n][1]) for n in ('ndvi90', 'bld') if np.isfinite(getattr(q, n + '_x', np.nan))]; gap = float(np.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1])) if len(v) == 2 else np.nan; v = [] if gap > AGREE else v; m = np.mean(v, 0) if v else (np.nan, np.nan); out.append(dict(city=c, date=q.date, windows=q.windows, dx=m[0], dy=m[1], n_est=len(v), gap=gap, cx=C['composite'][0], cy=s * C['composite'][1]))
    return pd.DataFrame(out)
if __name__ == '__main__':
    R = pd.read_pickle(f'{OUT}/estimates.pkl'); D = pd.read_pickle(f'{OUT}/displacement.pkl'); T = pd.read_pickle(f'{OUT}/table56c.pkl'); cities = sorted(T.city.unique()); bench = set(T.city[T.set == 'benchmark'].unique()); f = open(f'{O51}/free_disp_{SEED}.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); J = {}
    Q = {c: pickle.load(open(f'{O51}/free/{c}_{SEED}.pkl', 'rb')) for c in cities}; F = pd.DataFrame(sum([est(Q[c], c) for c in cities if len(Q[c]['L'])], [])); F.to_pickle(f'{O51}/est_free_{SEED}.pkl'); info = pd.concat([Q[c]['info'].assign(city=c) for c in cities])
    A = disp(F[F.windows >= 3], lambda c: R[R.city != c]); A.to_pickle(f'{O51}/disp_free_{SEED}.pkl'); X = D[(D.date != 'all')][['city', 'date', 'windows', 'dx', 'dy', 'als_x', 'als_y', 'als_v']].merge(A, on=['city', 'date'], how='left', suffixes=('', '_f')); n = T.groupby(['city', 'date']).size().rename('positions').reset_index(); n['date'] = n.date.astype(str); X = X.merge(n, on=['city', 'date'], how='left')
    m = X[X.windows >= 3]; ok = m.dx_f.notna(); tot = len(T); J['dates'] = dict(main=len(m), main_est=int(m.dx.notna().sum()), grid_est=int(ok.sum()), positions_main=float(m.positions[m.dx.notna()].sum() / tot), positions_grid=float(X.positions[X.dx_f.notna()].sum() / tot), grid_dates_with_windows=int((info.windows >= 3).sum()), dates_all=int(len(info)), windows=int(info.windows.sum())); p('city dates of the main analysis', len(m), 'with an estimate', int(m.dx.notna().sum()), '; grid windows', int(ok.sum()), '| share of positions on dates with an estimate: main', round(100 * J['dates']['positions_main'], 2), 'grid', round(100 * J['dates']['positions_grid'], 2)); p('all dates that hold positions', len(info), 'with at least 3 grid windows', int((info.windows >= 3).sum()), 'grid windows', int(info.windows.sum()))
    d = np.hypot(m.dx - m.dx_f, m.dy - m.dy_f).dropna(); J['diff'] = dict(median=float(d.median()), p90=float(d.quantile(.9)), max=float(d.max()), n=len(d)); p('distance between the two estimates (m)', J['diff'])
    k = X[(X.als_v > .3) & (X.windows >= 6)].copy(); b = np.hypot(k.als_x, k.als_y); a0 = np.hypot(k.dx - k.als_x, k.dy - k.als_y); a1 = np.hypot(k.dx_f - k.als_x, k.dy_f - k.als_y); w = k.city != 'wuerzburg'; q = lambda v: dict(median=float(v.median()), p90=float(v.quantile(.9)), max=float(v.max()), n=int(v.notna().sum()))
    J['als'] = dict(before=q(b[w]), main=q(a0[w]), grid=q(a1[w]), better=int((a1[w] < b[w]).sum()), cities=int(k.city[w].nunique()), p=float(wilcoxon(a0[w & a1.notna()], a1[w & a1.notna()]).pvalue)); p('distance to ALS (23 cities with laser scanning)', json.dumps(J['als'])); p(k.assign(before=b, main=a0, grid=a1)[['city', 'date', 'windows', 'windows_f', 'before', 'main', 'grid']].round(1).to_string())
    B = R[R.city.isin(bench)]; main_b = disp(R[(R.date != 'all') & (R.windows >= 3) & R.city.isin(bench)], lambda c: B[B.city != c]); grid_f = disp(F[(F.windows >= 3) & ~F.city.isin(bench)], lambda c: B); E = pd.concat([main_b, grid_f], ignore_index=True); E.to_pickle(f'{O51}/disp_bench_{SEED}.pkl'); J['bench_constants'] = {k_: [float(x) for x in v] for k_, v in constants(B).items()}; J['bench_als'] = dict(dates=int(((B.date != 'all') & (B.als_v > .45) & (B.windows >= 6)).sum()), cities=int(B[(B.date != 'all') & (B.als_v > .45) & (B.windows >= 6)].city.nunique()))
    y = X.merge(E[['city', 'date', 'dx', 'dy']].rename(columns=dict(dx='dx_b', dy='dy_b')), on=['city', 'date'], how='left'); y = y[(y.als_v > .3) & (y.windows >= 6) & ~y.city.isin(bench) & (y.city != 'wuerzburg')]; J['bench_grid_als'] = dict(before=q(np.hypot(y.als_x, y.als_y)), after=q(np.hypot(y.dx_b - y.als_x, y.dy_b - y.als_y)), cities=int(y.city.nunique())); p('offsets of the benchmark cities and grid windows, further cities against ALS', json.dumps(J['bench_grid_als'])); p('constants of the benchmark cities', J['bench_constants'], J['bench_als'])
    json.dump(J, open(f'{O51}/free_disp_{SEED}.json', 'w'), indent=1); print(json.dumps({k_: J[k_] for k_ in ('dates', 'diff', 'als', 'bench_grid_als')}, indent=0))
