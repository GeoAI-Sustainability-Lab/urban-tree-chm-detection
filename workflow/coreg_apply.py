# -*- coding: utf-8 -*-
"""Co-registration of CHM v2 (version of the final method): displacement of every image date of a city as the mean of two estimates, each minus its own constant sunward offset (median difference from ALS in the 16 ALS cities, the
city itself left out): (1) correlation of the map with building footprints, (2) with the annual NDVI composite. The same constant for the composite itself. Writes displacement.pkl and the inputs at the displaced positions."""
import sys, os, glob, pickle, numpy as np, pandas as pd; sys.path[:0] = ['workflow', 'workflow']
from coreg_fit import peak, mean, groups, OUT
AGREE = 8.0      # m: the two estimates of an image date must agree, otherwise the map keeps its released position
def estimates(mn=3):
    R = []
    for x in sorted(glob.glob(f'{OUT}/coreg56_*.pkl')):
        c = os.path.basename(x)[8:-4]; q = pickle.load(open(x, 'rb')); L = q['L']; g = float(np.median([r['g'] for _, r in L])); d = pd.Series(q['date']); lat = float(np.median(q['lat']))
        for b, ix in [('all', np.arange(len(d)))] + [(b, np.where(d == b)[0]) for b in d.unique() if b != 'NaT']:
            e = dict(city=c, date=b, windows=len(ix), g=g, lat=lat)
            for k in ('als', 'ndvi90', 'bld', 'als_ndvi90'):
                S, n = mean(L, ix, k); e[k + '_n'] = n
                if n >= mn: x_, y_, v = peak(S); e.update({k + '_x': x_ * g, k + '_y': -y_ * g, k + '_v': v})
            R.append(e)
    return pd.DataFrame(R)
def constants(R):
    """median sunward offset of the two estimates and of the composite; y is counted towards the pole of the hemisphere"""
    s = np.sign(R.lat); k = R[(R.date != 'all') & (R.als_v > .45) & (R.windows >= 6)]; sk = np.sign(k.lat); C = {n: (float((k[n + '_x'] - k.als_x).median()), float(((k[n + '_y'] - k.als_y) * sk).median())) for n in ('ndvi90', 'bld')}; a = R[(R.date == 'all') & (R.als_ndvi90_n >= 20)]; C['composite'] = (float(a.als_ndvi90_x.median()), float((a.als_ndvi90_y * np.sign(a.lat)).median())); return C
def displacement(R):
    out = []
    for c, r in R.groupby('city'):
        C = constants(R[R.city != c]); s = np.sign(r.lat.iloc[0]); E = {}
        for q in r.itertuples():
            v = [(getattr(q, n + '_x') - C[n][0], getattr(q, n + '_y') - s * C[n][1]) for n in ('ndvi90', 'bld') if np.isfinite(getattr(q, n + '_x', np.nan))]; gap = float(np.hypot(v[0][0] - v[1][0], v[0][1] - v[1][1])) if len(v) == 2 else np.nan; v = [] if gap > AGREE else v; E[q.date] = np.mean(v, 0) if v else (np.nan, np.nan); out.append(dict(city=c, date=q.date, windows=q.windows, dx=E[q.date][0], dy=E[q.date][1], n_est=len(v), gap=gap, als_x=getattr(q, 'als_x', np.nan), als_y=getattr(q, 'als_y', np.nan), als_v=getattr(q, 'als_v', np.nan), cx=C['composite'][0], cy=s * C['composite'][1]))
    return pd.DataFrame(out)
if __name__ == '__main__':
    R = estimates(); R.to_pickle(f'{OUT}/estimates.pkl'); D = displacement(R); D.to_pickle(f'{OUT}/displacement.pkl'); f = open(f'{OUT}/coreg_apply.log', 'w'); p = lambda *a: print(*a, file=f, flush=True); p('constants (all ALS cities)', {k: np.round(v, 2).tolist() for k, v in constants(R).items()}); k = D[(D.date != 'all') & (D.als_v > .3) & (D.windows >= 6)]; e = np.hypot(k.dx - k.als_x, k.dy - k.als_y); p('image dates with ALS', len(k), 'cities', k.city.nunique(), '| displacement of the map: median', np.hypot(k.als_x, k.als_y).median().round(2), 'range', np.hypot(k.als_x, k.als_y).min().round(1), np.hypot(k.als_x, k.als_y).max().round(1), '| error of the estimate: median', e.median().round(2), '90%', e.quantile(.9).round(2), 'max', e.max().round(2)); p(k.assign(err=e).round(1).to_string()); q = D[(D.date != 'all') & (D.windows >= 3)]; p('all 56 cities: image dates', len(q), 'without agreement', int((q.gap > AGREE).sum()), 'with one reference', int((q.n_est == 1).sum()), 'length of the estimated displacement median', np.hypot(q.dx, q.dy).median().round(2), 'above 5 m in', round(100 * (np.hypot(q.dx, q.dy) > 5).mean(), 1), '%'); p(q.assign(len=np.hypot(q.dx, q.dy))[['city', 'date', 'windows', 'dx', 'dy', 'len', 'n_est']].round(1).to_string()); print('done')
