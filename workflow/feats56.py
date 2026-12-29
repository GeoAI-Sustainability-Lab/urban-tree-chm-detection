# -*- coding: utf-8 -*-
"""Inputs of the fusion at co-registered positions: CHM v2 at the position moved by the displacement of its image date, NDVI composite at the position moved by its sunward offset. usage: feats56.py <city> <pos|all>"""
import sys, os, time, numpy as np, pandas as pd; os.environ.update(DATA_ROOT='data_root', MS_ROOT='data_root', RAW_ROOT='data_root/raw_inventories'); sys.path[:0] = ['workflow', 'workflow', 'workflow']
import feat, fusionlib as F
CS = 'work'; OUT = f'{CS}/fusion'
def lookup(city, date, D, mn=3):
    """displacement (m, east and north) for the image date of every position; zero where no estimate exists"""
    r = D[(D.city == city) & (D.date != 'all') & (D.windows >= mn) & (D.n_est > 0)].set_index('date'); return date.map(r.dx).astype(float).values, date.map(r.dy).astype(float).values, float(D[D.city == city].cx.iloc[0]), float(D[D.city == city].cy.iloc[0])
def inputs(lon, lat, dx, dy, cx, cy):
    g = feat.ground(lat); mv = lambda a, b: (lon + a / (111320 * np.cos(np.radians(lat))), lat + b / 110540); x, y = mv(np.nan_to_num(dx), np.nan_to_num(dy)); M = feat.map_features(x, y, g); x, y = mv(cx, cy); A = feat.annual(x, y); return pd.concat([M[['m5', 'm9', 'c10', 'c30', 'nodata']], A[['p90', 'p50', 'p10', 'p50m']]], axis=1)
if __name__ == '__main__':
    c, what = sys.argv[1], sys.argv[2]; t = time.time(); D = pd.read_pickle(f'{OUT}/displacement.pkl'); os.makedirs(f'{OUT}/reg', exist_ok=True)
    if what == 'pos':
        from newcity2 import acquisition; T = pd.read_pickle(f'{OUT}/table56.pkl'); i = np.where(T.city == c)[0]; lon, lat = T.lon.values[i], T.lat.values[i]; date = acquisition(lon, lat).dt.strftime('%Y-%m-%d').fillna('NaT')
    else:
        import vlib; vlib.TAIPEI_CHM = f'data_root/cities/taipei_trees_chm.csv'; Z = vlib.load(c); X = pd.read_pickle(f'{OUT}/all/{c}.pkl'); assert (Z.row.values == X.row.values).all(); lon, lat = X.lon.values.astype(float), X.lat.values.astype(float); date = pd.Series(pd.to_datetime(Z.acq, errors='coerce').dt.strftime('%Y-%m-%d').fillna('NaT').values)
    dx, dy, cx, cy = lookup(c, date, D); R = inputs(lon, lat, dx, dy, cx, cy); R['date'], R['dx'], R['dy'] = date.values, dx.astype(np.float32), dy.astype(np.float32); R.to_pickle(f'{OUT}/reg/{c}_{what}.pkl'); o = T.m5.values[i] if what == 'pos' else X.m5.values
    big = ((T.tree == 1) & (T.h >= 8)).values[i] if what == 'pos' else (X.h >= 8).values; em = (T.tree == 0).values[i] if what == 'pos' else np.zeros(len(X), bool); print(f"{c} {what}: {len(R)} positions, without an estimate {np.isnan(dx).mean():.3f}; CHM v2 >= 2 m at trees >= 8 m {(o[big] >= 2).mean():.3f} -> {(R.m5.values[big] >= 2).mean():.3f}" + (f", at empty positions {(o[em] >= 2).mean():.3f} -> {(R.m5.values[em] >= 2).mean():.3f}" if em.any() else '') + f'; {time.time() - t:.0f} s', flush=True); sys.stdout.flush(); os._exit(0)
