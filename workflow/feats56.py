# -*- coding: utf-8 -*-
"""Inputs of the fusion at the co-registered positions: the map at the position moved by the displacement of its image date, the NDVI composite at the position moved by its own constant offset.
Writes work/fusion/reg/<city>_pos.pkl for all sampled positions of the city. usage: feats56.py <city>"""
import sys, os, time, numpy as np, pandas as pd
import feat, fusionlib as F; from positions import key; from newcity2 import acquisition
OUT = 'work/fusion'
def lookup(city, date, D, mn=3):
    """displacement (m, east and north) for the image date of every position; zero where no estimate exists"""
    r = D[(D.city == city) & (D.date != 'all') & (D.windows >= mn) & (D.n_est > 0)].set_index('date'); return date.map(r.dx).astype(float).values, date.map(r.dy).astype(float).values, float(D[D.city == city].cx.iloc[0]), float(D[D.city == city].cy.iloc[0])
def inputs(lon, lat, dx, dy, cx, cy):
    g = feat.ground(lat); mv = lambda a, b: (lon + a / (111320 * np.cos(np.radians(lat))), lat + b / 110540); x, y = mv(np.nan_to_num(dx), np.nan_to_num(dy)); M = feat.map_features(x, y, g); x, y = mv(cx, cy); A = feat.annual(x, y); return pd.concat([M[['m5', 'm9', 'c10', 'c30', 'nodata']], A[['p90', 'p50', 'p10', 'p50m']]], axis=1)
if __name__ == '__main__':
    c = sys.argv[1]; t = time.time(); D = pd.read_pickle(f'{OUT}/displacement.pkl'); os.makedirs(f'{OUT}/reg', exist_ok=True); T = pd.read_pickle(f'{OUT}/table56.pkl'); T['i0'] = np.arange(len(T)); T = T[T.city == c]; lon, lat = T.lon.values, T.lat.values; date = acquisition(lon, lat).dt.strftime('%Y-%m-%d').fillna('NaT')
    dx, dy, cx, cy = lookup(c, date, D); R = inputs(lon, lat, dx, dy, cx, cy).assign(**key(T)); R['date'], R['dx'], R['dy'] = date.values, dx.astype(np.float32), dy.astype(np.float32); R.to_pickle(f'{OUT}/reg/{c}_pos.pkl')
    big, em, o = ((T.tree == 1) & (T.h >= 8)).values, (T.tree == 0).values, T.m5.values; print(f"{c}: {len(R)} positions, without an estimate {np.isnan(dx).mean():.3f}; map >= 2 m at trees >= 8 m {(o[big] >= 2).mean():.3f} -> {(R.m5.values[big] >= 2).mean():.3f}, at empty positions {(o[em] >= 2).mean():.3f} -> {(R.m5.values[em] >= 2).mean():.3f}; {time.time() - t:.0f} s", flush=True); sys.stdout.flush(); os._exit(0)
