# -*- coding: utf-8 -*-
"""Inputs of the fusion at the positions of one city for the displacements of free_disp.py: reg_free (windows of the regular grid, offsets of all other cities with laser scanning; only the four inputs of the map change) and reg_bench (all offsets from the benchmark cities).
Reads the positions of table56c.pkl (one empty position per map pixel); the files keep city, i0, lon and lat of every position. usage: free_feats.py <city> [seed]"""
import sys, os, time, numpy as np, pandas as pd
import feat; from feats56 import inputs; from positions import key
OUT = 'work/fusion'; O51 = 'work/validation'
if __name__ == '__main__':
    c = sys.argv[1]; S = sys.argv[2] if len(sys.argv) > 2 else '51'; t = time.time(); T = pd.read_pickle(f'{OUT}/table56c.pkl'); T = T[T.city == c]; lon, lat, date = T.lon.values, T.lat.values, T.date.astype(str)
    def look(D): r = D[(D.city == c) & (D.windows >= 3) & (D.n_est > 0)].set_index('date'); q = D[D.city == c]; return date.map(r.dx).astype(float).values, date.map(r.dy).astype(float).values, float(q.cx.iloc[0]), float(q.cy.iloc[0])
    os.makedirs(f'{O51}/reg_free', exist_ok=True); os.makedirs(f'{O51}/reg_bench', exist_ok=True); g = feat.ground(lat)
    dx, dy, cx, cy = look(pd.read_pickle(f'{O51}/disp_free_{S}.pkl')); M = feat.map_features(lon + np.nan_to_num(dx) / (111320 * np.cos(np.radians(lat))), lat + np.nan_to_num(dy) / 110540, g)[['m5', 'm9', 'c10', 'c30']].assign(**key(T)); M['dx'], M['dy'] = dx, dy; M.to_pickle(f'{O51}/reg_free/{c}_{S}.pkl')
    m = ''
    if S == '51': dx, dy, cx, cy = look(pd.read_pickle(f'{O51}/disp_bench_{S}.pkl')); B = inputs(lon, lat, dx, dy, cx, cy).assign(**key(T)); B['dx'], B['dy'] = dx, dy; B.to_pickle(f'{O51}/reg_bench/{c}.pkl'); m = f', benchmark offsets {np.isnan(dx).mean():.3f} without'
    big = ((T.tree == 1) & (T.h >= 8)).values; print(f"{c}: {len(T)} positions, without an estimate {M.dx.isna().mean():.3f}; trees >= 8 m with the map >= 2 m: main {(T.m5.values[big] >= 2).mean():.3f}, grid windows {(M.m5.values[big] >= 2).mean():.3f}{m}; {time.time() - t:.0f} s", flush=True); sys.stdout.flush(); os._exit(0)
