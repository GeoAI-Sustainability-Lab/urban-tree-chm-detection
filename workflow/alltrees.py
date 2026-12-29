# -*- coding: utf-8 -*-
"""All inventoried trees of a benchmark city: height of the released map, inputs at the co-registered position, probability and height of the models fitted without this city. Writes work/fusion/allc/<city>.pkl. usage: alltrees.py <city>"""
import sys, os, time, pickle, numpy as np, pandas as pd
import feat, inventory; from coreg_dev import near_box, OUT; from feats56 import inputs, lookup; from height56c import HeightV; from model import Fusion; from newcity import footprints, by_cell
if __name__ == '__main__':
    c = sys.argv[1]; t0 = time.time(); os.makedirs(f'{OUT}/allc', exist_ok=True); Q = pickle.load(open(f'{OUT}/fusion56c.pkl', 'rb')); Z = inventory.benchmark(c); lon, lat, g = Z.lon.values, Z.lat.values, feat.ground(Z.lat.values)
    O = np.array([(a, b) for a, b, _ in feat.blocks(*feat.pix(lon, lat))]); B = feat.building_share(lon, lat, g, near_box(by_cell(footprints(O, 60., feat.BLK), lon, lat)))
    date = pd.Series(Z.acq.dt.strftime('%Y-%m-%d').fillna('NaT').values); dx, dy, cx, cy = lookup(c, date, pd.read_pickle(f'{OUT}/displacement.pkl')); X = pd.concat([pd.DataFrame(dict(row=Z.row.values, lon=lon, lat=lat, h=Z.height_m.values.astype(np.float32), m5raw=feat.map_features(lon, lat, g).m5.values)), inputs(lon, lat, dx, dy, cx, cy), B], axis=1)
    X['date'], X['dx'], X['dy'] = date.values, dx.astype(np.float32), dy.astype(np.float32); X['score'] = Q['loco'][c].score(X).astype(np.float32); X['hf'] = Q['height_loco'][c].height(X).astype(np.float32); X.to_pickle(f'{OUT}/allc/{c}.pkl'); b = (X.h >= 8).values; t = Q['t']
    print(f"{c}: {len(X)} trees; >= 8 m {b.sum()}: released {(X.m5raw[b] >= 2).mean():.3f}, co-registered {(X.m5[b] >= 2).mean():.3f}, fusion {(X.score[b] > t).mean():.3f}; < 8 m {(X.m5raw[~b] >= 2).mean():.3f} {(X.m5[~b] >= 2).mean():.3f} {(X.score[~b] > t).mean():.3f}; {time.time() - t0:.0f} s", flush=True); sys.stdout.flush(); os._exit(0)
