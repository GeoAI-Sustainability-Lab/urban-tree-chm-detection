# -*- coding: utf-8 -*-
"""Windows and layers of a city for the co-registration: windows of 256 x 256 pixels, building footprints near a box, folder of the laser scanning windows."""
import pickle, pandas as pd, shapely
import fusionlib as F, inventory; from newcity import by_cell
OUT = 'work/fusion'; N = f'{OUT}/new'; ALS = 'work/als'
def near_box(wkb):
    """footprints (Web Mercator) as a function of a box"""
    G = shapely.transform(shapely.from_wkb(wkb), lambda x: F.merc(x[:, 0], x[:, 1])); tr = shapely.STRtree(G); return lambda bx: G[tr.query(bx)]
def setup(c):
    Z = pickle.load(open(f'{N}/s1_{c}.pkl', 'rb')); b = Z['bld']
    if c in inventory.BENCHMARK: P = pd.read_pickle(f'{N}/pos_{c}.pkl'); b = by_cell(b, P.lon, P.lat)
    return Z['origin'][:, :2].astype(int), near_box(b), ALS
