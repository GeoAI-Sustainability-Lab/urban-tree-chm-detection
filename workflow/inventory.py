# -*- coding: utf-8 -*-
"""Tree inventories. The 25 benchmark cities: one table per city, data_root/inventories/<city>.csv.gz, with the columns row, lon, lat, height_m (1 to 40 m) and acq (image date of the map at the tree); records of vacant sites, stumps and dead trees are not in these tables.
The 31 further cities: files of new_inventories.py. The windows of all cities are listed in data/windows.csv."""
import numpy as np, pandas as pd

BENCHMARK = ['adelaide', 'amsterdam', 'barcelona', 'berlin', 'bogota', 'bologna', 'bordeaux', 'buenosaires', 'camden', 'christchurch', 'dublin', 'edinburgh', 'hongkong', 'lacounty', 'lyon', 'milano', 'paris', 'saopaulo', 'sydney', 'taichung', 'taipei', 'tokyo', 'vancouver', 'wellington', 'wien']
FURTHER = ['alcobendas', 'batonrouge', 'belfast', 'bratislava', 'breda', 'cali', 'dortmund', 'geelong', 'lasvegas', 'leipzig', 'maipu', 'neuss', 'nottingham', 'oakville', 'pereira', 'pittsburgh', 'plano', 'recife', 'rennes', 'riverside', 'rotterdam', 'sanjose', 'siouxfalls', 'strasbourg', 'tallahassee', 'tempe', 'toulouse', 'tours', 'victoria', 'wuerzburg', 'zwolle']
CITIES = BENCHMARK + FURTHER          # order of the cities in table56.pkl


def benchmark(c):
    """all inventoried trees of a benchmark city"""
    return pd.read_csv(f'data_root/inventories/{c}.csv.gz', parse_dates=['acq'])


def further(c):
    """trees with a valid position; the main cluster within 0.6 degree of the median; records without a height stay as occupied positions (h = NaN); one record per coordinate"""
    d = pd.read_pickle(f'work/fusion/inv/raw_{c}.pkl'); d = d[d.lon.notna() & d.lat.notna()].astype(dict(lon=float, lat=float)); d['h'] = pd.to_numeric(d.h, errors='coerce')
    m = np.median(d.loc[d.h.between(1, 40), ['lon', 'lat']].values, 0); d = d[(np.abs(d.lon - m[0]) < 0.6) & (np.abs(d.lat - m[1]) < 0.6)]
    d.loc[~d.h.between(1, 40), 'h'] = np.nan; return d.drop_duplicates(['lon', 'lat']).reset_index(drop=True)


def trees(c): return benchmark(c).rename(columns=dict(height_m='h'))[['lon', 'lat', 'h']] if c in BENCHMARK else further(c)


def windows(c):
    """column and row of the upper left pixel of the windows of 256 x 256 pixels (map pixels, 2^25 around the globe)"""
    w = pd.read_csv('data/windows.csv'); return w[w.city == c].sort_values('window')[['column', 'row']].values.astype(int)
