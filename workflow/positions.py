# -*- coding: utf-8 -*-
"""One record per sampled position, and safe access to the files that hold the inputs of a city.
Every file with inputs carries the columns city, i0 (row of the position in table56.pkl), lon and lat. take() picks the records that belong to a table of positions and stops if a record is missing, repeated or at another place."""
import numpy as np, pandas as pd


def unique_pixels(T, column, row):
    """One empty position per pixel of the map and city. The empty positions were drawn by moving a tree along its street by up to 150 m; moves beyond the end of the street segment were set to the end,
    so that many records shared one place. The inputs are read by pixel, so records of the same pixel are the same position; the first one is kept. Trees are records of the inventories and stay.
    column, row: pixel of the map at every record. Adds the column i0, the row of the record in T."""
    T = T.assign(i0=np.arange(len(T)), column_=np.asarray(column, np.int64), row_=np.asarray(row, np.int64))
    repeated = T.duplicated(['city', 'column_', 'row_', 'tree']) & (T.tree == 0)
    return T[~repeated].drop(columns=['column_', 'row_']).reset_index(drop=True)


def key(T):
    """columns that identify the positions of T in a file with inputs"""
    return dict(city=T.city.values, i0=T.i0.values.astype(np.int64), lon=T.lon.values.astype(float), lat=T.lat.values.astype(float))


def take(R, T, city):
    """records of the file R for the positions of the city in T, in the order of T"""
    q = T[(T.city == city).values]
    if set(R.city) != {city}: raise ValueError(f'the file holds {sorted(set(R.city))}, not {city}')
    if R.i0.duplicated().any(): raise ValueError(f'{city}: repeated positions in the file')
    missing = int((~q.i0.isin(R.i0)).sum())
    if missing: raise ValueError(f'{city}: {missing} of {len(q)} positions are not in the file')
    r = R.set_index('i0').loc[q.i0.values].reset_index()
    if not (np.allclose(r.lon, q.lon, rtol=0, atol=1e-9) and np.allclose(r.lat, q.lat, rtol=0, atol=1e-9)): raise ValueError(f'{city}: coordinates of the file and of the table differ')
    return r
