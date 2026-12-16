# -*- coding: utf-8 -*-
"""ETH Global Canopy Height 2020 (Lang et al., 2023; 10 m, EPSG:4326, 3 x 3 degree COG tiles named by their south-west corner,
no data = 255) at every tree of the pre-v21 frame and at the control positions of gap_sample.py (input of verify stage 22).

Usage: python3 eth_sample.py <city> [...]
Writes $S/cities/<city>_eth10.csv   (row, eth_pt, eth_max3; row = row position in the city table)
       $S/cities/<city>_ctrl_eth.csv (same row order as <city>_ctrl.csv: kind, eth_pt, eth_max3) when the control file exists.
eth_pt = value of the pixel containing the point, eth_max3 = maximum of the 3 x 3 pixel block around it.
Tiles are kept in $S/tmp_tiles/eth (about 70 MB each) because neighbouring cities share them."""
import os, sys, math, subprocess, time
import numpy as np, pandas as pd, rasterio
from scipy.ndimage import maximum_filter
S = 'data_root'
sys.path.insert(0, os.path.join(S, 'ms6', 'verify'))
from vlib import load
URL = 'https://libdrive.ethz.ch/index.php/s/cO8or7iOe5dT2Rt/download?path=%2F3deg_cogs&files=ETH_GlobalCanopyHeight_10m_2020_{n}_Map.tif'
TD = os.path.join(S, 'tmp_tiles', 'eth'); os.makedirs(TD, exist_ok=True)

def tile_name(lon, lat):
    la = int(math.floor(lat / 3) * 3); lo = int(math.floor(lon / 3) * 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"

def get(n):
    f = os.path.join(TD, n + '.tif')
    if os.path.exists(f) and os.path.getsize(f) > 10000: return f
    for k in range(4):
        rc = subprocess.run(['curl', '-sS', '-L', '-f', '-m', '1800', '-o', f, URL.format(n=n)], capture_output=True)
        if rc.returncode == 0 and os.path.getsize(f) > 10000: return f
        time.sleep(15)
    print('DOWNLOAD FAILED', n, rc.stderr.decode()[:200], flush=True); return None

def sample(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    pt = np.full(len(lon), np.nan, dtype=np.float32); mx = np.full(len(lon), np.nan, dtype=np.float32)
    names = np.array([tile_name(a, b) for a, b in zip(lon, lat)])
    for n in np.unique(names):
        f = get(n); idx = np.where(names == n)[0]
        if f is None: continue
        with rasterio.open(f) as s:
            inv = ~s.transform; cc, rr = inv * (lon[idx], lat[idx]); cc = np.floor(cc).astype(int); rr = np.floor(rr).astype(int)
            r0, r1 = max(rr.min() - 2, 0), min(rr.max() + 3, s.height); c0, c1 = max(cc.min() - 2, 0), min(cc.max() + 3, s.width)
            A = s.read(1, window=((r0, r1), (c0, c1))).astype(np.float32)
        A[A >= 255] = np.nan
        A3 = maximum_filter(np.nan_to_num(A, nan=-1), size=3)
        ok = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)
        pt[idx[ok]] = A[rr[ok] - r0, cc[ok] - c0]; v = A3[rr[ok] - r0, cc[ok] - c0]; v[v < 0] = np.nan; mx[idx[ok]] = v
    return pt, mx

if __name__ == '__main__':
    for c in sys.argv[1:]:
        t0 = time.time()
        f1 = os.path.join(S, 'cities', f'{c}_eth10.csv')
        if not os.path.exists(f1):
            T = load(c, keep_nontree=True); pt, mx = sample(T.lon.values, T.lat.values)
            pd.DataFrame(dict(row=T.row.values, eth_pt=pt, eth_max3=mx)).to_csv(f1, index=False)
            print(c, 'trees', len(T), 'missing', int(np.isnan(pt).sum()), 'pt>=3', round(float(np.nanmean(pt >= 3)), 3), f'{time.time() - t0:.0f}s', flush=True)
        fc = os.path.join(S, 'cities', f'{c}_ctrl.csv'); f2 = os.path.join(S, 'cities', f'{c}_ctrl_eth.csv')
        if os.path.exists(fc) and not os.path.exists(f2):
            D = pd.read_csv(fc); pt, mx = sample(D.lon.values, D.lat.values)
            pd.DataFrame(dict(kind=D.kind.values, eth_pt=pt, eth_max3=mx)).to_csv(f2, index=False)
            print(c, 'ctrl', len(D), 'missing', int(np.isnan(pt).sum()), flush=True)
