# -*- coding: utf-8 -*-
"""More windows for image dates with fewer than eight: windows of 512 x 512 pixels centred on positions of the date (benchmark cities: inventoried trees; further cities: positions of the study), chosen at random and at least 256 pixels apart.
Adds them to coreg56_<city>.pkl (first version kept as coreg56a/<city>.pkl). usage: coreg_more.py <city>"""
import sys, os, pickle, shutil, time, numpy as np, pandas as pd; os.environ.update(DATA_ROOT='data_root', MS_ROOT='data_root', RAW_ROOT='data_root/raw_inventories'); sys.path[:0] = ['workflow', 'workflow', 'workflow']
import fusionlib as F, feat; from coreg56 import one, OUT; from coreg_dev import setup, N; from newcity2 import acquisition; from concurrent.futures import ThreadPoolExecutor
CS = 'work'; WANT, MINPOS = 8, 40
if __name__ == '__main__':
    c = sys.argv[1]; t = time.time(); os.makedirs(f'{OUT}/coreg56a', exist_ok=True); src = f'{OUT}/coreg56_{c}.pkl'; bak = f'{OUT}/coreg56a/{c}.pkl'
    if not os.path.exists(bak): shutil.copy(src, bak)
    q = pickle.load(open(bak, 'rb')); have = pd.Series(q['date']).value_counts(); bench = os.path.exists(f'{OUT}/all/{c}.pkl')
    if bench:
        import vlib; from dev_final import local_buildings; vlib.TAIPEI_CHM = f'data_root/cities/taipei_trees_chm.csv'; Z = vlib.load(c); lon, lat = Z.lon.values.astype(float), Z.lat.values.astype(float); date = pd.to_datetime(Z.acq, errors='coerce').dt.strftime('%Y-%m-%d').fillna('NaT').values
    else: T = pd.read_pickle(f'{OUT}/table56.pkl'); T = T[T.city == c]; lon, lat = T.lon.values, T.lat.values; date = acquisition(lon, lat).dt.strftime('%Y-%m-%d').fillna('NaT').values
    n = pd.Series(date).value_counts(); rng = np.random.default_rng(49); gx, gy = feat.pix(lon, lat); hx, hy = feat.pix(q['lon'], q['lat']); new = []
    for d in n.index:
        k0 = int(have.get(d, 0))
        if d == 'NaT' or n[d] < MINPOS or k0 >= WANT: continue
        ix = np.where(date == d)[0]; ix = rng.permutation(ix)[:4000]; P = [(a, b) for a, b, e in zip(hx, hy, q['date']) if e == d]
        for i in ix:
            if len(P) >= WANT: break
            if all(max(abs(gx[i] - a), abs(gy[i] - b)) >= 256 for a, b in P): P.append((gx[i], gy[i])); new.append((d, gx[i], gy[i]))
    if new:
        O = np.array([[int(x) - 128, int(y) - 128] for _, x, y in new]); wl, wa = F.lonlat((O[:, 0] + 128) * F.RES - F.R0, F.R0 - (O[:, 1] + 128) * F.RES); near = local_buildings(c, wl, wa) if bench else setup(c)[1]
        with ThreadPoolExecutor(4) as ex: L = list(ex.map(lambda i: one(c, O, near, '/nonexistent', i), range(len(O))))
        k = len(q['L']); q['L'] = q['L'] + [(k + i, r) for i, r in L]; q['date'] = np.r_[q['date'], [d for d, _, _ in new]]; q['lon'] = np.r_[q['lon'], wl]; q['lat'] = np.r_[q['lat'], wa]; pickle.dump(q, open(src, 'wb'))
    v = pd.Series(q['date']).value_counts(); print(f"{c}: {len(new)} windows added on {len(set(d for d, _, _ in new))} dates; positions on dates with >= 3 windows {sum(n[d] for d in n.index if v.get(d, 0) >= 3 and d != 'NaT') / len(date):.4f}, building share of the added windows {np.mean([r['bshare'] for _, r in L]) if new else np.nan:.2f}; {time.time() - t:.0f} s", flush=True); sys.stdout.flush(); os._exit(0)
