# -*- coding: utf-8 -*-
"""Stage 0: source inventory (full-file SHA-256) of every table the manuscript numbers are computed from,
plus the pipeline scripts that produced the per-tree tables. Also Koppen-Geiger class per city (Beck et al. 2018)."""
import os, glob, sys
sys.path.insert(0, os.path.dirname(__file__))
from vlib import *
import rasterio

log('stage 0  source inventory')
src = {}
def add(label, path):
    if os.path.exists(path):
        src[label] = dict(path=os.path.relpath(path, DATA), bytes=os.path.getsize(path), sha256=sha256(path))
for c in CITIES:
    add(f'{c}.canyon_table', table_path(c))
    if True:
        add(f'{c}.std_inventory', os.path.join(DATA, 'cities', f'{c}_trees_std.csv'))
        add(f'{c}.chm_sample', os.path.join(DATA, 'cities', f'{c}_trees_chm.csv'))
add('taipei.inventory_raw', os.path.join(DATA, 'dl', 'TaipeiTree.csv'))
add('taipei.covariates', os.path.join(DATA, 'trees_covariates_acq.csv'))
add('taipei.buildings_merged', os.path.join(DATA, 'buildings_merged.gpkg'))
for f in sorted(glob.glob(os.path.join(DATA, 's2_blocks', '*_scenes.csv'))):
    add('s2.' + os.path.basename(f), f)
add('lidar.la_trees', os.path.join(DATA, 'lidar_la_trees.csv'))
add('beck_kg.zip', '/tmp/kg.zip') if os.path.exists('/tmp/kg.zip') else None
for s in ['city_chm.py', 'city_canyon.py', 'canyon.py', 's2_block_leaf.py', 'lidar_check.py', 'planting_year.py']:
    add('code.' + s, os.path.join(DATA, s))
fact('S0.sources', src, 'full-file SHA-256 and byte size of every input table and producing script', 'filesystem', 'A')
log(f'{len(src)} files hashed')

# Koppen-Geiger class at the city's tree locations (1-km present-day map, majority over trees)
kg = os.path.join(MS, 'data_ext', 'beck_kg', 'Beck_KG_V1_present_0p0083.tif')
LEG = {1:'Af',2:'Am',3:'Aw',4:'BWh',5:'BWk',6:'BSh',7:'BSk',8:'Csa',9:'Csb',10:'Csc',11:'Cwa',12:'Cwb',13:'Cwc',14:'Cfa',15:'Cfb',16:'Cfc',
       17:'Dsa',18:'Dsb',19:'Dsc',20:'Dsd',21:'Dwa',22:'Dwb',23:'Dwc',24:'Dwd',25:'Dfa',26:'Dfb',27:'Dfc',28:'Dfd',29:'ET',30:'EF'}
out = {}
with rasterio.open(kg) as r:
    for c in CITIES:
        T = load(c)
        s = T.sample(min(len(T), 20000), random_state=0)
        v = np.array([x[0] for x in r.sample(list(zip(s.lon, s.lat)))])
        v = v[v > 0]
        vc = pd.Series(v).map(LEG).value_counts(normalize=True)
        out[c] = dict(majority=vc.index[0], share=float(vc.iloc[0]), classes={k: round(float(x), 3) for k, x in vc.items()})
        log(f'{c}: {out[c]["majority"]} ({out[c]["share"]:.2f})')
fact('S0.koppen', out, 'Koppen-Geiger class (Beck et al. 2018, present 1-km map) sampled at up to 20,000 trees per city (random_state 0); majority class and its share',
     'data_ext/beck_kg/Beck_KG_V1_present_0p0083.tif', 'A')
save()
