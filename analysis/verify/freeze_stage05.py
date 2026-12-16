# -*- coding: utf-8 -*-
"""Freeze the Sentinel-2 quantities of every acquisition-month group from the v36 register (fact S5.blocks) so that stage 5 can
recompute its block covariates (sunward-flag share, mean H/W, solar elevation) from the rebuilt per-tree tables without the scene
files of s2_block_leaf.py. Only r, A, the source of r (observed acquisition month or climatology) and the scene count are kept;
they come from Sentinel-2 alone and do not depend on the per-tree tables.
usage: python3 verify/freeze_stage05.py outputs_backup_v36/verified_facts.json outputs/stage05_phenology_v36.json"""
import json, sys, hashlib
src, dst = sys.argv[1], sys.argv[2]
F = json.load(open(src, encoding='utf-8'))['facts']['S5.blocks']['value']
out = dict(source=f'S5.blocks of {src} (sha256 {hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]})',
           blocks={k: dict(r=v['r'], A=v['A'], r_source=v['r_source'], n_scenes=v['n_scenes']) for k, v in F.items()})
json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(out['blocks']), 'blocks frozen;', sum(v['r'] is not None for v in out['blocks'].values()), 'with Sentinel-2 values')
