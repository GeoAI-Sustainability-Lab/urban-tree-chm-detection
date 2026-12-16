# -*- coding: utf-8 -*-
"""Stage 32: Barcelona population sensitivity and the rebuilt per-tree tables.

Every stage of this workspace was re-run twice in sandboxes (run_sandbox.sh) on the per-tree tables rebuilt with Overture Maps
2026-11-18.0 buildings (scripts_v34/enrich_tables.py: building flags, H/W, distances and 250-m cells recomputed for every row):
  A  full analysis population;
  B  Barcelona restricted to the records of the official street register (vlib BCN_REGISTER_KEEP=viari, Open Data BCN 2020_1T),
     i.e. without the 10,128 zone-register records and the one record found in neither register.
Stages that need inputs not archived in this workspace fail in both sandboxes and keep the registered facts (listed in 'stages').
The manuscript text was built from each register with assertions off (PYTHONOPTIMIZE=1) and compared number by number
(code/compare_registers.py): B against A isolates Barcelona; A against the registered manuscript shows the effect of the rebuilt tables.
Inputs: outputs/stage32/{register_A.json, register_B.json, status_A.txt, status_B.txt, text_B_vs_A.json, text_A_vs_main.json}."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *
D32 = os.path.join(MS, 'outputs', 'stage32')
log('stage 32  Barcelona street register only; rebuilt per-tree tables')
M = json.load(open(os.path.join(MS, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts']
A = json.load(open(os.path.join(D32, 'register_A.json'), encoding='utf-8'))['facts']
B = json.load(open(os.path.join(D32, 'register_B.json'), encoding='utf-8'))['facts']
def status(f):
    out = {}
    for l in open(os.path.join(D32, f), encoding='utf-8'):
        if ' rc=' in l: n, rc = l.split()[:2]; out[n] = int(rc.split('=')[1])
    return out
SA, SB = status('status_A.txt'), status('status_B.txt')
rerun = sorted(n for n in SA if SA[n] == 0 and SB.get(n) == 0); notrun = sorted(n for n in SA if n not in rerun)
TBA = json.load(open(os.path.join(D32, 'text_B_vs_A.json'), encoding='utf-8')); TAM = json.load(open(os.path.join(D32, 'text_A_vs_main.json'), encoding='utf-8'))

def key(R):
    s1 = R['S1.city']['value']['barcelona']; su = R['S1.summary']['value']
    return dict(barcelona_n=s1['n'], barcelona_det=1 - s1['om_v2'], barcelona_det_ge12=1 - s1['om_v2_ge12'],
                city_median_det=1 - su['om_v2_all']['median'], pooled_det=R['S30.pooled']['value']['det_pooled'],
                leaf_M0=R['S4.pooled']['value']['OR_interaction'], leaf_M1=R['S30.season']['value']['M1'], leaf_M2=R['S30.season']['value']['M2'],
                loco_mae_ge8=R['S8.loco']['value']['summary']['ge8']['mae'], ht_loco_median=R['S30.count_local']['value']['ht_loco']['median'],
                h3_sun=R['S21.shadow_test']['value']['summary']['n_sun_gt_anti'], h3_anti=R['S21.shadow_test']['value']['summary']['n_anti_gt_sun'],
                h3_cities=R['S21.shadow_test']['value']['summary']['n_cities'], genus_city_size=sum(R['S27.summary']['value']['genus_shares']['share'][k] for k in ('city', 'size')))
KA, KB, KM = key(A), key(B), key(M)
for k in KA: log(f'{k}: main {KM[k]}  A {KA[k]}  B {KB[k]}')
z = {c: dict(main=M['S21.shadow_test']['value']['per_city'][c]['z'], rebuilt=A['S21.shadow_test']['value']['per_city'][c]['z']) for c in M['S21.shadow_test']['value']['per_city']}
flip = sorted(c for c in z if (abs(z[c]['main']) > 1.96) != (abs(z[c]['rebuilt']) > 1.96))
fact('S32.barcelona', dict(n_all=KA['barcelona_n'], n_street=KB['barcelona_n'], n_removed=KA['barcelona_n'] - KB['barcelona_n'], stages_rerun=rerun, stages_not_rerun=notrun,
     n_numbers=TBA['n_number_tokens'], n_numbers_changed=TBA['n_numbers_changed'], n_blocks_changed=TBA['n_blocks_changed'],
     changes=[dict(head=b['head'], changes=b.get('changes')) for b in TBA['blocks']], A=KA, B=KB),
     'B (Barcelona street register only) against A (full population), both on the rebuilt tables; numbers of the manuscript text that differ',
     'outputs/stage32 (sandbox registers, status logs, text comparison)', 'B')
fact('S32.rebuild', dict(n_numbers=TAM['n_number_tokens'], n_numbers_changed=TAM['n_numbers_changed'], n_blocks_changed=TAM['n_blocks_changed'],
     changes=[dict(head=b['head'], changes=b.get('changes')) for b in TAM['blocks']], main=KM, A=KA, shadow_z=z, shadow_z_flip=flip,
     leafoff_E=dict(main=M['S4.pooled']['value']['OR_leafoff_E'], rebuilt=A['S4.pooled']['value']['OR_leafoff_E'])),
     'A (rebuilt per-tree tables, full population) against the registered manuscript; shadow_z: Wald z of sunward minus anti-solar per city',
     'outputs/stage32', 'B')
save()
