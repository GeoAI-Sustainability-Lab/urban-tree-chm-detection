# -*- coding: utf-8 -*-
"""Runs the workflow in its order from the folder that holds data/, data_root/, work/ and workflow/. A step that works city by city is started for several cities at a time.
Every step writes a log to work/logs. usage: run_all.py [first step] [last step] [cities at a time]; run_all.py list shows the steps."""
import os, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from inventory import BENCHMARK, FURTHER, CITIES
CHECKED = ['alcobendas', 'amsterdam', 'barcelona', 'bordeaux', 'breda', 'christchurch', 'edinburgh', 'lyon', 'paris', 'rennes', 'rotterdam', 'strasbourg', 'toulouse', 'tours', 'wellington', 'zwolle']      # labels and heights checked by laser scanning
SCANNED = CHECKED + ['batonrouge', 'lacounty', 'lasvegas', 'pittsburgh', 'plano', 'riverside', 'tallahassee', 'wuerzburg']
STEPS = [('new_inventories.py', None, []), ('newcity.py', CITIES, []), ('als_windows.py', SCANNED, []), ('newcity2.py', CITIES, []), ('design56.py', None, []),                                                    # sampled positions
         ('coreg56.py', CITIES, []), ('coreg_more.py', CITIES, []), ('coreg_fit.py', None, []), ('coreg_apply.py', None, []), ('feats56.py', CITIES, []),                                                              # co-registration
         ('design56c.py', None, []), ('stage3.py', None, []), ('alltrees.py', BENCHMARK, []), ('summary56c.py', None, []), ('height56c.py', None, []), ('export_model.py', None, []),                                  # models and results
         ('alts56c.py', None, []), ('design56d.py', None, []), ('learning56c.py', None, []), ('nested.py', None, []),                                                                                                 # variants
         ('coreg_free.py', CITIES, ['51']), ('coreg_free.py', CITIES, ['52']), ('free_disp.py', None, ['51']), ('free_disp.py', None, ['52']), ('free_feats.py', CITIES, ['51']), ('free_feats.py', CITIES, ['52']),   # windows of the regular grid
         ('free_eval.py', None, ['51']), ('free_eval.py', None, ['52']), ('variants.py', None, []),
         ('canopy_windows.py', CHECKED, []), ('t2_feats.py', CHECKED, []), ('t2_eval.py', None, []), ('canopy_distance.py', CHECKED, [])]                                                                                                                   # canopy extent
def call(script, args): return subprocess.run([sys.executable, os.path.join('workflow', script), *args], capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': 'workflow', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
def step(i, n=3):
    """runs one step; returns the cities that failed"""
    script, cities, args = STEPS[i]; t = time.time(); os.makedirs('work/logs', exist_ok=True); log = f"work/logs/{i:02d}_{script[:-3]}{'_' + args[0] if args else ''}.log"; bad = []
    with open(log, 'w') as f, ThreadPoolExecutor(n) as ex:
        for c, r in zip(cities or [''], ex.map(lambda c: call(script, ([c] if c else []) + args), cities or [''])):
            f.write((r.stdout.strip()[-6000:] or 'no output') + '\n'); f.write('' if r.returncode == 0 else f'ERROR {c} ' + r.stderr[-1500:] + '\n'); f.flush(); bad += [c or script] if r.returncode else []
        f.write(f'finished in {time.time() - t:.0f} s, failures {len(bad)}\n')
    print(f"{i:2d} {script} {' '.join(args)}: {time.time() - t:.0f} s, failures {bad}", flush=True); return bad
if __name__ == '__main__':
    if sys.argv[1:] == ['list']: [print(i, s, ' '.join(a), f'({len(c)} cities)' if c else '') for i, (s, c, a) in enumerate(STEPS)]; sys.exit()
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 0; b = int(sys.argv[2]) if len(sys.argv) > 2 else len(STEPS) - 1; n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for i in range(a, b + 1):
        if step(i, n): sys.exit(f'step {i} failed')
