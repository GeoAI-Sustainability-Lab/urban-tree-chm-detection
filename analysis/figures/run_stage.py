"""Run one verify/ stage with the tables of this workspace: python3 code/run_stage.py verify/verify_26_species.py"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
stage = os.path.abspath(sys.argv[1])
os.environ.setdefault('MS_ROOT', ROOT)
os.environ.setdefault('DATA_ROOT', os.environ.get('MS6_DATA_ROOT', 'data_root'))
sys.argv = [stage] + sys.argv[2:]                      # vlib names the fact file after argv[0]
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'verify'))
import f6base
f6base.vlib()
runpy.run_path(stage, run_name='__main__')
