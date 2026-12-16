# -*- coding: utf-8 -*-
"""Shared data and helpers of the v26 figures (figs6_main.py, figs6_supp.py, figs6_taxa.py)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from figkit import (Canvas, save, style, handle, patch_handle, half, place_labels, end_labels, corner_text, C, MK, W, MM, PT_PER_MM,
                    FS_LETTER, FS_PTITLE, FS_LABEL, FS_TICK, FS_LEG, FS_ANN)
from fig_style import SEM

ROOT = os.path.dirname(HERE)
OUTF = os.path.join(ROOT, os.environ.get('MS6_FIGDIR', 'figures_v39'))      # v36: figures of this version (earlier folders kept unchanged)
# input folders (see README_figs6.md); override with the environment variables MS6_DATA_ROOT and MS6_NATURAL_EARTH
DATA_ROOT = os.environ.get('MS6_DATA_ROOT', 'data_root')
NE_COUNTRIES = os.environ.get('MS6_NATURAL_EARTH', 'data_root/ne/ne_110m_admin_0_countries.geojson')
F = {k: v['value'] for k, v in json.load(open(os.path.join(ROOT, 'outputs', 'verified_facts.json'), encoding='utf-8'))['facts'].items()}
CITY = F['S1.city']
NAME = {c: r['name'] for c, r in CITY.items()}
NAME.update(saopaulo='São Paulo', bogota='Bogotá', lacounty='Los Angeles Co.')
CMAP_DET = plt.get_cmap(SEM['cmap_detection'])
BINS = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-14', '14-40']
XL = ['0–2', '2–4', '4–6', '6–8', '8–10', '10–14', '>14']      # v33: every crown class includes its upper bound, the last one is (14, 40]
HCS = ['1-4', '4-8', '8-12', '12-16', '16-20', '20-40']
HCL = ['1–4', '4–8', '8–12', '12–16', '16–20', '>20']      # v33: every inventory height class includes its upper bound


def vlib():
    """verify/vlib.py with the per-city tables of this workspace (gzip files) and the re-sampled Taipei CHM values."""
    os.environ['DATA_ROOT'] = DATA_ROOT
    sys.path.insert(0, os.path.join(ROOT, 'verify'))
    import vlib as V
    V.TAIPEI_CHM = os.path.join(DATA_ROOT, 'cities', 'taipei_trees_chm_v25.csv.gz')
    V.table_path = lambda c: os.path.join(DATA_ROOT, 'trees_canyon.csv.gz') if c == 'taipei' else os.path.join(DATA_ROOT, 'cities', f'{c}_canyon.csv.gz')
    return V


def dump(name, d):
    json.dump(d, open(os.path.join(OUTF, f'{name}_values.json'), 'w'), indent=1, default=float)


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def leafoff_month(ym, lat):
    m = int(ym[5:7])
    return (m in (11, 12, 1, 2, 3)) if lat > 28 else ((m in (5, 6, 7, 8, 9)) if lat < -28 else False)


def logx(ax, ticks, lim, axis='x'):
    a = ax.xaxis if axis == 'x' else ax.yaxis
    (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(ticks)
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([('%g' % t) for t in ticks])
    a.set_minor_formatter(mpl.ticker.NullFormatter()); a.set_minor_locator(mpl.ticker.NullLocator())
    (ax.set_xlim if axis == 'x' else ax.set_ylim)(*lim)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='0.9', lw=0.4)
    ax.set_axisbelow(True)


def pct_axis(ax, axis='y', ticks=(0, 0.25, 0.5, 0.75, 1.0)):
    (ax.set_yticks if axis == 'y' else ax.set_xticks)(ticks)
    (ax.set_yticklabels if axis == 'y' else ax.set_xticklabels)([f'{t * 100:.0f}' for t in ticks])


def boxed(ax, on=True):
    for s in ax.spines.values():
        s.set_visible(on)


def colorbar(cv, mappable, x, y, w, h, label, ticks=None, ticklabels=None, orientation='horizontal', parent=None, labelpad=2.0):
    cax = cv.cax(x, y, w, h, parent=parent)
    cb = cv.fig.colorbar(mappable, cax=cax, orientation=orientation)
    if ticks is not None: cb.set_ticks(ticks)
    if ticklabels is not None: cb.set_ticklabels(ticklabels)
    cb.ax.tick_params(labelsize=FS_TICK, length=2, pad=1.5, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(label, fontsize=FS_ANN, labelpad=labelpad)
    return cb
