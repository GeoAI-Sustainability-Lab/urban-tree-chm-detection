# -*- coding: utf-8 -*-
"""Graphical abstract of v38 (results, three panels) on the figkit canvas; a separate file, not placed in the manuscript.
  (a) share of the registered trees >= 8 m that each CHM version does not detect, per city (S1.city, medians S34.version_gain);
  (b) detection by inventory crown-diameter class, CHM v2 per city and the medians of the cities for both versions (S20.crown);
  (c) relative error of the number of trees >= 8 m estimated from the detected trees, with the model fitted on the other cities
      and with the detection rate of 200 local trees (S8.ht, S30.count_local).
The framework chart that was the graphical abstract of v37 stays in figures_v37/GraphicalAbstract.*.
usage: python3 code/figs6_ga.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f6base import *          # noqa


def pct(ax, axis='y', ticks=(0, 0.25, 0.5, 0.75, 1.0)):
    (ax.set_yticks if axis == 'y' else ax.set_xticks)(list(ticks))
    (ax.set_yticklabels if axis == 'y' else ax.set_xticklabels)([f'{t * 100:.0f}' for t in ticks])


def figGA():
    VG = F['S34.version_gain']['ge8']; S1 = F['S1.summary']
    CR = F['S20.crown']; PC = CR['per_city']; SM = CR['summary']
    HT = F['S8.ht']['per_city']; CL = F['S30.count_local']
    NT, NC = S1['n_trees'], S1['n_cities']
    cv = Canvas(77.0)
    cv.text(0, 4.4, f"Global 1 m canopy height maps tested tree by tree: {NT:,} inventoried trees in {NC} cities",
            fontsize=FS_LETTER, fontweight='bold', ha='left', va='baseline')
    y0, hp = 15.5, 36.0; yl = y0 + hp + 11.5
    # (a) undetected share of the trees >= 8 m, CHM v1 and CHM v2, one row per city
    order = sorted(CITY, key=lambda c: CITY[c]['om_v2_ge8']); nR = len(order)
    o1 = np.array([CITY[c]['om_v1_ge8'] for c in order]); o2 = np.array([CITY[c]['om_v2_ge8'] for c in order])
    assert abs(np.median(o1) - VG['om_v1']['median']) < 1e-9 and abs(np.median(o2) - VG['om_v2']['median']) < 1e-9 and (o2 < o1).all()
    ax = cv.ax(6.0, y0, 34.0, hp, 'a'); cv.label(0, y0 - 3.8, 'a', 'Two model generations')
    for v, col in ((VG['om_v1']['median'], C['v1']), (VG['om_v2']['median'], C['v2'])):
        ax.axvline(v, color=col, lw=0.8, zorder=1)
    for i in range(nR): ax.plot([o2[i], o1[i]], [i, i], color='0.8', lw=0.7, zorder=2)
    ax.plot(o1, range(nR), ls='none', marker=MK['v1'], mfc='white', mec=C['v1'], mew=0.9, ms=3.0, zorder=3)
    ax.plot(o2, range(nR), ls='none', marker=MK['v2'], mfc='white', mec=C['v2'], mew=0.9, ms=3.2, zorder=4)
    ax.set_ylim(nR - 0.4, -0.6); ax.set_yticks([]); ax.set_ylabel(f'{nR} cities'); ax.set_xlim(0, 0.9); pct(ax, 'x', (0, 0.2, 0.4, 0.6, 0.8))
    ax.set_xlabel('Undetected trees ≥8 m (%)')
    cv.legend([handle(C['v1'], MK['v1'], '-', ms=3.0, mfc='white', mec=C['v1'], mew=0.9, lw=0.8), handle(C['v2'], MK['v2'], '-', ms=3.2, mfc='white', mec=C['v2'], mew=0.9, lw=0.8)],
              [f"CHM v1, median {VG['om_v1']['median'] * 100:.0f}%", f"CHM v2 (DINOv3), median {VG['om_v2']['median'] * 100:.0f}%"], 0, yl, ncol=1, handlelength=1.8)
    # (b) detection by crown-diameter class
    x = np.arange(len(BINS))
    ax = cv.ax(59.5, y0, 34.0, hp, 'b'); cv.label(48.0, y0 - 3.8, 'b', 'Crown diameter sets detection')
    for c in PC:
        ax.plot(x, [PC[c]['by_bin'][b]['det_v2'] if b in PC[c]['by_bin'] else np.nan for b in BINS], color=C['v2_pale'], lw=0.6, zorder=1)
    ax.axhline(0.5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    m1 = [SM['by_bin_v1'][b]['median'] for b in BINS]; m2 = [SM['by_bin'][b]['median'] for b in BINS]
    ax.plot(x, m1, ls='-', marker=MK['v1'], color=C['v1'], ms=3.4, zorder=3)
    ax.plot(x, m2, ls='-', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=4)
    ax.set_xlim(-0.5, len(BINS) - 0.5); ax.set_xticks(np.arange(len(BINS) + 1) - 0.5); ax.set_xticklabels(['0', '2', '4', '6', '8', '10', '14', '40'])
    ax.set_ylim(0, 1.0); pct(ax); ax.set_xlabel('Inventory crown diameter (m)'); ax.set_ylabel('Detected trees (%)')
    cv.legend([handle(C['v2'], MK['v2'], '-', ms=3.8), handle(C['v1'], MK['v1'], '-', ms=3.4), handle(C['v2_pale'], ls='-', lw=0.6)],
              [f"CHM v2, median of {len(PC)} cities: {m2[0] * 100:.0f}% to {m2[-1] * 100:.0f}%", f"CHM v1, median: {m1[0] * 100:.0f}% to {m1[-1] * 100:.0f}%", 'CHM v2, each city'],
              48.0, yl, ncol=1, handlelength=1.8)
    # (c) relative error of the number of trees >= 8 m
    cs = sorted(HT)
    un = np.array([1 - HT[c]['detected'] / HT[c]['true'] for c in cs]); mo = np.array([abs(HT[c]['corrected'] / HT[c]['true'] - 1) for c in cs])
    lo = np.array([CL['per_city_200'][c]['rel_err'] for c in cs])
    med = (CL['uncorrected']['median'], CL['ht_loco']['median'], CL['table']['200']['rel_err_median'])
    assert all(abs(np.median(v) - m) < 1e-9 for v, m in zip((un, mo, lo), med))
    ax = cv.ax(113.0, y0, 46.5, hp, 'c'); cv.label(101.5, y0 - 3.8, 'c', 'Counting trees ≥8 m')
    jit = np.linspace(-0.2, 0.2, len(cs))[np.random.default_rng(20261209).permutation(len(cs))]
    spec = ((un, C['v2'], MK['v2'], 3.0), (mo, C['ref'], MK['model'], 3.4), (lo, C['ref'], MK['local'], 3.6))
    for k, (v, col, mk, ms) in enumerate(spec):
        ax.plot(k + jit, v, ls='none', marker=mk, color=col, ms=ms, mew=0.8, alpha=0.55, zorder=2)
        ax.plot([k - 0.34, k + 0.34], [med[k]] * 2, color='k', lw=1.5, solid_capstyle='butt', zorder=4)
        ax.text(k + 0.4, med[k], f'{med[k] * 100:.1f}', ha='left', va='center', fontsize=FS_ANN, zorder=5)
    ax.set_xlim(-0.5, 2.85); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['detected\ntrees', 'model of\nother cities', '200 local\ntrees'])
    ax.set_ylim(0, 0.7); pct(ax, 'y', (0, 0.2, 0.4, 0.6)); ax.set_ylabel('Error of the count (%)'); ax.tick_params(axis='x', length=0)
    cv.legend([handle('k', ls='-', lw=1.5)], [f'median of {len(cs)} cities (%)'], 116.0, yl, ncol=1, handlelength=1.8)
    save(cv, os.path.join(OUTF, 'GraphicalAbstract'))
    dump('GraphicalAbstract', dict(n_trees=NT, n_cities=NC,
                                   a={c: dict(om_v1_ge8=CITY[c]['om_v1_ge8'], om_v2_ge8=CITY[c]['om_v2_ge8']) for c in order},
                                   a_median=dict(v1=VG['om_v1']['median'], v2=VG['om_v2']['median']),
                                   b=dict(bins=BINS, median_v1=m1, median_v2=m2, cities=sorted(PC)),
                                   c={c: dict(detected=float(a), model=float(b), local200=float(d)) for c, a, b, d in zip(cs, un, mo, lo)},
                                   c_median=dict(detected=med[0], model=med[1], local200=med[2])))


if __name__ == '__main__':
    figGA()
