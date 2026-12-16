# -*- coding: utf-8 -*-
"""v25 supplementary figures (Fig S1-S12) on the figkit canvas (161.7 mm wide, panel letter and title above each panel,
>= 7.5 pt, layout audit before saving). Values from outputs/verified_facts.json and the per-tree tables; each figure writes
figures_v25/<name>_values.json.
usage: python3 code/figs6_supp.py [figW figS1 figTM fig2 figPR figTK fig3 figSC fig5 figAT figSV fig7 figP]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f6base import *          # noqa
from matplotlib.patches import FancyBboxPatch


# ================================================================================================ Fig S2: detection by height class, each city
def figS1():
    HCV = F['S1.height_curves']; order = sorted(HCV, key=lambda c: -(CITY[c]['om_v2_ge12'] or 0))
    mids = {'1-4': 2.5, '4-8': 6, '8-12': 10, '12-16': 14, '16-20': 18, '20-40': 26}
    nc, gx, gy = 5, 5.2, 12.0
    x0, pw = 12.0, (161.7 - 12.0 - 4 * 5.2 - 1.5) / 5; ph = 22.0; y0 = 7.5
    cv = Canvas(y0 + 5 * (ph + gy) - gy + 16.0)
    for k, c in enumerate(order):
        r, q = divmod(k, nc); x = x0 + q * (pw + gx); y = y0 + r * (ph + gy)
        ax = cv.ax(x, y, pw, ph, c)
        cu = {kk: v for kk, v in HCV[c].items() if v['n'] >= 100}; xs = [mids[kk] for kk in cu]
        ax.plot(xs, [1 - v['om_v2'] for v in cu.values()], ls='-', marker=MK['v2'], color=C['v2'], ms=3.0, lw=0.9)
        ax.set_ylim(0, 1); ax.set_xlim(0, 30); ax.set_xticks([0, 10, 20, 30]); pct_axis(ax, 'y', (0, 0.5, 1.0))
        if q: ax.set_yticklabels([])
        if r < 4 and k + nc < len(order): ax.set_xticklabels([])
        cv.text(x, y - 4.6, NAME[c], ha='left', va='baseline', fontweight='bold')
        cv.text(x, y - 1.3, f"{CITY[c]['n']:,}; {CITY[c]['acq_main']}", ha='left', va='baseline')
    cv.text(0.5, y0 + 2.5 * (ph + gy) - gy / 2, 'Detection rate (%)', rotation=90, ha='left', va='center', fontsize=FS_LABEL)
    yb = y0 + 5 * (ph + gy) - gy + 8.5
    cv.text(x0, yb, 'Inventory height class midpoint (m)', ha='left', va='baseline', fontsize=FS_LABEL)
    save(cv, os.path.join(OUTF, 'FigS1'))
    dump('FigS1', HCV)


# ================================================================================================ Fig S3: 10 m product against CHM v2
def figTM():
    E = F['S22.eth10']['per_city']; order = sorted(E, key=lambda c: E[c]['chm2_ge3'])
    cv = Canvas(78.0)
    ax = cv.ax(12.5, 14.0, 96.0, 40.0, 'a'); cv.label(0, 4.6, 'a', 'Inventoried trees')
    x = np.arange(len(order))
    ax.plot(x, [E[c]['chm2_ge3'] for c in order], ls='none', marker=MK['v2'], color=C['v2'], ms=4.0)
    ax.plot(x, [E[c]['mapped_pt'] for c in order], ls='none', marker=MK['eth10'], color=C['eth10'], ms=4.2)
    ax.plot(x, [E[c]['share_nodata'] for c in order], ls='none', marker=MK['eth10'], color=C['eth10'], mfc='white', ms=4.2)
    ax.set_xticks(x); ax.set_xticklabels([NAME[c] for c in order], rotation=50, ha='right', rotation_mode='anchor'); ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0, 1); pct_axis(ax); ax.set_ylabel('Share of inventoried trees (%)'); grid(ax)
    cv.legend([handle(C['v2'], MK['v2']), handle(C['eth10'], MK['eth10'], ms=4.2), handle(C['eth10'], MK['eth10'], ms=4.2, mfc='white')],
              ['CHM v2, 5-pixel window ≥3 m', '10 m product, pixel ≥3 m', '10 m product, no height value'], 12.5, 7.0, ncol=3)
    E2 = [c for c in E if 'ctrl' in E[c]]
    dx = np.array([(E[c]['ctrl']['eth_tree'] - E[c]['ctrl']['eth_gap']) * 100 for c in E2]); dy = np.array([(E[c]['ctrl']['chm2_tree'] - E[c]['ctrl']['chm2_gap']) * 100 for c in E2])
    ax = cv.ax(124.0, 14.0, 36.0, 40.0, 'b'); cv.label(113.5, 4.6, 'b', 'Trees minus gap midpoints')
    ax.plot([-10, 80], [-10, 80], color=C['ref'], lw=0.8, ls=':'); ax.plot(dx, dy, ls='none', marker=MK['v2'], color=C['v2'], ms=4.0)
    ax.set_xlim(-10, 80); ax.set_ylim(-10, 80); ax.set_xticks([0, 40, 80]); ax.set_yticks([0, 40, 80])
    ax.set_xlabel('10 m product\n(percentage points)'); ax.set_ylabel('CHM v2 (percentage points)')
    save(cv, os.path.join(OUTF, 'FigTM'))
    dump('FigTM', dict(cities={c: dict(chm2=E[c]['chm2_ge3'], eth=E[c]['mapped_pt'], nodata=E[c]['share_nodata']) for c in order},
                       tree_minus_gap_pp={c: dict(eth10=float(a), chm_v2=float(b)) for c, a, b in zip(E2, dx, dy)}))


# ================================================================================================ Fig S4: planting year and the Los Angeles County LiDAR subset
def fig2():
    PC = F['S6.planting_curve']; lab = ['>30', '15-30', '8-15', '3-8', '0-3', 'acq', '1-3 after', '>3 after']
    show = ['< −30', '−30 to −16', '−15 to −9', '−8 to −4', '−3 to −1', '0', '1 to 2', '3 to 9']
    shade = {'berlin': '#4A1E00', 'wien': '#8A3C00', 'amsterdam': C['v2'], 'lyon': '#EFA06A'}
    cv = Canvas(128.0)
    ax = cv.ax(12.5, 8.0, 124.5, 40.0, 'a'); cv.label(0, 4.6, 'a', 'Planting year')
    ax.axvline(5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    last = []
    for c, cu in PC.items():
        y = [1 - cu[k]['om_v2'] if k in cu else np.nan for k in lab]
        ax.plot(range(len(lab)), y, ls='-', marker=MK['v2'], color=shade[c], ms=3.6, lw=1.0)
        j = max(i for i, v in enumerate(y) if np.isfinite(v)); last.append((j, y[j], NAME[c]))
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(show); ax.set_xlim(-0.3, len(lab) - 0.7)
    ax.set_ylim(0, 1); pct_axis(ax); ax.set_ylabel('CHM v2 detection rate (%)'); ax.set_xlabel('Planting year minus acquisition year')
    end_labels(ax, [t[0] for t in last], [t[1] for t in last], [t[2] for t in last])
    # (b) Los Angeles County LiDAR subset
    LI = F['S6.lidar']; lb = LI['bias_by_lidar_class']; mids = {'2-4': 3, '4-8': 6, '8-12': 10, '12-16': 14, '16-20': 18, '20-40': 26}
    V = vlib()
    L = pd.read_csv(os.path.join(DATA_ROOT, 'lidar_la_trees.csv.gz'), usecols=['height_m', 'v2_max5', 'lid_max1', 'species'])
    L = L[~V.nontree_mask(L.species)]; L = L[L.lid_max1.notna()]
    g = L.groupby(pd.cut(L.height_m, [0, 4, 8, 12, 16, 20, 40]), observed=True).apply(lambda d: (d.v2_max5 < 2).mean())
    y2 = 68.0
    ax = cv.ax(12.5, y2, 64.0, 40.0, 'b'); cv.label(0, y2 - 3.4, 'b', 'ALS subset, Los Angeles County')
    ax.plot([mids[k] for k in lb], [1 - lb[k]['om_v2_confirmed'] for k in lb], ls='-', marker=MK['v2'], color=C['v2'], ms=3.8)
    ax.plot([2, 6, 10, 14, 18, 26], 1 - g.values, ls='--', marker=MK['alltrees'], color=C['v2'], ms=6.0, mew=1.3)
    ax.set_xlim(0, 28); ax.set_ylim(0, 1); pct_axis(ax); ax.set_xlabel('Height class midpoint (m)'); ax.set_ylabel('CHM v2 detection rate (%)')
    cv.legend([handle(C['v2'], MK['v2'], '-', ms=3.8), handle(C['v2'], MK['alltrees'], '--', ms=6.0, mew=1.3)],
              ['trees with ALS height ≥2 m, by ALS height', 'all inventoried trees, by inventory height'], 0, y2 + 50.0, ncol=1)
    # (c) LiDAR height against inventory height
    d = L[L.lid_max1 >= 2]
    ax = cv.ax(97.0, y2, 40.0, 40.0, 'c'); cv.label(84.5, y2 - 3.4, 'c', 'ALS and inventory height')
    hb = ax.hexbin(d.lid_max1, d.height_m, gridsize=30, extent=(0, 60, 0, 40), cmap='Greys', mincnt=1, bins='log', lw=0)
    ax.plot([0, 40], [0, 40], color=C['ref'], lw=0.8, ls=':'); ax.set_xlim(0, 60); ax.set_ylim(0, 40); boxed(ax)
    ax.set_xlabel('ALS height (m)'); ax.set_ylabel('Inventory height (m)')
    colorbar(cv, hb, 140.0, y2, 2.2, 40.0, 'Trees per hexagon', orientation='vertical')
    assert d.lid_max1.max() <= 60 and d.height_m.max() <= 40
    save(cv, os.path.join(OUTF, 'Fig2'))
    dump('Fig2', dict(planting=PC, als_height_ge2={k: lb[k]['om_v2_confirmed'] for k in lb}, all_by_inventory=list(map(float, g.values))))


# ================================================================================================ Fig S5: street-level check of the inventory positions
def figPR():
    from PIL import Image as PImage
    ST = F['S16a.author']['summary']['strata']
    PD = os.path.join(ROOT, 'figures', 'presence_examples_v23')
    EX = json.load(open(os.path.join(PD, 'examples.json'), encoding='utf-8'))
    SHOW = [('a', 'a'), ('b', 'b'), ('c', 'd')]
    CROP = {'a': (225, 0, 900, 506), 'd': (0, 60, 900, 735)}
    TIT = {'a': 'Taipei, undetected', 'b': 'Tokyo, undetected', 'd': 'Taipei, undetected'}
    NOTE = {'a': 'sun-side building flag', 'b': '', 'd': ''}
    LAB = {'P': 'tree in the window', 'N': 'no tree in the window'}
    gap = 4.0; PW = (161.7 - 2 * gap) / 3; PH = PW * 0.75; y0 = 11.0
    cv = Canvas(160.0)      # v31: panel (e), the trunk intersections, is its own figure (figTK)
    for k, (pl, pid) in enumerate(SHOW):
        e = EX[pid]; im = PImage.open(os.path.join(PD, f'{pid}.png')); pos = e['positions']; ox, oy = 0, 0
        if pid in CROP: im = im.crop(CROP[pid]); ox, oy = CROP[pid][0], CROP[pid][1]
        assert abs(im.size[0] / im.size[1] - 4 / 3) < 0.01, (pid, im.size)
        x0 = k * (PW + gap)
        ax = cv.ax(x0, y0, PW, PH, pl); cv.label(x0, 4.6, pl, TIT[pid])
        ax.imshow(im, aspect='auto'); ax.set_xticks([]); ax.set_yticks([])
        w_, h_ = im.size; ax.set_xlim(0, w_); ax.set_ylim(h_, 0)
        for sp in ax.spines.values(): sp.set_linewidth(0.4); sp.set_color('0.5'); sp.set_visible(True)
        pd_ = h_ * 0.045
        ax.plot([pos['top'][0] - ox], [-pd_], 'v', color='k', ms=4.2, clip_on=False)
        ax.plot([pos['base'][0] - ox], [h_ + pd_], '^', color='k', ms=4.2, clip_on=False)
        wb = [w[0] - ox for w in pos['window_base'] if w is not None]
        if len(wb) == 2:
            yb = h_ + 2.6 * pd_; ax.plot([min(wb), max(wb)], [yb, yb], color='0.35', lw=0.8, clip_on=False, solid_capstyle='butt')
            for u in wb: ax.plot([u, u], [yb, yb - 0.9 * pd_], color='0.35', lw=0.8, clip_on=False)
        lines = [f"image {e['captured'][:7]}, CHM {e['anchor'][:7]}, {e['dist']:.0f} m", f"labelled: {LAB[e['label']]}"] + ([NOTE[pid]] if NOTE[pid] else []) + \
                [f"photo: {e['creator']} (Mapillary)", 'licence: CC BY-SA 4.0']
        cv.text(x0, y0 + PH + 6.4, '\n'.join(lines), ha='left', va='top', linespacing=1.12)
    # (d) share of judged images with a tree in the window
    ROWS = [('h', 'Los Angeles County'), ('lacounty|lidar_present', 'ALS height ≥2 m', MK['als'], 'k', 'k'), ('lacounty|lidar_unconfirmed', 'ALS height <2 m', MK['als'], 'w', 'k'),
            ('h', 'Taipei'), ('taipei|detected', 'detected', MK['v2'], C['v2'], C['v2']), ('taipei|omitted', 'undetected, no flag', MK['v2'], 'w', C['v2']),
            ('taipei|omitted_sunward', 'undetected, sun-side flag', MK['v2'], 'w', C['sun']),
            ('h', 'Dublin'), ('dublin|detected', 'detected', MK['v2'], C['v2'], C['v2']), ('dublin|omitted', 'undetected', MK['v2'], 'w', C['v2']),
            ('h', 'Tokyo'), ('tokyo|detected', 'detected', MK['v2'], C['v2'], C['v2']), ('tokyo|omitted', 'undetected', MK['v2'], 'w', C['v2'])]
    yd = y0 + PH + 30.0; RH = 4.2; hh = RH * len(ROWS)
    ax = cv.ax(40.0, yd, 104.0, hh, 'd'); cv.label(0, yd - 4.0, 'd', 'Images with a tree in the window (author)')
    yt, yl = [], []
    for i, row in enumerate(ROWS):
        if row[0] == 'h':
            cv.text(38.5, yd + RH * (i + 0.5), row[1], ha='right', va='center', fontweight='bold')
            if i: ax.axhline(i - 0.5, color='0.85', lw=0.5, gid='decor')
            continue
        key, lab, mk, fc, ec = row; r = ST[key]
        ax.plot([r['lo'], r['hi']], [i, i], color=ec, lw=1.0, zorder=2, solid_capstyle='butt'); ax.plot(r['p'], i, ls='none', marker=mk, mfc=fc, mec=ec, mew=1.1, ms=4.6, zorder=3)
        cv.text(161.0, yd + RH * (i + 0.5), f"{r['P']} / {r['judged']}", ha='right', va='center')
        yt.append(i); yl.append(lab)
    cv.text(161.0, yd - 1.0, 'present / judged', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(len(ROWS) - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.4, 1.0); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xticklabels(['40', '50', '60', '70', '80', '90', '100']); grid(ax, 'x')
    ax.set_xlabel('Share of judged images (%), 95% CI')
    hd = [handle('k', MK['als'], mfc='k', ms=4.6), handle('k', MK['als'], mfc='w', ms=4.6), handle(C['v2'], MK['v2'], ms=4.6), handle(C['v2'], MK['v2'], mfc='w', ms=4.6, mew=1.1),
          handle(C['sun'], MK['v2'], mfc='w', mec=C['sun'], ms=4.6, mew=1.1)]
    # one legend column under each photo column
    LB = ['ALS height ≥2 m (2016)', 'ALS height <2 m', 'detected by CHM v2', 'undetected by CHM v2', 'undetected, sun-side flag']
    for k, (i0, i1) in enumerate(((0, 2), (2, 4), (4, 5))):
        cv.legend(hd[i0:i1], LB[i0:i1], k * (PW + gap), yd + hh + 13.0, ncol=1)
    save(cv, os.path.join(OUTF, 'FigPR'))
    dump('FigPR', dict(examples={pl: EX[pid] for pl, pid in SHOW}, strata={k.replace('lidar_unconfirmed', 'als_height_lt2').replace('lidar_present', 'als_height_ge2'): v for k, v in ST.items()}))


# ================================================================================================ Fig S6 (v31): trunk intersections in 360-degree panoramas, Taipei
def figTK():
    """Trunk intersections in 360-degree panoramas of Taipei (panel e of the street-level figure until v30), with the CHM v2 detection
    rate of the three trunk classes."""
    T17 = F['S17.trunks']['summary']
    hc = T17['by_height']; rows = [(lab, hc[k]['k_int_detected'], hc[k]['n_detected'], hc[k]['k_int_omitted'], hc[k]['n_omitted'])
                                   for lab, k in (('8–12 m', '8-12'), ('12–16 m', '12-16'), ('16–40 m', '16-40'))]
    rows.append(('all ≥8 m', sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows), sum(r[4] for r in rows)))
    assert rows[-1][2] + rows[-1][4] == T17['audit_ge8_covered']
    ya = 10.0; ha = 22.0; yb = ya + ha + 19.0; hb = 16.5
    cv = Canvas(yb + hb + 21.0)
    ax = cv.ax(40.0, ya, 104.0, ha, 'a'); cv.label(0, ya - 4.0, 'a', 'Trees with a multi-view trunk intersection, by height class')
    vals = []
    for i, (lab, kd_, nd_, ko_, no_) in enumerate(rows):
        yy = i + (0.4 if i == 3 else 0)
        for dy, k_, n_, fc in ((-0.15, kd_, nd_, C['v2']), (0.15, ko_, no_, 'w')):
            lo, hi = wilson(k_ / n_, n_); p_ = k_ / n_
            ax.plot([lo, hi], [yy + dy, yy + dy], color=C['v2'], lw=1.0, solid_capstyle='butt'); ax.plot(p_, yy + dy, ls='none', marker=MK['v2'], mfc=fc, mec=C['v2'], mew=1.1, ms=4.4)
            vals.append(dict(row=lab, k=k_, n=n_, p=p_, lo=lo, hi=hi))
        cv.text(161.0, ya + ha * (yy + 0.5) / 4.4, f"{nd_:,} / {no_:,}", ha='right', va='center')
    cv.text(161.0, ya - 1.0, 'detected / undetected', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks([0, 1, 2, 3.4]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(3.9, -0.5); ax.tick_params(axis='y', length=0)
    ax.axhline(2.7, color='0.85', lw=0.5, gid='decor')
    ax.set_xlim(0.2, 0.55); ax.set_xticks([0.2, 0.3, 0.4, 0.5]); ax.set_xticklabels(['20', '30', '40', '50']); grid(ax, 'x')
    ax.set_xlabel('Share of trees (%), 95% CI')
    DC = T17['detection_by_class']; CLS = (('intersection', 'intersection'), ('ray_only', 'rays only'), ('no_ray', 'no ray'))
    ax = cv.ax(40.0, yb, 104.0, hb, 'b'); cv.label(0, yb - 4.0, 'b', 'CHM v2 detection by trunk class, trees ≥8 m')
    dc = {}
    for i, (k, lab) in enumerate(CLS):
        n_ = DC[k]['n']; p_ = DC[k]['detection']; lo, hi = wilson(p_, n_)
        ax.plot([lo, hi], [i, i], color=C['v2'], lw=1.0, solid_capstyle='butt'); ax.plot(p_, i, ls='none', marker=MK['v2'], color=C['v2'], ms=4.4)
        cv.text(161.0, yb + hb * (i + 0.5) / 3.0, f"{n_:,}", ha='right', va='center'); dc[k] = dict(n=n_, p=p_, lo=lo, hi=hi)
    cv.text(161.0, yb - 1.0, 'trees', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks(range(3)); ax.set_yticklabels([c[1] for c in CLS]); ax.set_ylim(2.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.70, 0.90); ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90]); ax.set_xticklabels(['70', '75', '80', '85', '90']); grid(ax, 'x')
    ax.set_xlabel('CHM v2 detection rate (%), 95% CI')
    cv.legend([handle(C['v2'], MK['v2'], ms=4.4), handle(C['v2'], MK['v2'], mfc='w', ms=4.4, mew=1.1)], ['detected by CHM v2', 'undetected by CHM v2'], 0, yb + hb + 12.0, ncol=2)
    save(cv, os.path.join(OUTF, 'FigTK'))
    dump('FigTK', dict(by_height=vals, detection_by_class=dc, p_status_by_class=T17['p_status_by_class']))


# ================================================================================================ Fig S14 (v33): transfer of the crown function and recovered counts
def figRV():
    """(a) leave-one-city-out transfer of the crown-diameter detection function (S30.crown_loco); (b) registered trees >= 8 m recovered from the
    detected trees with three detection rates: none, a model from the other cities (S8.ht) and 200 local trees (S30.count_local)."""
    L = F['S30.crown_loco']; PC = L['per_city']; SM = L['summary']; CL = F['S30.count_local']; HT = F['S8.ht']['per_city']
    cs = list(PC); ca = SM['cities_adj']
    obs = np.array([PC[c]['obs'] for c in cs]); pr = np.array([PC[c]['pred_crown'] for c in cs])
    oa = np.array([PC[c]['obs'] for c in ca]); pa = np.array([PC[c]['pred_crown_adj'] for c in ca])
    order = sorted(HT, key=lambda c: -HT[c]['detected'] / HT[c]['true']); nR = len(order); RH = 3.5
    ya = 8.0; hb = RH * nR
    cv = Canvas(ya + hb + 28.0)
    ax = cv.ax(13.0, ya, 62.0, 62.0, 'a'); cv.label(0, ya - 3.4, 'a', 'Crown function of the other cities')
    ax.plot([0.2, 1.0], [0.2, 1.0], ls=':', color=C['ref'], lw=0.8, zorder=1)
    for c in ca: ax.plot([PC[c]['pred_crown'], PC[c]['pred_crown_adj']], [PC[c]['obs']] * 2, color=C['v2'], lw=0.6, alpha=0.7, zorder=2)
    ax.plot(pr, obs, ls='none', marker=MK['v2'], color=C['v2'], zorder=3)
    half(ax, pa, oa, C['v2'], zorder=4)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(0.2, 1.0); pct_axis(ax, 'x', (0.2, 0.4, 0.6, 0.8, 1.0)); pct_axis(ax, 'y', (0.2, 0.4, 0.6, 0.8, 1.0))
    ax.set_xlabel('Predicted detection rate (%)'); ax.set_ylabel('Observed detection rate (%)')
    far = [i for i, c in enumerate(cs) if abs(PC[c]['obs'] - PC[c]['pred_crown']) > 0.1]
    place_labels(ax, pr[far], obs[far], [NAME[cs[i]] for i in far])
    hd = [handle(C['v2'], MK['v2']), handle(C['v2'], MK['v2'], mfc=C['v2'], mfcalt='white', fillstyle='bottom'), handle(C['ref'], ls=':', lw=0.8)]
    cv.legend(hd, [f"curve of the other cities ({SM['crown']['n']} cities):\nmean absolute error {SM['crown']['mae'] * 100:.1f} points",
                   f"with the city's own gap-midpoint rate ({SM['crown_adj']['n']}):\nmean absolute error {SM['crown_adj']['mae'] * 100:.1f} points", 'one-to-one line'],
              0, ya + 62.0 + 11.0, ncol=1)
    xb = 111.0; wb = 48.5
    ax = cv.ax(xb, ya, wb, hb, 'b'); cv.label(84.5, ya - 3.4, 'b', 'Trees ≥8 m recovered from detected trees')
    ax.axvline(1.0, color=C['ref'], ls=':', lw=0.8, zorder=1)
    rows = {}
    for i, c in enumerate(order):
        d = HT[c]['detected'] / HT[c]['true']; h = HT[c]['corrected'] / HT[c]['true']; e = CL['per_city_200'][c]['rel_err']
        ax.plot([1 - e, 1 + e], [i, i], color=C['ref'], lw=1.6, solid_capstyle='butt', zorder=2)
        ax.plot(1.0, i, ls='none', marker=MK['local'], color=C['ref'], ms=4.6, zorder=2)
        ax.plot(h, i, ls='none', marker=MK['model'], color=C['ref'], ms=4.6, mew=1.1, zorder=4)
        ax.plot(d, i, ls='none', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
        rows[c] = dict(detected=d, model=h, local200_rel_err=e)
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in order]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.3, 1.35); ax.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2]); ax.set_xticklabels(['40', '60', '80', '100', '120']); grid(ax, 'x')
    ax.set_xlabel('Estimated / registered trees ≥8 m (%)')
    hd = [handle(C['v2'], MK['v2'], ms=3.8), handle(C['ref'], MK['model'], ms=4.6, mew=1.1), handle(C['ref'], MK['local'], '-', ms=4.6, lw=1.6)]
    cv.legend(hd, ['detected trees', 'weighted by a model from the other cities', 'rate of 200 local trees, ± mean absolute error'], 84.5, ya + hb + 11.0, ncol=1)
    save(cv, os.path.join(OUTF, 'FigRV'))
    dump('FigRV', dict(transfer={c: dict(obs=PC[c]['obs'], pred_crown=PC[c]['pred_crown'], pred_crown_adj=PC[c].get('pred_crown_adj')) for c in cs},
                       labelled=[cs[i] for i in far], counts=rows))


# ================================================================================================ Fig S6: acquisition-month groups within a city
def fig3():
    CT = F['S3.contrasts']; rows = [(k, v) for k, v in CT.items() if 'OR' in v.get('all', {})]
    cmax = {}
    for k, v in rows: c = k.split('|')[0]; cmax[c] = max(cmax.get(c, 0), v['all']['OR'])
    rows.sort(key=lambda kv: (-cmax[kv[0].split('|')[0]], kv[0].split('|')[0], -kv[1]['all']['OR']))
    n = len(rows); RH = 4.5; y0 = 9.5; hh = RH * n
    cv = Canvas(y0 + hh + 24.5)
    ax = cv.ax(46.0, y0, 46.0, hh, 'a')
    bws = [('all', 'all trees', SEM['dist_all']), ('1000', 'within 1,000 m', SEM['dist_1000']), ('500', 'within 500 m', SEM['dist_500']), ('250', 'within 250 m', SEM['dist_250'])]
    for i, (k, v) in enumerate(rows):
        for j, (bw, lab, col) in enumerate(bws):
            e = v.get(bw, {})
            if 'OR' not in e: continue
            yy = i - 0.27 + j * 0.18
            ax.plot([e['lo'], e['hi']], [yy, yy], color=col, lw=0.9, solid_capstyle='butt')
            ax.plot(e['OR'], yy, ls='none', marker=MK['v2'], color=col, mec='0.25', mew=0.4, ms=3.4)
    ax.axvline(1, color=C['ref'], lw=0.7, ls=':')
    logx(ax, [0.05, 0.25, 1, 4, 16], (0.02, 40))
    cities = [k.split('|')[0] for k, _ in rows]
    for i in range(1, n):
        if cities[i] != cities[i - 1]: ax.axhline(i - 0.5, color='0.85', lw=0.5, gid='decor')
    ax.set_yticks(range(n)); ax.set_yticklabels([f"{NAME[k.split('|')[0]]}  {k.split('|')[1]} vs {v['ref']}" for k, v in rows]); ax.tick_params(axis='y', length=0)
    for t, (k, v) in zip(ax.get_yticklabels(), rows):
        if v['leafoff']: t.set_color(C['leafoff'])
    ax.set_ylim(n - 0.5, -0.5); ax.set_xlabel('Odds ratio of CHM v2 non-detection,\nmonth against reference (95% CI)')
    XS = [112.0, 133.0, 146.5, 160.5]; heads = ['trees\nmonth / ref', 'detection ≥8 m\nmonth / ref', 'OR\nall', 'OR\n≤500 m']
    for xh, hd in zip(XS, heads): cv.text(xh, y0 - 1.0, hd, ha='right', va='bottom', fontweight='bold', linespacing=1.05)
    for i, (k, v) in enumerate(rows):
        a = v['all']; e5 = v.get('500', {})
        vals = [f"{a['n1'] / 1000:.0f}k / {a['n0'] / 1000:.0f}k", f"{(1 - a['om_ge8_blk']) * 100:.0f}% / {(1 - a['om_ge8_ref']) * 100:.0f}%", f"{a['OR']:.2f}", f"{e5['OR']:.2f}" if 'OR' in e5 else '–']
        for xh, t in zip(XS, vals): cv.text(xh, y0 + RH * (i + 0.5), t, ha='right', va='center')
    cv.legend([handle(col, MK['v2'], '-', ms=3.4, mec='0.25', mew=0.4, lw=0.9) for _, _, col in bws], [lab for _, lab, _ in bws], 0, y0 + hh + 14.0, ncol=4,
              title='Trees included: distance to the other month group', alignment='left')
    cv.text(0, y0 - 1.0, 'Blue: leaf-off month by the calendar rule', ha='left', va='bottom', color=C['leafoff'])
    save(cv, os.path.join(OUTF, 'Fig3'))
    dump('Fig3', {k: v for k, v in rows})


# ================================================================================================ Fig S7: deciduous against evergreen trees within each acquisition-month group
def figSC():
    S = F['S21.scene']['no_palms']; G = pd.DataFrame(S['groups']); G['or'] = np.exp(G.contrast)
    lo_ = G[G.leafoff == 1].sort_values('or').reset_index(drop=True); ot = G[G.leafoff == 0].sort_values('or').reset_index(drop=True)
    RH = 3.45; y0 = 9.0; h2 = RH * len(ot)
    cv = Canvas(y0 + h2 + 14.0)
    for k, (D_, col, x0, title, pl) in enumerate(((lo_, C['leafoff'], 31.5, 'Leaf-off acquisition groups', 'a'), (ot, C['base'], 114.0, 'Other acquisition groups', 'b'))):
        h = RH * len(D_)
        ax = cv.ax(x0, y0, 45.5, h, pl); cv.label(x0 - 31.5, y0 - 3.6, pl, title)
        ax.axvline(1, color=C['ref'], lw=0.7, ls=':')
        ax.plot(D_['or'], range(len(D_)), ls='none', marker=MK['v2'], color=col, mec=C['edge'] if col == C['base'] else col, mew=0.6, ms=4.0)
        logx(ax, [0.5, 1, 2, 4, 8, 16, 32], (0.35, 40))
        ax.set_yticks(range(len(D_))); ax.set_yticklabels([f"{NAME[r.city]} {r.blk}" for _, r in D_.iterrows()]); ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(D_) - 0.5, -0.5); grid(ax, 'x')
        ax.set_xlabel('Odds ratio of non-detection,\ndeciduous against evergreen')
    save(cv, os.path.join(OUTF, 'FigSC'))
    dump('FigSC', dict(groups=G.to_dict('records')))


# ================================================================================================ Fig S8: phenology index of the acquisition-month groups
def fig5():
    VAL = json.load(open(os.path.join(ROOT, 'figures', 'Fig5_values.json')))       # block table and NDVI curves of stage 5 (v20 output)
    M = pd.DataFrame(VAL['blocks']); CU = VAL['curves']; S5B = F['S5.blocks']
    cv = Canvas(136.0)
    sz = lambda n: 10 + 50 * np.sqrt(n / M.n.max())
    def scatter(ax, xs):
        for lo, col in ((0, C['base']), (1, C['leafoff'])):
            d = M[M.leafoff == lo]
            ax.scatter(xs[d.index], 1 - d.om_ge8, s=sz(d.n), color=col, edgecolor=C['edge'], lw=0.4, zorder=3)
    ax = cv.ax(13.0, 8.0, 64.0, 48.0, 'a'); cv.label(0, 4.6, 'a', 'Phenology index and detection')
    scatter(ax, M.deficit)
    ax.set_xlim(-0.05, 0.95); ax.set_ylim(0.1, 1.0); pct_axis(ax, 'y', (0.25, 0.5, 0.75, 1.0)); ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_xlabel('A(1 − r)'); ax.set_ylabel('CHM v2 detection, trees ≥8 m (%)')
    sp_ = F['S5.model']['spearman']['deficit']
    ax.text(0.98, 0.97, f"Spearman ρ = {-sp_:.2f}".replace('-', '−') + f"\n{F['S5.model']['n_blocks_s2']} acquisition-month groups", transform=ax.transAxes, va='top', ha='right', fontsize=FS_ANN)
    sel = M[M.om_ge8 > 0.42]
    place_labels(ax, sel.deficit.values, 1 - sel.om_ge8.values, [f"{NAME[r.city]} {r.blk}" for _, r in sel.iterrows()])
    ax = cv.ax(97.0, 8.0, 48.0, 48.0, 'b'); cv.label(84.5, 4.6, 'b', 'Prediction from the other cities')
    ax.plot([0.1, 1.0], [0.1, 1.0], ls=':', color=C['ref'], lw=0.8, zorder=1)
    scatter(ax, 1 - M.pred_loco)
    ax.set_xlim(0.1, 1.0); ax.set_ylim(0.1, 1.0); pct_axis(ax, 'x', (0.25, 0.5, 0.75, 1.0)); pct_axis(ax, 'y', (0.25, 0.5, 0.75, 1.0))
    ax.set_xlabel('Predicted detection (%)'); ax.set_ylabel('Observed detection (%)')
    lo_ = F['S5.model']['loco']
    cv.text(97.0, 65.5, f"MAE {lo_['mae'] * 100:.1f} percentage points, r = {lo_['r']:.2f}", ha='left', va='top')
    sel = M[(M.om_ge8 - M.pred_loco).abs() > 0.25]
    place_labels(ax, (1 - sel.pred_loco).values, (1 - sel.om_ge8).values, [f"{NAME[r.city]} {r.blk}" for _, r in sel.iterrows()])
    hs = [plt.scatter([], [], s=sz(n), color='w', edgecolor=C['edge'], lw=0.4) for n in (5000, 50000, 300000)]
    cv.legend([handle(C['edge'], 'o', ms=5, mfc=C['leafoff'], mew=0.4), handle(C['edge'], 'o', ms=5, mfc=C['base'], mew=0.4)] + hs,
              ['leaf-off month (calendar rule)', 'other month', '5,000 trees', '50,000', '300,000'], 0, 72.0, ncol=5, columnspacing=1.2)
    # (c, d) corridor NDVI through the year, two acquisition-month groups of one city
    for k, (c, pair, pl) in enumerate((('dublin', ('2019-03', '2019-07'), 'c'), ('tokyo', ('2020-02', '2019-05'), 'd'))):
        x0 = 13.0 if k == 0 else 97.0
        ax = cv.ax(x0, 86.0, 64.0 if k == 0 else 62.5, 34.0, pl); cv.label(x0 - 13.0 if k == 0 else 84.5, 82.6, pl, f"Corridor NDVI, {NAME[c]}")
        for b in pair:
            v = CU[f'{c}|{b}']; am = int(b[5:7]); off = leafoff_month(b, CITY[c]['lat']); col = C['leafoff'] if off else C['edge']
            ax.plot(range(1, 13), v['clim'], color=col, lw=1.1, ls='-')
            ax.plot([am], [v['clim'][am - 1]], ls='none', marker='o', ms=5.5, mfc=C['leafoff'] if off else C['base'], mec=C['edge'], mew=0.5, zorder=4)
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']); ax.set_xlim(0.5, 12.5)
        ax.set_ylabel('NDVI, monthly 75th\npercentile 2019–2022'); ax.set_xlabel('Month')
        lab = [f"{b}: r = {S5B[f'{c}|{b}']['r']:.2f}" for b in pair]
        cv.legend([handle(C['leafoff'] if leafoff_month(b, CITY[c]['lat']) else C['edge'], 'o', '-', ms=5.5, mfc=C['leafoff'] if leafoff_month(b, CITY[c]['lat']) else C['base'], mec=C['edge'], mew=0.5)
                   for b in pair], lab, x0 - 13.0 if k == 0 else 84.5, 130.5, ncol=2, columnspacing=1.0)
    save(cv, os.path.join(OUTF, 'Fig5'))
    dump('Fig5', VAL)


# ================================================================================================ Fig S9: attribution of non-detection, per city
FEAT_LAB = {'logH': 'height (log)', 'dbh': 'DBH', 'lh': 'leaf habit', 'sp': 'species', 'age': 'age since planting', 'n15': 'trees within 15 m', 'n50': 'trees within 50 m',
            'dnn': 'nearest tree', 'shaded': 'sun-side building flag', 'shaded_anti': 'anti-solar building flag', 'hw': 'canyon H/W', 'lbd': 'building distance',
            'bld_hmean30': 'building height', 'elev': 'elevation', 'slope': 'slope', 'cos_inc': 'sun incidence', 'leafoff': 'leaf-off month', 'acq_month': 'acquisition month',
            'sun_el': 'sun elevation'}
GCOL = {'tree': SEM['attr_tree'], 'age': SEM['attr_age'], 'density': SEM['attr_density'], 'buildings': SEM['attr_buildings'], 'terrain': SEM['attr_terrain'], 'acquisition': SEM['attr_acquisition']}
GLAB = {'tree': 'tree (height, DBH, leaf habit, species)', 'age': 'age since planting', 'density': 'tree density', 'buildings': 'buildings', 'terrain': 'terrain', 'acquisition': 'acquisition month'}


def figAT():
    AT = F['S14.attribution']; per = AT['per_city']; G = list(AT['groups'])
    order = sorted(per, key=lambda c: (G.index(per[c]['dominant_group']), -per[c]['group_share'][per[c]['dominant_group']]))
    nR = len(order); RH = 4.0; y0 = 14.0; hh = RH * nR
    cv = Canvas(y0 + hh + 57.0)
    # (a) group shares
    ax = cv.ax(22.0, y0, 30.0, hh, 'a'); cv.label(0, 4.6, 'a', 'Share by group')
    left = np.zeros(nR)
    for g in G:
        v = np.array([per[c]['group_share'][g] for c in order])
        ax.barh(range(nR), v, left=left, color=GCOL[g], edgecolor=C['edge'], lw=0.35, hatch='....' if g == 'terrain' else None, height=0.74); left += v
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in order]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1); pct_axis(ax, 'x', (0, 0.5, 1.0)); ax.set_xlabel('Mean |SHAP| (%)')
    for i, c in enumerate(order): cv.text(60.0, y0 + RH * (i + 0.5), f"{per[c]['auc_cv5']:.2f}", ha='right', va='center')
    cv.text(60.0, y0 - 1.0, 'AUC', ha='right', va='baseline', fontweight='bold')
    # (b) feature shares
    feats = [f for g in G for f in AT['groups'][g]]
    M = np.array([[per[c]['mean_abs_shap'].get(f, np.nan) / sum(per[c]['mean_abs_shap'].values()) for f in feats] for c in order])
    xb0, cw = 63.5, 3.4; wb = cw * len(feats)
    ax = cv.ax(xb0, y0, wb, hh, 'b'); cv.label(xb0, 4.6, 'b', 'Share by feature')
    im = ax.imshow(M, cmap=SEM['cmap_count'], vmin=0, vmax=np.nanmax(M), aspect='auto', interpolation='nearest')
    ax.set_yticks([]); ax.set_xticks(range(len(feats))); ax.set_xticklabels([FEAT_LAB[f] for f in feats], rotation=90)
    gb = 0
    for g in G:
        k = len(AT['groups'][g]); ax.axvline(gb + k - 0.5, color='w', lw=1.2)
        ax.add_patch(Rectangle((gb - 0.5, -0.5 - 0.9), k, 0.6, fc=GCOL[g], ec=C['edge'], lw=0.35, clip_on=False, hatch='....' if g == 'terrain' else None, gid='decor'))
        gb += k
    boxed(ax)
    # (c) strata of the two top features
    UN = F['S13.union']['per_city']; rows = []
    for c in order:
        st = {k: v for k, v in per[c]['strata'].items() if v['om'] is not None and v['n'] >= 100}
        kw = max(st, key=lambda k: st[k]['om']); kb = min(st, key=lambda k: st[k]['om'])
        rows.append((c, 1 - UN[c]['all']['om_v2'], 1 - st[kw]['om'], st[kw]['share'], 1 - st[kb]['om']))
    xc0 = xb0 + wb + 4.0
    ax = cv.ax(xc0, y0, 152.5 - xc0, hh, 'c'); cv.label(xc0, 4.6, 'c', 'Strata')
    for i, (c, o, w, sh, b) in enumerate(rows):
        ax.plot([w, b], [i, i], color='0.62', lw=1.0, zorder=1, solid_capstyle='butt')
        ax.plot([b], [i], ls='none', marker='|', color='0.62', ms=4.0, mew=1.0, zorder=1)
        ax.plot([o], [i], ls='none', marker=MK['alltrees'], color=C['v2'], ms=6.0, mew=1.4, zorder=2)
        ax.plot([w], [i], ls='none', marker=MK['v2'], color=C['v2'], ms=3.6, zorder=3)
        cv.text(161.5, y0 + RH * (i + 0.5), f"{sh * 100:.0f}", ha='right', va='center')
    cv.text(161.5, y0 - 1.0, 'share', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(nR - 0.5, -0.5); ax.set_xlim(0, 1); pct_axis(ax, 'x', (0, 0.5, 1.0)); grid(ax, 'x')
    ax.set_xlabel('Detection (%)')
    yl = y0 + hh + 41.0
    cv.legend([patch_handle(GCOL[g], hatch='....' if g == 'terrain' else None) for g in G], [GLAB[g] for g in G], 0, yl, ncol=2, handlelength=1.2, title='Groups of causes (a, b)', alignment='left')
    cv.legend([handle(C['v2'], MK['alltrees'], ms=6.0, mew=1.4), handle(C['v2'], MK['v2'], ms=3.6), handle('0.62', '|', '-', ms=4.0, lw=1.0)],
              ['all trees', 'lowest-detection stratum', 'range to the highest-detection stratum'], 96.0, yl, ncol=1, title='CHM v2 detection (c)', alignment='left')
    colorbar(cv, im, xb0, y0 + hh + 29.0, wb, 2.0, '', ticks=None)
    cv.fig.axes[-1].set_xlabel('Share of mean |SHAP| (b)', fontsize=FS_ANN)
    save(cv, os.path.join(OUTF, 'FigAT'))
    dump('FigAT', dict(order=order, shares={c: per[c]['group_share'] for c in order}, auc={c: per[c]['auc_cv5'] for c in order},
                       strata={r[0]: dict(det_all=r[1], det_lowest=r[2], lowest_share=r[3], det_highest=r[4]) for r in rows}))


# ================================================================================================ Fig S10: street-level segmentation and the union of the two versions
def figSV():
    SV = F['S12.streetview']; per = SV['per_city']; summ = SV['summary']; cal = summ['lidar_calibration']
    TR = pd.read_csv(os.path.join(DATA_ROOT, 'streetview', 'trees.csv'))
    cities = sorted([c for c in per if per[c]['auc_detected_vs_omitted'] is not None], key=lambda c: per[c]['auc_detected_vs_omitted'])
    nR = len(cities); RH = 4.0; y0 = 10.0; hh = RH * nR
    cv = Canvas(y0 + hh + 30.0)
    ax = cv.ax(23.0, y0, 40.0, hh, 'a'); cv.label(0, y0 - 5.4, 'a', 'Vegetation in the crown window')
    for i, c in enumerate(cities):
        ax.plot([per[c]['mean_score_omitted'], per[c]['mean_score_detected']], [i, i], color='0.78', lw=1.0, zorder=1)
        cv.text(73.0, y0 + RH * (i + 0.5), f"{per[c]['auc_detected_vs_omitted']:.2f}", ha='right', va='center', color='k' if per[c]['auc_detected_vs_omitted'] >= 0.6 else '0.45')
        cv.text(92.0, y0 + RH * (i + 0.5), f"{per[c]['n_img_detected']} / {per[c]['n_img_omitted']}", ha='right', va='center', color='0.3')
    ax.plot([per[c]['mean_score_detected'] for c in cities], range(nR), ls='none', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
    ax.plot([per[c]['mean_score_omitted'] for c in cities], range(nR), ls='none', marker=MK['v2'], mfc='white', mec=C['v2'], mew=1.0, ms=3.8, zorder=3)
    cv.text(73.0, y0 - 1.0, 'AUC', ha='right', va='baseline', fontweight='bold'); cv.text(92.0, y0 - 1.0, 'images', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in cities]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.025, 0.6); pct_axis(ax, 'x', (0, 0.2, 0.4, 0.6)); ax.set_xlabel('Mean vegetation share (%)'); grid(ax, 'x')
    cv.legend([handle(C['v2'], MK['v2'], ms=3.8), handle(C['v2'], MK['v2'], mfc='white', mec=C['v2'], ms=3.8, mew=1.0)], ['detected by CHM v2', 'undetected'], 0, y0 + hh + 11.0, ncol=2)
    # (b) LiDAR calibration in Los Angeles County
    V_ = TR[TR.group.isin(['lidar_present', 'lidar_absent']) & TR.score.notna()]
    ax = cv.ax(113.0, y0, 46.5, 56.0, 'b'); cv.label(100.0, y0 - 5.4, 'b', 'LiDAR check, Los Angeles Co.')
    vp = np.sort(V_[V_.group == 'lidar_present'].score.clip(0, 1).values); va = np.sort(V_[V_.group == 'lidar_absent'].score.clip(0, 1).values)
    for v_, ls in ((vp, '-'), (va, '--')):
        ax.step(np.r_[0, v_, 1], np.r_[0, np.arange(1, len(v_) + 1) / len(v_), 1], where='post', color=C['ref'], lw=1.1, ls=ls)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); pct_axis(ax, 'x', (0, 0.25, 0.5, 0.75, 1.0)); pct_axis(ax, 'y')
    ax.set_xlabel('Vegetation share, maximum over\nimages (%)'); ax.set_ylabel('Cumulative share of trees (%)')
    corner_text(ax, f"AUC {cal['auc']:.2f}", order=('lr', 'ur', 'uc'))
    cv.legend([handle(C['ref'], ls='-', lw=1.1), handle(C['ref'], ls='--', lw=1.1)], [f"ALS height ≥2 m (n = {cal['n_present']})", f"ALS height <2 m (n = {cal['n_absent']})"],
              100.0, y0 + 75.0, ncol=1, handlelength=2.0)
    save(cv, os.path.join(OUTF, 'FigSV'))
    dump('FigSV', dict(streetview={c: per[c] for c in cities}, calibration=cal))


# ================================================================================================ Fig S11: height error of the detected trees and its correction
def fig7():
    S7 = F['S7.city']; num = [c for c, r in S7.items() if r['htype'] == 'm']
    cv = Canvas(180.0)
    mids = [2.5, 6, 10, 14, 18, 26]; hcs = HCS
    # (a) CHM v2 minus inventory height by height class
    ax = cv.ax(12.5, 8.0, 42.0, 40.0, 'a'); cv.label(0, 4.6, 'a', 'Error by height class')
    Y = []
    for c in num:
        y = [S7[c]['v2']['by_class'][h] if S7[c]['v2']['by_class'][h] is not None else np.nan for h in hcs]; Y.append(y)
        ax.plot(mids, y, color=C['v2_pale'], lw=0.6, zorder=1)
    Ya = np.array(Y, float); med = np.nanmedian(Ya, axis=0)
    ax.axhline(0, color=C['ref'], lw=0.7, ls=':')
    ax.plot(mids, med, ls='-', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
    ax.set_xlim(0, 30); ax.set_ylim(np.floor(np.nanmin(Ya)) - 1, np.ceil(np.nanmax(Ya)) + 1)
    ax.set_xlabel('Inventory height (m)'); ax.set_ylabel('CHM v2 − inventory height (m)')
    # (b) Los Angeles County: CHM minus LiDAR height
    lb = F['S6.lidar']['bias_by_lidar_class']; lm = [3, 6, 10, 14, 18, 26]
    ax = cv.ax(67.0, 8.0, 42.0, 40.0, 'b'); cv.label(57.0, 4.6, 'b', 'Against LiDAR, Los Angeles')
    ax.axhline(0, color=C['ref'], lw=0.7, ls=':')
    ax.plot(lm, [lb[k]['bias_v2'] for k in lb], ls='-', marker=MK['v2'], color=C['v2'], ms=3.8)
    ax.set_xlim(0, 30); ax.set_ylim(min(lb[k]['bias_v2'] for k in lb) - 1.5, max(lb[k]['bias_v2'] for k in lb) + 3)
    ax.set_xlabel('LiDAR height (m)'); ax.set_ylabel('CHM v2 − LiDAR height (m)')
    # (e) pooled hexbin of detected trees
    V = vlib(); parts = []
    for c in num:
        T = V.load(c); T = T[T.v2 >= 2]; parts.append(T.sample(min(20000, len(T)), random_state=0)[['height_m', 'v2']])
    D = pd.concat(parts); r = np.corrcoef(D.height_m, D.v2)[0, 1]
    old = json.load(open(os.path.join(ROOT, 'figures', 'Fig7_values.json')))['hexbin']
    assert len(D) == old['n'] and abs(r - old['r']) < 1e-9, (len(D), r, old)
    ax = cv.ax(119.0, 8.0, 30.0, 40.0, 'e'); cv.label(111.0, 4.6, 'c', 'Detected trees, pooled')
    hb = ax.hexbin(D.height_m, D.v2, gridsize=26, extent=(0, 40, 0, 40), cmap='Greys', mincnt=1, bins='log', lw=0)
    ax.plot([0, 40], [0, 40], color=C['ref'], lw=0.8, ls=':'); ax.set_xlim(0, 40); ax.set_ylim(0, 40); boxed(ax)
    ax.set_xlabel('Inventory height (m)'); ax.set_ylabel('CHM v2 height (m)')
    colorbar(cv, hb, 151.0, 8.0, 2.0, 40.0, 'Trees per hexagon', orientation='vertical')
    cv.legend([handle(C['v2_pale'], ls='-', lw=0.6), handle(C['v2'], MK['v2'], '-', ms=3.8)], [f'each city ({len(num)})', 'median of cities'], 0, 62.0, ncol=1)
    cv.text(111.0, 64.5, f"{len(num)} cities, ≤20,000 detected\ntrees each; n = {len(D):,}, r = {r:.2f}", ha='left', va='top')
    # (d, e) per city, ordered by the slope
    CO = F['S7.correction']['per_city']; sl = sorted(num, key=lambda c: S7[c]['v2']['slope']); nR = len(sl); RH = 4.1; y0 = 86.0; hh = RH * nR
    ax = cv.ax(23.0, y0, 31.5, hh, 'c'); cv.label(0, y0 - 3.6, 'd', 'Height error after correction')
    for i, c in enumerate(sl):
        v = [CO[c]['rmse_raw'], CO[c]['rmse_loco'], CO[c]['rmse_local200']]
        ax.plot([min(v), max(v)], [i, i], color='0.82', lw=0.9, zorder=1)
    ax.plot([CO[c]['rmse_raw'] for c in sl], range(nR), ls='none', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
    ax.plot([CO[c]['rmse_loco'] for c in sl], range(nR), ls='none', marker=MK['model'], color=C['ref'], ms=4.0, mew=1.0, zorder=3)
    ax.plot([CO[c]['rmse_local200'] for c in sl], range(nR), ls='none', marker=MK['local'], color=C['ref'], ms=4.4, zorder=4)
    allv = [CO[c][k] for c in sl for k in ('rmse_raw', 'rmse_loco', 'rmse_local200')]
    ax.set_xlim(np.floor(min(allv)) - 0.5, np.ceil(max(allv)) + 0.5); ax.set_xlabel('RMSE of height (m)'); grid(ax, 'x')
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in sl]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax = cv.ax(67.0, y0, 82.0, hh, 'd'); cv.label(57.0, y0 - 3.6, 'e', 'Slope of CHM v2 on inventory height')
    ax.axvline(1, color=C['ref'], lw=0.7, ls=':')
    for i, c in enumerate(sl):
        a_, b_ = S7[c]['v2']['slope'], min(S7[c]['v2']['slope_upper'], 3.0)
        ax.plot([a_, b_], [i, i], color='0.55', lw=1.2, zorder=1, solid_capstyle='butt')
        if S7[c]['v2']['slope_upper'] > 3: ax.annotate('', xy=(3.12, i), xytext=(2.95, i), arrowprops=dict(arrowstyle='-|>', color='0.55', lw=0.8, mutation_scale=6))
        else: ax.plot([b_], [i], ls='none', marker='|', color='0.55', ms=4.0, mew=1.2)
        ax.plot([a_], [i], ls='none', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
        cv.text(161.5, y0 + RH * (i + 0.5), f"{S7[c]['v2']['r']:.2f}", ha='right', va='center')
    cv.text(161.5, y0 - 1.0, 'r', ha='right', va='baseline', fontweight='bold', fontstyle='italic')
    ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(0, 3.2); ax.set_ylim(nR - 0.5, -0.5); grid(ax, 'x')
    ax.set_xlabel('Slope (dot: CHM v2 on inventory; bar end:\nreciprocal of inventory on CHM v2)')
    hd = [handle(C['v2'], MK['v2'], ms=3.8), handle(C['ref'], MK['model'], ms=4.0, mew=1.0), handle(C['ref'], MK['local'], ms=4.4)]
    cv.legend(hd, ['CHM v2 as published', 'model fitted on the other cities', 'linear fit to 200 local trees'], 0, y0 + hh + 14.0, ncol=3)
    save(cv, os.path.join(OUTF, 'Fig7'))
    dump('Fig7', dict(median_bias=[float(v) for v in med], lidar={k: {('om_v2_als_ge2' if kk == 'om_v2_confirmed' else kk): vv for kk, vv in v.items()} for k, v in lb.items()}, correction=CO, slopes={c: S7[c]['v2'] for c in sl}, hexbin=dict(n=int(len(D)), r=float(r))))


# ================================================================================================ Fig S12: street-level photographs of undetected trees with the CHM v2 chip
def figP():
    import rasterio, math, fsspec
    from rasterio.windows import Window
    from pyproj import Transformer
    from PIL import Image as PILImage
    os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
    BASE = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'
    def quadkey(lon, lat, z=10):
        n = 2 ** z; x = int((lon + 180) / 360 * n); y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
        q = ''
        for i in range(z, 0, -1):
            d = 0; m = 1 << (i - 1)
            if x & m: d += 1
            if y & m: d += 2
            q += str(d)
        return q
    tr = Transformer.from_crs(4326, 3857, always_xy=True); FS = fsspec.filesystem('https', client_kwargs={'trust_env': True}); OPEN = []
    def chip(lon, lat, half=30):
        """CHM v2 chip of at least 2 x half ground metres around the tree (web-mercator pixel = res x cos(lat) ground metres);
        extent (tree at 0, 0) and the 5 x 5 window in ground metres."""
        X, Y = tr.transform(lon, lat)
        src = rasterio.open(f'{BASE}/{quadkey(lon, lat)}.tif', opener=FS.open); OPEN.append(src)      # kept open (closing an fsspec-backed dataset raises here)
        k = math.cos(math.radians(lat)); g = src.res[0] * k
        r, c = src.index(X, Y); n = int(math.ceil(half / g))
        a = src.read(1, window=Window(c - n, r - n, 2 * n + 1, 2 * n + 1), boundless=True, fill_value=255).astype(float)
        a[a > 250] = np.nan
        Xc, Yc = src.xy(r, c); ox, oy = (Xc - X) * k, (Yc - Y) * k
        e = (n + 0.5) * g
        return a, n, g, (ox - e, ox + e, oy - e, oy + e), (ox - 2.5 * g, oy - 2.5 * g, 5 * g)
    ROWS = [('taipei_shadow', 13, ['013_main_638653158404240.jpg'], r'Taipei, $\it{Peltophorum\ pterocarpum}$, 13.7 m, sun-side building flag'),
            ('dublin_leafoff', 17, ['017_main_200319295910176.jpg', '017_pair_1453372399174870.jpg'], r'Dublin, $\it{Platanus}$ × $\it{hispanica}$, 7.5 m class, image of 2019-03'),
            ('tokyo_leafoff', 4, ['004_main_510908600083080.jpg', '004_pair_720451730568998.jpg'], r'Tokyo, $\it{Ginkgo\ biloba}$, 8.0 m, image of 2020-02'),
            ('lacounty_lidar', 1, ['001_main_755500165146744.jpg'], 'Los Angeles County, ALS height 14.3 m, image of 2020-03')]
    PH, CHW = 30.0, 30.0; pitch = PH + 17.0; y0 = 8.0
    cv = Canvas(y0 + 4 * pitch + 2.0)
    cmap = plt.get_cmap(SEM['cmap_height']).copy(); cmap.set_bad('0.80')
    vals = {}
    for i, (case, tid, files, lab) in enumerate(ROWS):
        M = pd.read_csv(os.path.join(ROOT, 'photos', f'{case}.csv')); r = M[M.tree == tid].iloc[0]
        a, n, g, ext, (wx, wy, ws) = chip(r.lon, r.lat); mx = np.nanmax(a[n - 2:n + 3, n - 2:n + 3])
        y = y0 + i * pitch
        cv.label(0, y - 2.6, 'abcd'[i], f"{lab}; CHM v2 window maximum {mx:.0f} m")
        x = 0.0; avail = 161.7 - CHW - 4.0; cw = (avail - 3.0) / 2 if len(files) == 2 else avail
        for j, f in enumerate(files):
            im = PILImage.open(os.path.join(ROOT, 'photos', case, f)); w, h = im.size
            tw = min(w, int(h * cw / PH)); th = int(tw * PH / cw); im = im.crop(((w - tw) // 2, (h - th) // 2, (w - tw) // 2 + tw, (h - th) // 2 + th))
            ax = cv.ax(x, y, cw, PH, f'{case}{j}'); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); boxed(ax)
            rr = M[M.file == f].iloc[0]
            cv.text(x, y + PH + 1.0, f"{rr.captured}, photo: {rr.creator} (Mapillary)\nlicence: CC BY-SA 4.0", ha='left', va='top', linespacing=1.1)
            x += cw + 3.0
        ax = cv.ax(161.7 - CHW, y, CHW, PH, f'{case}chip')
        imc = ax.imshow(a, cmap=cmap, vmin=0, vmax=25, extent=ext, interpolation='nearest')
        ax.scatter([0], [0], s=150, facecolor='none', edgecolor=C['ref'], lw=1.0); ax.add_patch(Rectangle((wx, wy), ws, ws, fill=False, ec='k', lw=0.7))
        ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_xticks([]); ax.set_yticks([]); boxed(ax)
        vals[case] = dict(tree=int(tid), lon=float(r.lon), lat=float(r.lat), height_m=float(r.height_m), chm_v2_window_max=float(mx), chip_pixel_ground_m=round(g, 3), chip_pixels=2 * n + 1, photos=files,
                          captured=[str(M[M.file == f].iloc[0].captured) for f in files], creators=[str(M[M.file == f].iloc[0].creator) for f in files])
    colorbar(cv, imc, 161.7 - CHW, y0 + 3 * pitch + PH + 3.0, CHW, 1.8, 'CHM v2 height (m)', ticks=[0, 10, 20])
    save(cv, os.path.join(OUTF, 'FigP'))
    dump('FigP', vals)


# ================================================================================================ Fig S1: study design (schematic)
def figW(H=None):
    if H is None:
        Hn = figW(H=150.0); return figW(H=Hn)
    cv = Canvas(H); fig = cv.fig
    ax = cv.ax(0, 0, W, cv.h, 'diagram'); ax._kit_panel = False
    ax.set_xlim(0, W); ax.set_ylim(cv.h, 0); ax.axis('off')
    r = fig.canvas.get_renderer()
    boxes = []
    def box(x, y, w, h, text, fc, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc, ec='0.35', lw=0.6, ls=ls))
        t = ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=FS_ANN, linespacing=1.12, gid='cell')
        boxes.append((x, y, w, h, t)); return (x, y, w, h)
    import matplotlib.text as _mt
    def th(text):
        tmp = _mt.Text(0, 0, text, fontsize=FS_ANN, linespacing=1.12); tmp.set_figure(fig); e = tmp.get_window_extent(r)
        return e.width / PT_PER_MM, e.height / PT_PER_MM
    COLS = [('Data', 0.0, 38.0), ('Per-tree variables', 43.5, 37.0), ('Analyses (sections of 3)', 85.5, 43.0), ('Outputs', 134.0, 27.7)]
    for name, x, w in COLS: ax.text(x + w / 2, 5.0, name, ha='center', va='baseline', fontsize=FS_PTITLE, fontweight='bold')
    S1s = F['S1.summary']
    data = [f"Tree inventories, {S1s['n_cities']} cities,\n{S1s['n_trees'] / 1e6:.2f} million trees", 'CHM v1 and v2 tiles\n(Meta and WRI, 1 m)', 'Acquisition dates\nper tile', 'Building footprints\n(Overture, 3D-GloBFP)',
            'Sentinel-2 L2A NDVI\n2019–2022', 'Copernicus DEM\n30 m', 'Crown diameter (15 cities),\nplanting year (4 cities);\nused in 3.2, 3.3 and 3.6',
            f"Airborne LiDAR, {F['S25.als']['summary']['n_sites_total']} sites\n(LINZ, EA, AHN4, IGN, 3DEP);\nused in 3.2", 'Street-level imagery\n(Mapillary, 2014–2026);\nused in 3.2, 3.6 and S2',
            '10 m canopy height\n(ETH, 2020); used in 3.1', 'Name lists (TaiCOL,\nYList, WFO, GBIF and\nothers); used in 3.6',
            'Orthophotos (IGN, NAIP,\nGSI, NLSC); used in Fig. 9']
    n_main = 6
    var = ['Inventory record:\nheight, DBH, species', 'CHM window maximum:\ndetected if ≥2 m in\n5 × 5 pixels', 'Acquisition month,\ncalendar leaf-off rule', 'Building geometry: sun-side,\nanti-solar, H/W, height',
           'Tree density: trees\nwithin 15 m and 50 m', 'Terrain: elevation,\nslope, sun incidence', 'NDVI phenology:\nr and A per month group']
    ana = ['3.1  Detection, CHM v1 baseline,\ngap midpoints, co-registration', '3.2  Reference data: planting\nyear, airborne LiDAR,\nstreet-level check', '3.3  Crown diameter, height\nand tree form',
           '3.4  Acquisition season and\nleaf habit', '3.5  Building shadow with an\nanti-solar negative control', '3.6  Detection by genus\nand species', '3.7  Composition of the\nundetected trees, height\nclasses, attribution',
           '3.8  Transfer between cities,\nlocal checks', 'S2, S3  Second implementation,\nsensitivity, height error']
    out = ['City detection rates\nand background\nrates', 'Detection functions\nof crown size and\nheight', 'Genus and species\nreference tables', 'Shares of the\nundetected trees\nby source', 'Local sample size\nand height\ncorrection',
           'Image cases on\northophotos (Fig. 9)', 'Register of verified\nfacts and open code']
    top = 8.5; gap = 1.6
    def column(items, x, w, fc, total_h=None, dashed_from=None):
        hs = [th(t)[1] + 1.8 for t in items]
        for t, (tw, _) in zip(items, [th(t) for t in items]): assert tw <= w - 1.6, (t, tw, w)
        if total_h is not None:
            extra = max(0.0, (total_h - sum(hs) - gap * (len(items) - 1)) / len(items)); hs = [h + extra for h in hs]
        out_, y = [], top
        for i, (t, h) in enumerate(zip(items, hs)):
            out_.append(box(x, y, w, h, t, fc, ls='-' if dashed_from is None or i < dashed_from else (0, (3, 2)))); y += h + gap
        return out_
    DB = column(data, COLS[0][1], COLS[0][2], '#E8F1FA', dashed_from=n_main)
    span = DB[-1][1] + DB[-1][3] - top
    VB = column(var, COLS[1][1], COLS[1][2], '#EAF5EA', total_h=DB[n_main - 1][1] + DB[n_main - 1][3] - top)
    AB = column(ana, COLS[2][1], COLS[2][2], '#FDF1E4', total_h=span)
    AB[-1]  # S2 box keeps the same colour family
    OB = column(out, COLS[3][1], COLS[3][2], '#F3EAF7', total_h=span)
    def bus(src, dst, xb, col='0.3'):
        ys = [b[1] + b[3] / 2 for b in src]; yd = [b[1] + b[3] / 2 for b in dst]; x0 = src[0][0] + src[0][2]; x1 = dst[0][0]
        ax.plot([xb, xb], [min(ys + yd), max(ys + yd)], color=col, lw=0.8)
        for y in ys: ax.plot([x0, xb], [y, y], color=col, lw=0.8)
        for y in yd: ax.annotate('', xy=(x1, y), xytext=(xb, y), arrowprops=dict(arrowstyle='-|>', color=col, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
    bus(DB[:n_main], VB, (COLS[0][1] + COLS[0][2] + COLS[1][1]) / 2)
    bus(VB, AB, COLS[1][1] + COLS[1][2] + 3.0)
    bus(AB, OB, (COLS[2][1] + COLS[2][2] + COLS[3][1]) / 2)
    cv.legend([handle('0.3', ls='-', lw=0.8), patch_handle('#E8F1FA', ec='0.35', lw=0.6)], ['per-tree table of\nevery city', 'reference data for\nsome cities, joined\nby position'],
              COLS[1][1], VB[-1][1] + VB[-1][3] + 3.0, ncol=1)
    bottom = max(DB[-1][1] + DB[-1][3], AB[-1][1] + AB[-1][3], OB[-1][1] + OB[-1][3]) + 1.5
    if H == 150.0:
        plt.close(fig); return bottom
    for p_ in cv.fig.legends[-1].get_patches(): p_.set_linestyle((0, (3, 2)))
    for x, y, w, h, t in boxes:
        bb = _mt.Text.get_window_extent(t, r)
        assert bb.width / PT_PER_MM <= w - 1.0 and bb.height / PT_PER_MM <= h - 0.8, t.get_text()
    save(cv, os.path.join(OUTF, 'FigW'))
    dump('FigW', dict(data=data, variables=var, analyses=ana, outputs=out))


if __name__ == '__main__':
    for f in (sys.argv[1:] or ['figS1', 'figTM', 'fig2', 'figPR', 'figTK', 'fig3', 'figSC', 'fig5', 'figAT', 'figSV', 'fig7', 'figRV', 'figP']):
        globals()[f]()
