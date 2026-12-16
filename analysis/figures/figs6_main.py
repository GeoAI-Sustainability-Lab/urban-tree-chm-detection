# -*- coding: utf-8 -*-
"""v25 main-text figures (Fig 1-8) on the figkit canvas (161.7 mm wide, panel letter and title above each panel, >= 7.5 pt,
layout audit before saving). Values come from outputs/verified_facts.json and the per-tree tables; each figure writes
figures/<name>_values.json.
usage: python3 code/figs6_main.py [fig0 fig1 figSP figAL figCX figCN figCM fig8]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f6base import *          # noqa
from shapely.geometry import box as sbox


# ================================================================================================ Fig 5: crown size
def figCX():
    S = F['S20.crown']; PC = S['per_city']; SM = S['summary']; A = F['S24.crown_adj']; G = F['S24.crown_gsd']; T = F['S26.crown_tree']
    cv = Canvas(145.5); x = np.arange(len(BINS))
    # (a) detection by crown class
    ax = cv.ax(12.5, 7.5, 64.0, 44.0, 'a'); cv.label(0, 4.2, 'a', 'Detection by crown diameter')
    for c in PC:
        y = [PC[c]['by_bin'][b]['det_v2'] if b in PC[c]['by_bin'] else np.nan for b in BINS]
        ax.plot(x, y, color=C['v2_pale'], lw=0.6, zorder=1)
    ax.axhline(0.5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    ax.plot(x, [SM['by_bin'][b]['median'] for b in BINS], ls='-', marker=MK['v2'], color=C['v2'], zorder=4)
    ax.plot(x, [A['by_bin_adj'][b]['median'] for b in BINS], ls='--', color=C['v2'], zorder=4)
    half(ax, x, [A['by_bin_adj'][b]['median'] for b in BINS], C['v2'], zorder=5)
    ax.set_xticks(x); ax.set_xticklabels(XL); ax.set_xlim(-0.4, len(BINS) - 0.6); ax.set_ylim(0, 1.0); pct_axis(ax)
    ax.set_xlabel('Inventory crown diameter (m)'); ax.set_ylabel('Detection rate (%)')
    hd = [handle(C['v2_pale'], ls='-', lw=0.6), handle(C['v2'], MK['v2'], '-'),
          handle(C['v2'], MK['v2'], '--', mfc=C['v2'], mfcalt='white', fillstyle='bottom'), handle(C['ref'], ls=':', lw=0.8)]
    cv.legend(hd[:3], [f"CHM v2, each city ({len(PC)})", 'CHM v2, median of cities', f"CHM v2, background-\nadjusted median ({A['n_cities']})"],
              0, 60.5, ncol=2, handlelength=2.0)
    # (b) crown diameter at 50 % detection against ground sampling distance
    ax = cv.ax(97.0, 7.5, 62.5, 44.0, 'b'); cv.label(84.5, 4.2, 'b', 'Crown diameter at 50% detection')
    gg = np.array([0.6, 1.27]); ax.plot(gg, 5 * gg, ls=':', color=C['ref'], lw=0.8, zorder=1)
    cs = G['cities']; gx = np.array([G['per_city'][c]['gsd_m'] for c in cs]); cy = np.array([G['per_city'][c]['c50'] for c in cs])
    TP = T['per_city']; ca = list(T['summary']['cities_adj'])
    ax2x = np.array([TP[c]['gsd_m'] for c in ca]); ax2y = np.array([TP[c]['c50_adj'] for c in ca])
    for c in ca:
        if c in G['per_city']: ax.plot([TP[c]['gsd_m']] * 2, [G['per_city'][c]['c50'], TP[c]['c50_adj']], color=C['v2'], lw=0.6, alpha=0.7, zorder=2)
    ax.plot(gx, cy, ls='none', marker=MK['v2'], color=C['v2'], zorder=3)
    half(ax, ax2x, ax2y, C['v2'], zorder=4)
    ax.set_xlim(0.6, 1.27); ax.set_ylim(0, 9.0); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    ax.set_xlabel('Ground sampling distance (m)'); ax.set_ylabel('Crown diameter (m)')
    mn = lambda v: f"{v:.2f}".replace('-', '−')
    hd = [handle(C['v2'], MK['v2']), handle(C['v2'], MK['v2'], mfc=C['v2'], mfcalt='white', fillstyle='bottom'), handle(C['ref'], ls=':', lw=0.8)]
    cv.legend(hd, [f"observed, {len(cs)} cities: Spearman ρ = {mn(G['rho'])}, p = {G['p']:.2f}",
                   f"background-adjusted, {len(ca)} cities: ρ = {mn(T['summary']['rho_gsd'])}, p = {T['summary']['p_gsd']:.2f}", 'width of the 5-pixel window'],
              84.5, 60.5, ncol=1)
    lab = [(TP[c]['gsd_m'], max(TP[c]['c50_adj'], G['per_city'][c]['c50']) if c in G['per_city'] else TP[c]['c50_adj'], NAME[c]) for c in ca]
    lab += [(G['per_city'][c]['gsd_m'], G['per_city'][c]['c50'], NAME[c]) for c in cs if c not in ca]
    # the three cities at a GSD of about 1.1 m and Los Angeles County are labelled to the right of their circles
    FIXB = {NAME['hongkong']: (1.4, 0.0, 'left', 'center', False), NAME['saopaulo']: (1.3, 0.0, 'left', 'center', False),
            NAME['taichung']: (1.3, 0.0, 'left', 'center', False), NAME['lacounty']: (1.0, 1.0, 'left', 'bottom', False),
            # London Camden, Bordeaux and Christchurch: stacked in the empty upper-left area, each with a leader to its pair
            NAME['camden']: (-1.3, 11.2, 'center', 'bottom', True), NAME['bordeaux']: (0.6, 5.5, 'right', 'bottom', True),
            NAME['christchurch']: (0.6, 7.2, 'right', 'bottom', True)}
    place_labels(ax, [t[0] for t in lab], [t[1] for t in lab], [t[2] for t in lab], fixed=FIXB)
    # (c) background rate against detection of the smallest crowns
    ax = cv.ax(12.5, 84.0, 64.0, 48.0, 'c'); cv.label(0, 80.7, 'c', 'Background rate and the smallest crowns')
    PA = A['per_city']; cs2 = sorted(PA)
    bx = np.array([PA[c]['gap_5px'] for c in cs2]); by = np.array([PC[c]['by_bin']['0-2']['det_v2'] for c in cs2])
    ax.plot([0, 1], [0, 1], ls=':', color=C['ref'], lw=0.8, zorder=1); ax.plot(bx, by, ls='none', marker=MK['v2'], color=C['v2'], zorder=3)
    ax.set_xlim(0, 0.7); ax.set_ylim(0, 1); pct_axis(ax, 'y'); pct_axis(ax, 'x', (0, 0.2, 0.4, 0.6))
    ax.set_xlabel('Between-tree midpoints with\nCHM v2 maximum ≥2 m (%)'); ax.set_ylabel('Detection of crowns 0–2 m (%)')
    gv = G['gap_vs_det02']
    ax.text(0.02, 0.97, f"Spearman ρ = {gv['rho']:.2f}, p = {gv['p']:.2f}", transform=ax.transAxes, ha='left', va='top', fontsize=FS_ANN)
    place_labels(ax, bx, by, [NAME[c] for c in cs2])
    # (d) palms and other trees, Los Angeles County
    ax = cv.ax(97.0, 84.0, 62.5, 48.0, 'd'); cv.label(84.5, 80.7, 'd', 'Palms, Los Angeles County')
    P = F['S21.palms']['per_city']['lacounty']; xp = [k for k in HCS if k in P['by_class'] and P['by_class'][k].get('det_palm') is not None]
    xx = range(len(xp))
    ax.plot(xx, [P['by_class'][k]['det_other'] for k in xp], ls='-', marker=MK['v2'], color=C['edge'], mfc=C['base'], mec=C['edge'], zorder=3)
    ax.plot(xx, [P['by_class'][k]['det_palm'] for k in xp], ls='-', marker=MK['v2'], color=C['tree'], zorder=3)
    ax.set_xticks(list(xx)); ax.set_xticklabels([k.replace('-', '–') if k != '20-40' else '>20' for k in xp]); ax.set_ylim(0, 1); pct_axis(ax)
    ax.set_xticklabels([k.replace('-', '–') if k != '20-40' else '>20' for k in xp], rotation=45, ha='right', rotation_mode='anchor')
    ax.set_xlabel('Inventory height class (m)'); ax.set_ylabel('CHM v2 detection rate (%)')
    ax.legend([handle(C['edge'], MK['v2'], '-', mfc=C['base'], mec=C['edge']), handle(C['tree'], MK['v2'], '-')], ['other trees', 'palms'], loc='lower right')
    save(cv, os.path.join(OUTF, 'FigCX'))
    dump('FigCX', dict(by_bin_v2=SM['by_bin'], by_bin_v1=SM['by_bin_v1'], by_bin_adj=A['by_bin_adj'], c50_obs={c: dict(gsd=float(a), c50=float(b)) for c, a, b in zip(cs, gx, cy)},
                       c50_adj_tree={c: dict(gsd=float(a), c50=float(b)) for c, a, b in zip(ca, ax2x, ax2y)}, palms={k: P['by_class'][k] for k in xp},
                       gap_vs_det02={c: dict(gap=float(a), det02=float(b)) for c, a, b in zip(cs2, bx, by)}))

# ================================================================================================ Fig 4: airborne LiDAR check
def figAL():
    A = F['S25.als']; PR = A['per_run']; CL = A['classes']; CLL = ['2–4', '4–8', '8–12', '12–16', '16–20', '≥20']
    ORDER = ['wellington', 'christchurch', 'camden2018', 'camden2020', 'amsterdam', 'paris', 'lyon', 'bordeaux', 'lacounty']
    NM = {'wellington': 'Wellington', 'christchurch': 'Christchurch', 'camden2018': 'London Camden', 'camden2020': 'London Camden',
          'amsterdam': 'Amsterdam', 'paris': 'Paris', 'lyon': 'Lyon', 'bordeaux': 'Bordeaux', 'lacounty': 'Los Angeles Co.'}
    SRC = {'LINZ': 'LINZ', 'Environment Agency': 'EA', 'Rijkswaterstaat / PDOK': 'AHN4', 'IGN': 'IGN', 'USGS': 'USGS 3DEP'}
    lab = {}
    for k in ORDER:
        r = PR[k]; a, b = r['acq_start'][:7], r['acq_end'][:7]
        als = 'ALS 2016' if k == 'lacounty' else (f'ALS {a}' if a == b else f'ALS {a} – {b}')
        als += f" ({SRC[r['provider']]})"
        c = r['city']; lat = CITY[c]['lat']
        if k == 'lacounty':
            m = r['chm_acq_months']; tot = sum(m.values()); top = max(m, key=m.get)
            chm = f'CHM v2 {top} ({m[top] / tot * 100:.0f}%)'; chm_off = leafoff_month(top, lat)
        else:
            e = CITY[c]; chm = f"CHM v2 {e['acq_main']}" + ('' if e['acq_main_share'] >= 0.95 else f" ({e['acq_main_share'] * 100:.0f}%)"); chm_off = e['leafoff_share'] >= 0.5
        lab[k] = (f"{NM[k]} ({r['n_sampled']:,} trees)", als, bool(r['leafoff_als']), chm, bool(chm_off))
    assert lab['camden2018'][2] and lab['camden2020'][2] and lab['paris'][2] and not lab['amsterdam'][2] and lab['bordeaux'][4]
    nR = len(ORDER); Y0, RH = 9.0, 10.6; hh = RH * nR
    cv = Canvas(Y0 + hh + 27.0)
    XA, WA, XB, WB, XC, WC = 53.0, 25.0, 84.0, 28.0, 117.5, 42.0
    axA = cv.ax(XA, Y0, WA, hh, 'a'); axB = cv.ax(XB, Y0, WB, hh, 'b'); axC = cv.ax(XC, Y0, WC, hh, 'c')
    cv.label(XA, Y0 - 3.4, 'a', 'ALS check'); cv.label(XB, Y0 - 3.4, 'b', 'CHM v2 detection'); cv.label(XC, Y0 - 3.4, 'c', 'CHM v2 by ALS height')
    norm = Normalize(0, 1)
    for i, k in enumerate(ORDER):
        r = PR[k]
        lo, hi = wilson(r['present6'], r['n_sampled'])
        axA.plot([lo, hi], [i, i], color=C['ref'], lw=1.0, solid_capstyle='butt')
        axA.plot(r['present6'], i, ls='none', marker=MK['als'], color=C['ref'], ms=4.0)
        axA.text(r['present6'], i - 0.27, f"{r['present6'] * 100:.1f}", ha='center', va='bottom', fontsize=FS_ANN)
        axB.plot(1 - r['om_v2_all'], i + 0.24, ls='none', marker=MK['alltrees'], color=C['v2'], ms=5.5, mew=1.3, zorder=2)
        axB.plot(1 - r['om_v2_confirmed'], i - 0.1, ls='none', marker=MK['v2'], color=C['v2'], zorder=4)
        for j, c in enumerate(CL):
            e = r['by_als_height'].get(c)
            if not e or e['n_far5'] < 50:
                axC.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc='white', ec='0.7', hatch='////', lw=0.3)); continue
            v = 1 - e['om_v2_far5']
            axC.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=CMAP_DET(norm(v)), ec='white', lw=0.8))
            axC.text(j, i, f"{v * 100:.0f}", ha='center', va='center', fontsize=FS_ANN, color='white' if v < 0.45 else 'black', gid='cell')
        name, als, aoff, chm, coff = lab[k]
        yc = Y0 + RH * (i + 0.5); xr = XA - 2.0
        cv.text(xr, yc - 3.3, name, ha='right', va='center', fontweight='bold')
        cv.text(xr, yc, als, ha='right', va='center', color=C['leafoff'] if aoff else 'k')
        cv.text(xr, yc + 3.3, chm, ha='right', va='center', color=C['leafoff'] if coff else 'k')
    for ax in (axA, axB, axC):
        ax.set_ylim(nR - 0.5, -0.5); ax.set_yticks([]); ax.spines['left'].set_visible(ax is not axC)
    for ax in (axA, axB):
        ax.grid(axis='x', color='0.9', lw=0.4); ax.set_axisbelow(True)
        for i in range(1, nR): ax.axhline(i - 0.5, color='0.9', lw=0.4, zorder=0, gid='decor')
    axA.set_xlim(0.76, 1.0); axA.set_xticks([0.8, 0.9, 1.0]); axA.set_xticklabels(['80', '90', '100']); axA.set_xlabel('Trees with ALS\nheight ≥2 m (%)')
    axB.set_xlim(0.2, 0.92); axB.set_xticks([0.2, 0.4, 0.6, 0.8]); axB.set_xticklabels(['20', '40', '60', '80']); axB.set_xlabel('Detection rate (%)')
    axC.set_xlim(-0.5, len(CL) - 0.5); axC.set_xticks(np.arange(len(CL) + 1) - 0.5); axC.set_xticklabels(['2', '4', '8', '12', '16', '20', '40'])
    axC.set_xlabel('ALS height (m), trees more than\n5 m from buildings'); axC.spines['bottom'].set_visible(False); axC.tick_params(axis='x', length=2)
    y1 = Y0 + hh
    hd = [handle(C['ref'], MK['als'], ms=4.0), handle(C['v2'], MK['v2']), handle(C['v2'], MK['alltrees'], ms=5.5, mew=1.3)]
    cv.legend(hd, ['share with ALS height ≥2 m (95% CI)', 'CHM v2, trees with ALS height ≥2 m', 'CHM v2, all inventoried trees'], 0, y1 + 12.0, ncol=2)
    cv.text(0, y1 + 24.5, 'Blue text: leaf-off month by the calendar rule.', ha='left', va='baseline', color=C['leafoff'])
    colorbar(cv, plt.cm.ScalarMappable(norm=norm, cmap=CMAP_DET), XC, y1 + 13.0, WC, 2.0, 'CHM v2 detection rate (%)',
             ticks=[0, 0.25, 0.5, 0.75, 1], ticklabels=['0', '25', '50', '75', '100'])
    cv.fig.axes[-1].xaxis.set_label_position('bottom')
    save(cv, os.path.join(OUTF, 'FigAL'))
    dump('FigAL', dict(labels=lab, rows={k: dict(present6=PR[k]['present6'], det_v1_als_ge2=1 - PR[k]['om_v1_confirmed'], det_v2_als_ge2=1 - PR[k]['om_v2_confirmed'],
                                                 det_v2_all=1 - PR[k]['om_v2_all'], det_v2_far5_by_class={c: 1 - PR[k]['by_als_height'][c]['om_v2_far5'] for c in CL if c in PR[k]['by_als_height']})
                                         for k in ORDER}))


# ================================================================================================ Fig 6: acquisition conditions
def figCN():
    Wc = F['S4.within_city']; P = F['S4.pooled']; LK = F['S4.lookup']
    S = {c: r for c, r in F['S2.shadow'].items() if 'v2' in r}; order = sorted(S, key=lambda c: S[c]['v2']['ratio'])
    GOOD = F['S21.shadow_test']['summary']['cities_sun_gt_anti']
    cv = Canvas(186.0)
    # (a) leaf-off against other months, deciduous and evergreen
    items = [(NAME[c], Wc[c]) for c in sorted(Wc, key=lambda c: NAME[c])] + [('Pooled, city effects', {'D': P['OR_leafoff_D'], 'E': P['OR_leafoff_E']})]
    ax = cv.ax(27.0, 8.0, 49.0, 4.6 * len(items), 'a'); cv.label(0, 4.6, 'a', 'Leaf-off acquisition by leaf habit')
    for i, (nm_, r) in enumerate(items):
        for k, col, dy in (('D', C['dec'], -0.17), ('E', C['eve'], 0.17)):
            if k in r:
                e = r[k]; ax.plot([e['lo'], e['hi']], [i + dy, i + dy], color=col, lw=1.0, solid_capstyle='butt')
                ax.plot(e['OR'], i + dy, ls='none', marker=MK['v2'], color=col, ms=3.8)
    ax.axvline(1, color=C['ref'], lw=0.7, ls=':'); ax.axhline(len(items) - 1.5, color='0.8', lw=0.5, gid='decor')
    logx(ax, [0.25, 0.5, 1, 2, 4, 8, 16, 32], (0.25, 40))
    ax.set_yticks(range(len(items))); ax.set_yticklabels([n_ for n_, _ in items]); ax.set_ylim(len(items) - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Odds ratio of non-detection, leaf-off\nagainst other months (95% CI)')
    cv.legend([handle(C['dec'], MK['v2'], '-', ms=3.8), handle(C['eve'], MK['v2'], '-', ms=3.8)], ['deciduous', 'evergreen'], 27.0, 51.5, ncol=2)
    # (b) detection by season, leaf habit and inventory height, trees without building flags
    rowsk = [('leaf-off', 'D'), ('leaf-off', 'E'), ('leaf-on', 'D'), ('leaf-on', 'E')]
    M = np.array([[LK.get(f'{s_}|{h}|none|{c}', {}).get('om_v2', np.nan) for c in HCS] for s_, h in rowsk]); Md = 1 - M
    ax = cv.ax(111.0, 8.0, 48.5, 4.6 * len(items), 'b'); cv.label(84.5, 4.6, 'b', 'Season, leaf habit and height')
    im = ax.imshow(Md, cmap=CMAP_DET, vmin=0.0, vmax=1.0, aspect='auto', interpolation='nearest')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]): ax.text(j, i, f'{Md[i, j] * 100:.0f}', ha='center', va='center', fontsize=FS_ANN, color='w' if Md[i, j] < 0.45 else 'k', gid='cell')
    ax.set_xticks(np.arange(7) - 0.5); ax.set_xticklabels(['1', '4', '8', '12', '16', '20', '40']); ax.set_xlabel('Inventory height (m)')
    ax.set_yticks(range(4)); ax.set_yticklabels(['leaf-off, deciduous', 'leaf-off, evergreen', 'other, deciduous', 'other, evergreen'])
    for t_, col in zip(ax.get_yticklabels(), (C['leafoff'], C['leafoff'], 'k', 'k')): t_.set_color(col)
    ax.tick_params(axis='y', length=0); boxed(ax, False)
    colorbar(cv, im, 111.0, 52.0, 48.5, 2.0, 'CHM v2 detection rate (%),\ntrees without building flags', ticks=[0, 0.25, 0.5, 0.75, 1], ticklabels=['0', '25', '50', '75', '100'])
    # (c) sun-side and anti-solar buildings
    y0c = 76.5; hc = 3.55 * len(order)
    ax = cv.ax(27.0, y0c, 41.0, hc, 'c'); cv.label(0, y0c - 3.6, 'c', 'Building flags by city')
    for i, c in enumerate(order):
        e = S[c]['v2']
        ax.plot([e['lo'], e['hi']], [i - 0.17, i - 0.17], color=C['sun'], lw=1.0, solid_capstyle='butt'); ax.plot(e['OR'], i - 0.17, ls='none', marker=MK['v2'], color=C['sun'], ms=3.6)
        ax.plot([e['lo_anti'], e['hi_anti']], [i + 0.17, i + 0.17], color=C['anti'], lw=1.0, solid_capstyle='butt'); ax.plot(e['OR_anti'], i + 0.17, ls='none', marker=MK['v2'], color=C['anti'], ms=3.6)
        cv.text(77.5, y0c + hc * (i + 0.5) / len(order), f"{e['ratio']:.2f}", ha='right', va='center', color='k' if c in GOOD else '0.45', fontweight='bold' if c in GOOD else 'normal')
    cv.text(77.5, y0c - 1.0, 'ratio', ha='right', va='baseline', fontweight='bold')
    ax.axvline(1, color=C['ref'], lw=0.7, ls=':')
    logx(ax, [0.25, 0.5, 1, 2, 4, 8], (0.15, 19))
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[c] for c in order]); ax.set_ylim(len(order) - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Odds ratio of CHM v2\nnon-detection (95% CI)')
    cv.legend([handle(C['sun'], MK['v2'], '-', ms=3.6), handle(C['anti'], MK['v2'], '-', ms=3.6)], ['sun-side building', 'anti-solar building (negative control)'],
              27.0, y0c + hc + 17.5, ncol=1)
    # (d) detection by building flag in the cities where the sun-side odds ratio exceeds the anti-solar one
    Gs = sorted(GOOD, key=lambda c: -S[c]['v2']['ratio']); xx = np.arange(len(Gs)); w = 0.27
    ax = cv.ax(97.0, y0c, 62.5, hc, 'd'); cv.label(84.5, y0c - 3.6, 'd', 'Detection by building flag')
    cols = (('om_v2_none', C['base']), ('om_v2_sun', C['sun']), ('om_v2_anti', C['anti']))
    for j, (k, col) in enumerate(cols):
        ax.bar(xx + (j - 1) * w, [1 - S[c][k] for c in Gs], w, color=col, edgecolor=C['edge'], lw=0.4)
    ax.set_xticks(xx); ax.set_xticklabels([NAME[c] for c in Gs], rotation=40, ha='right', rotation_mode='anchor'); ax.set_xlim(-0.6, len(Gs) - 0.4)
    ax.set_ylabel('CHM v2 detection rate (%)'); ax.set_ylim(0, 1.0); pct_axis(ax); grid(ax)
    cv.legend([patch_handle(C['base']), patch_handle(C['sun']), patch_handle(C['anti'])], ['no flagged building', 'sun-side building', 'anti-solar building'],
              97.0, y0c + hc + 17.5, ncol=2, handlelength=1.2)
    save(cv, os.path.join(OUTF, 'FigCN'))
    dump('FigCN', dict(leafoff={n_: r for n_, r in items}, lookup_detection=Md.tolist(), shadow={c: S[c] for c in order}, cities_sun_gt_anti=Gs))


# ================================================================================================ Fig 7: composition of the undetected trees, version change
def figCM():
    """Fig. 7 (v30): (a) composition of the trees undetected by CHM v2, (b) undetected share of trees against undetected share of crown area,
    (c) CHM v2 detection by inventory height class (S29.height_class). The v1-v2 panels of v29 are replaced; CHM v1 appears only in Fig. 2d."""
    CO = F['S21.composition']['per_city']; Ar = F['S24.crown_area']; HC = F['S29.height_class']
    CATS = ['lt8', 'ge8_lodec', 'ge8_sun', 'ge8_other']
    COL = {'lt8': C['tree'], 'ge8_lodec': C['leafoff'], 'ge8_sun': C['sun'], 'ge8_other': C['base']}
    LAB = {'lt8': 'inventory height below 8 m', 'ge8_lodec': '≥8 m, deciduous, leaf-off image', 'ge8_sun': '≥8 m, sun-side building flag', 'ge8_other': '≥8 m, none of these'}
    order = sorted(CO, key=lambda c: CO[c]['share_of_omitted']['lt8'])
    nR = len(order); y0 = 9.0; yc = y0 + 69.0; hc_ = 56.0; RH = (yc + hc_ - y0) / nR; hh = RH * nR
    cv = Canvas(176.0)
    # (a) composition
    ax = cv.ax(26.0, y0, 45.0, hh, 'a'); cv.label(0, y0 - 4.4, 'a', 'Undetected trees by condition')
    left = np.zeros(nR)
    for k in CATS:
        v = np.array([CO[c]['share_of_omitted'][k] for c in order])
        ax.barh(range(nR), v, left=left, color=COL[k], edgecolor=C['edge'], lw=0.4, height=0.66); left += v
    for i, c in enumerate(order):
        cv.text(79.0, y0 + RH * (i + 0.5), f"{CO[c]['n_omitted'] / CO[c]['n'] * 100:.0f}", ha='right', va='center')
    cv.text(79.0, y0 - 1.0, 'undetected (%)', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in order]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1); pct_axis(ax, 'x'); ax.set_xlabel('Share of the undetected trees (%)')
    cv.legend([patch_handle(COL[k]) for k in CATS], [LAB[k] for k in CATS], 0, y0 + hh + 11.5, ncol=2, handlelength=1.2)
    # (b) undetected share of trees against undetected share of crown area
    PA = Ar['per_city']; cs = sorted(PA)
    sx = np.array([PA[c]['share_count'] for c in cs]); sy = np.array([PA[c]['share_area'] for c in cs])
    ax = cv.ax(101.0, y0, 58.5, 48.0, 'b'); cv.label(88.0, y0 - 4.4, 'b', 'Undetected trees and crown area')
    ax.plot([0, 0.8], [0, 0.8], ls=':', color=C['ref'], lw=0.8, zorder=1)
    ax.plot(sx, sy, ls='none', marker=MK['v2'], mfc='white', mec=C['v2'], mew=1.0, zorder=3)
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8); pct_axis(ax, 'x', (0, 0.2, 0.4, 0.6, 0.8)); pct_axis(ax, 'y', (0, 0.2, 0.4, 0.6, 0.8))
    ax.set_xlabel('Share of trees (%)'); ax.set_ylabel('Share of crown area (%)')
    big = [i for i, c in enumerate(cs) if PA[c]['share_count'] > 0.5 or PA[c]['share_area'] > 0.3]
    place_labels(ax, sx[big], sy[big], [NAME[cs[i]] for i in big], grow_mm=(0, 1.5, 0, 0))
    # (c) CHM v2 detection by inventory height class: each city and median of cities (classes with >= 100 trees)
    HL = ['1-4', '4-8', '8-12', '12-16', '16-20', '20-40']; xh = np.arange(len(HL))
    ax = cv.ax(101.0, yc, 58.5, hc_, 'c'); cv.label(88.0, yc - 4.4, 'c', 'Detection by inventory height')
    for c, e in HC['per_city'].items():
        ks = [k for k in HL if k in e and e[k]['n'] >= HC['min_trees']]
        ax.plot([HL.index(k) for k in ks], [e[k]['det_v2'] for k in ks], color=C['v2_pale'], lw=0.6, zorder=1)
    ax.axhline(0.5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    ax.plot(xh, [HC['summary'][k]['median'] for k in HL], ls='-', marker=MK['v2'], color=C['v2'], zorder=3)
    ax.set_xticks(xh); ax.set_xticklabels([k.replace('-', '–') for k in HL]); ax.set_xlim(-0.4, len(HL) - 0.6); ax.set_ylim(0, 1.0); pct_axis(ax)
    ax.set_xlabel('Inventory height (m)'); ax.set_ylabel('Detection rate (%)')
    cv.legend([handle(C['v2_pale'], ls='-', lw=0.6), handle(C['v2'], MK['v2'], '-')],
              [f"CHM v2, each city ({len(HC['per_city'])})", 'CHM v2, median of cities'], 88.0, yc + hc_ + 11.5, ncol=2)
    save(cv, os.path.join(OUTF, 'FigCM'))
    dump('FigCM', dict(composition={c: CO[c]['share_of_omitted'] for c in order}, share={c: dict(count=float(a), area=float(b)) for c, a, b in zip(cs, sx, sy)},
                       height_class={k: HC['summary'][k] for k in HL}))


# ================================================================================================ Fig 8: transfer across cities and local checks
def fig8():
    """Fig. 8 (v36 layout): a, b, c are squares in one row; d spans the width of that row with the height of one square
    (two columns of cities that share the top and bottom bounds and the x scale).
    (a) leave-one-city-out model, trees >= 8 m (S8.loco); (b) crown-diameter function of the other cities (S30.crown_loco);
    (c) local samples (S8.local); (d) trees >= 8 m recovered from the detected trees (S8.ht, S30.count_local)."""
    from figkit import half
    LC = F['S8.loco']['per_city']; TB = F['S8.local']['table']
    L = F['S30.crown_loco']; PC = L['per_city']; SM = L['summary']; CL = F['S30.count_local']; HT = F['S8.ht']['per_city']
    order = sorted(HT, key=lambda c: -HT[c]['detected'] / HT[c]['true']); nR = len(order); nL = (nR + 1) // 2
    sq = 40.0; gx = 14.0; xa = 12.0; X = [xa, xa + sq + gx, xa + 2 * (sq + gx)]                 # a, b, c
    ya = 8.0; yl = ya + sq + 12.0; y2 = yl + 26.0                                                  # row 1, its legends, panel d
    cv = Canvas(y2 + sq + 22.0)
    pticks = (0.2, 0.4, 0.6, 0.8, 1.0)
    # (a) leave-one-city-out model, trees >= 8 m
    ax = cv.ax(X[0], ya, sq, sq, 'a'); cv.label(0, ya - 3.4, 'a', 'Model of the other cities')
    cs = list(LC); o = np.array([1 - LC[c]['obs_ge8'] for c in cs]); pr = np.array([1 - LC[c]['pred_ge8'] for c in cs])
    ax.plot([0.2, 1.0], [0.2, 1.0], ls=':', color=C['ref'], lw=0.8, zorder=1)
    ax.plot(pr, o, ls='none', marker=MK['model'], color=C['ref'], ms=4.2, mew=1.0, zorder=3)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(0.2, 1.0); pct_axis(ax, 'x', pticks); pct_axis(ax, 'y', pticks); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Predicted, trees ≥8 m (%)'); ax.set_ylabel('Observed, trees ≥8 m (%)')
    s8 = F['S8.loco']['summary']['ge8']
    far = [i for i, c in enumerate(cs) if abs(LC[c]['obs_ge8'] - LC[c]['pred_ge8']) > 0.1]
    place_labels(ax, pr[far], o[far], [NAME[cs[i]] for i in far])
    cv.legend([handle(C['ref'], MK['model'], ms=4.2, mew=1.0), handle(C['ref'], ls=':', lw=0.8)],
              [f"{len(cs)} cities, mean absolute\nerror {s8['mae'] * 100:.1f} points", 'one-to-one line'], 0, yl, ncol=1)
    # (b) crown-diameter function of the other cities, all trees
    cc = list(PC); ca = SM['cities_adj']
    obs = np.array([PC[c]['obs'] for c in cc]); prc = np.array([PC[c]['pred_crown'] for c in cc])
    oa = np.array([PC[c]['obs'] for c in ca]); pa = np.array([PC[c]['pred_crown_adj'] for c in ca])
    ax = cv.ax(X[1], ya, sq, sq, 'b'); cv.label(X[1] - xa, ya - 3.4, 'b', 'Crown function of the other cities')
    ax.plot([0.2, 1.0], [0.2, 1.0], ls=':', color=C['ref'], lw=0.8, zorder=1)
    for c in ca: ax.plot([PC[c]['pred_crown'], PC[c]['pred_crown_adj']], [PC[c]['obs']] * 2, color=C['v2'], lw=0.6, alpha=0.7, zorder=2)
    ax.plot(prc, obs, ls='none', marker=MK['v2'], color=C['v2'], ms=4.0, zorder=3)
    half(ax, pa, oa, C['v2'], zorder=4)
    ax.set_xlim(0.2, 1.0); ax.set_ylim(0.2, 1.0); pct_axis(ax, 'x', pticks); pct_axis(ax, 'y', pticks); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Predicted, all trees (%)'); ax.set_ylabel('Observed, all trees (%)')
    farc = [i for i, c in enumerate(cc) if abs(PC[c]['obs'] - PC[c]['pred_crown']) > 0.1]
    place_labels(ax, prc[farc], obs[farc], [NAME[cc[i]] for i in farc])
    cv.legend([handle(C['v2'], MK['v2'], ms=4.0), handle(C['v2'], MK['v2'], mfc=C['v2'], mfcalt='white', fillstyle='bottom', ms=4.0)],
              [f"{SM['crown']['n']} cities, mean absolute\nerror {SM['crown']['mae'] * 100:.1f} points",
               f"with the city's own midpoint\nrate ({SM['crown_adj']['n']}): {SM['crown_adj']['mae'] * 100:.1f} points"], X[1] - xa, yl, ncol=1)
    # (c) error of the city detection rate against the number of local trees
    ax = cv.ax(X[2], ya, sq, sq, 'c'); cv.label(X[2] - xa, ya - 3.4, 'c', 'Local samples')
    ns = [50, 100, 200, 500, 1000]
    spec = [('err_local', C['ref'], MK['local'], '-', 'mfc'), ('err_shrunk', C['v2'], 'X', '-', 'mfc'), ('err_full', C['v2'], 'X', '--', 'none')]
    for k, col, mk, ls, fill in spec:
        ax.plot(ns, [TB[str(n)][k]['median'] * 100 for n in ns], ls=ls, marker=mk, color=col, ms=4.8 if mk == MK['local'] else 4.2, mfc=col if fill == 'mfc' else 'white', zorder=3)
        ax.plot(ns, [TB[str(n)][k]['max'] * 100 for n in ns], ls=ls, color=col, lw=0.55, zorder=2)
    ax.plot(ns, [TB[str(n)]['se_binom']['median'] * 100 for n in ns], ls=':', color=C['ref'], lw=1.0, zorder=2)
    ax.axhline(TB['0']['err_model']['median'] * 100, color=C['ref'], lw=0.9, ls='--', zorder=1)
    logx(ax, ns, (40, 1250)); logx(ax, [1, 2, 5, 10, 20], (0.8, 32), axis='y')
    ax.set_xlabel('Inventoried trees checked'); ax.set_ylabel('Absolute error, trees ≥8 m\n(percentage points)')
    hd = [handle(C['ref'], MK['local'], '-', ms=4.8), handle(C['v2'], 'X', '-', ms=4.2), handle(C['v2'], 'X', '--', ms=4.2, mfc='white'),
          handle(C['ref'], ls=':', lw=1.0), handle(C['ref'], ls='--', lw=0.9)]
    cv.legend(hd, ['sample proportion', 'shrunk recalibration', 'full recalibration', 'binomial standard error', 'model without local trees'],
              X[2] - xa, yl, ncol=1, handlelength=1.8)
    # (d) registered trees >= 8 m recovered from the detected trees: two columns with the same bounds and x scale
    cv.label(0, y2 - 3.4, 'd', 'Trees ≥8 m recovered from the detected trees')
    lab = 26.0; wd = (W - 1.7 - 2 * lab - 1.0) / 2                                              # label space and axes width of each column
    rows = {}
    for k, part in enumerate((order[:nL], order[nL:])):
        ax = cv.ax(lab + k * (wd + lab + 1.0), y2, wd, sq, 'd' if k == 0 else 'd2')
        ax.axvline(1.0, color=C['ref'], ls=':', lw=0.8, zorder=1)
        for i, c in enumerate(part):
            d = HT[c]['detected'] / HT[c]['true']; h = HT[c]['corrected'] / HT[c]['true']; e = CL['per_city_200'][c]['rel_err']
            ax.plot([1 - e, 1 + e], [i, i], color=C['ref'], lw=1.4, solid_capstyle='butt', zorder=2)
            ax.plot(1.0, i, ls='none', marker=MK['local'], color=C['ref'], ms=4.0, zorder=2)
            ax.plot(h, i, ls='none', marker=MK['model'], color=C['ref'], ms=4.0, mew=1.0, zorder=4)
            ax.plot(d, i, ls='none', marker=MK['v2'], color=C['v2'], ms=3.6, zorder=3)
            rows[c] = dict(detected=d, model=h, local200_rel_err=e, column=k + 1, row=i + 1)
        ax.set_yticks(range(len(part))); ax.set_yticklabels([NAME[c] for c in part]); ax.set_ylim(nL - 0.5, -0.5); ax.tick_params(axis='y', length=0)
        ax.set_xlim(0.3, 1.35); ax.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2]); ax.set_xticklabels(['40', '60', '80', '100', '120']); grid(ax, 'x')
        ax.set_xlabel('Recovered / inventoried trees (%)')
    hd = [handle(C['v2'], MK['v2'], ms=3.6), handle(C['ref'], MK['model'], ms=4.0, mew=1.0), handle(C['ref'], MK['local'], '-', ms=4.0, lw=1.4)]
    cv.legend(hd, ['detected trees', 'weighted by the model of panel a', 'rate of 200 local trees ± mean relative error'], 0, y2 + sq + 12.0, ncol=3, columnspacing=1.2)
    save(cv, os.path.join(OUTF, 'Fig8'))
    dump('Fig8', dict(loco=LC, table=TB, transfer={c: dict(obs=PC[c]['obs'], pred_crown=PC[c]['pred_crown'], pred_crown_adj=PC[c].get('pred_crown_adj')) for c in cc},
                      labelled_a=[cs[i] for i in far], labelled_b=[cc[i] for i in farc], counts=rows, layout=dict(square_mm=sq, d_columns=[nL, nR - nL])))

# ================================================================================================ Fig 3: trees against gap midpoints, window, co-registration
def figSP():
    S = F['S19.specificity']; PC = S['per_city']; SM = S['summary']
    cv = Canvas(136.0)
    # (a) window width
    ax = cv.ax(13.0, 8.0, 63.5, 44.0, 'a'); cv.label(0, 4.6, 'a', 'Window width')
    px = np.array([2 * k + 1 for k in range(9)])
    gc = [c for c in PC if PC[c]['gap'] is not None]
    Tm = np.array([PC[c]['tree'] for c in PC]); Gm = np.array([PC[c]['gap'] for c in gc])
    ax.axvline(5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    for M_, fill in ((Tm, C['v2']), (Gm, 'white')):
        ax.fill_between(px, np.percentile(M_, 25, axis=0), np.percentile(M_, 75, axis=0), color=C['v2'], alpha=0.14, lw=0, zorder=1)
        ax.plot(px, np.median(M_, axis=0), ls='-', marker=MK['v2'], color=C['v2'], mfc=fill, mec=C['v2'], zorder=3)
    ax.set_xticks(px); ax.set_xlim(0, 18); ax.set_ylim(0, 1); pct_axis(ax)
    ax.set_xlabel('Window width (pixels)'); ax.set_ylabel('CHM v2 maximum ≥2 m (%)')
    # (b) cities, 5-pixel window
    order = sorted(PC, key=lambda c: PC[c]['tree_5px']); nR = len(order); RH = 4.3; hh = RH * nR
    ax = cv.ax(106.0, 8.0, 44.0, hh, 'b'); cv.label(84.5, 4.6, 'b', 'Cities, 5-pixel window')
    for i, c in enumerate(order):
        e = PC[c]
        if e['gap_5px'] is not None:
            ax.plot([e['gap_5px'], e['tree_5px']], [i, i], color='0.75', lw=0.7, zorder=1)
            ax.plot(e['gap_5px'], i, ls='none', marker=MK['v2'], mfc='white', mec=C['v2'], ms=4.0, zorder=3)
        ax.plot(e['tree_5px'], i, ls='none', marker=MK['v2'], color=C['v2'], ms=4.0, zorder=3)
        if 'nontree' in e: ax.plot(e['nontree']['det_5px'], i, ls='none', marker=MK['vacant'], mfc='white', mec=C['ref'], ms=4.6, zorder=2)
        if 'vacant' in e: ax.plot(e['vacant']['det_5px'], i, ls='none', marker=MK['site'], mfc='white', mec=C['ref'], ms=4.6, zorder=2)
        cv.text(161.0, 8.0 + RH * (i + 0.5), f"{e['window5px_m']:.1f}", ha='right', va='center')
    cv.text(161.0, 7.0, 'width (m)', ha='right', va='baseline', fontweight='bold')
    ax.set_yticks(range(nR)); ax.set_yticklabels([NAME[c] for c in order]); ax.set_ylim(nR - 0.5, -0.5); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1); pct_axis(ax, 'x'); ax.set_xlabel('CHM v2 maximum ≥2 m (%)'); grid(ax, 'x')
    # (c) co-registration
    off = SM['shift']['offsets_px']
    G = np.median(np.array([PC[c]['shift']['grid'] for c in PC]), axis=0)
    ax = cv.ax(13.0, 75.5, 40.0, 40.0, 'c'); cv.label(0, 72.1, 'c', 'Window shift')
    vlo, vhi = np.floor(G.min() * 20) / 20, np.ceil(G.max() * 20) / 20
    im = ax.imshow(G, cmap=CMAP_DET, vmin=vlo, vmax=vhi, origin='upper', extent=(off[0] - 1, off[-1] + 1, off[-1] + 1, off[0] - 1), interpolation='nearest')
    ax.plot(0, 0, ls='none', marker='+', color='k', ms=7, mew=1.0)
    ax.set_xticks(off[::2]); ax.set_yticks(off[::2]); ax.set_xlabel('Shift east (pixels)'); ax.set_ylabel('Shift south (pixels)'); boxed(ax)
    tk = np.arange(np.ceil(vlo * 10) / 10, vhi + 1e-9, 0.1)
    colorbar(cv, im, 56.0, 75.5, 2.2, 40.0, 'Detection of trees ≥8 m (%),\nmedian of cities', ticks=tk, ticklabels=[f'{t * 100:.0f}' for t in tk], orientation='vertical')
    hd = [handle(C['v2'], MK['v2'], ms=4.0), handle(C['v2'], MK['v2'], ms=4.0, mfc='white', mec=C['v2']), handle(C['ref'], MK['vacant'], ms=4.6, mfc='white'),
          handle(C['ref'], MK['site'], ms=4.6, mfc='white'), patch_handle(C['v2'], ec='none'), handle(C['ref'], ls=':', lw=0.8)]
    hd[4].set_alpha(0.14)
    cv.legend(hd, ['inventoried trees', 'gap midpoints between trees', 'records of vacant sites or stumps', 'vacant planting sites (status field)',
                   'interquartile range of cities', '5-pixel window of the analysis'], 0, 124.0, ncol=2, handlelength=1.6)
    save(cv, os.path.join(OUTF, 'FigSP'))
    dump('FigSP', dict(by_width_px=px.tolist(), tree_median=np.median(Tm, axis=0).tolist(), gap_median=np.median(Gm, axis=0).tolist(),
                       cities={c: dict(tree=PC[c]['tree_5px'], gap=PC[c]['gap_5px'], window_m=PC[c]['window5px_m']) for c in PC}, shift_median=G.tolist()))


# ================================================================================================ Fig 2: cities, acquisition months, detection of trees >= 12 m
def fig1():
    import geopandas as gpd
    world = gpd.read_file(NE_COUNTRIES)
    Cd = pd.DataFrame(CITY).T
    for k in ['lon', 'lat', 'n', 'om_v1', 'om_v2', 'om_v1_ge12', 'om_v2_ge12']: Cd[k] = Cd[k].astype(float)
    SPc = F['S19.specificity']['per_city']          # CHM v2 at gap midpoints, 5 x 5 pixel window (23 cities)
    KG = F['S0.koppen']
    cv = Canvas(198.0)
    norm = Normalize(0.5, 1.0); sz = lambda v: np.sqrt(v) / 9
    def mappanel(ax, ext):
        world.plot(ax=ax, color='0.92', edgecolor='white', lw=0.35)
        for col in ax.collections: col.set_gid('decor')
        Cs = Cd.sort_values('n', ascending=False)          # large circles first, small ones on top
        sc = ax.scatter(Cs.lon, Cs.lat, s=sz(Cs.n), c=1 - Cs.om_v2_ge12, cmap=CMAP_DET, norm=norm, edgecolor='k', lw=0.4, zorder=3)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('auto'); boxed(ax); ax.set_xlabel(''); ax.set_ylabel('')
        ax.grid(color='0.82', lw=0.35); ax.set_axisbelow(True)
        return sc
    def deg(ax, xt, yt):
        ax.set_xticks(xt); ax.set_xticklabels([f"{abs(v)}°{'W' if v < 0 else ('E' if v > 0 else '')}" for v in xt])
        ax.set_yticks(yt); ax.set_yticklabels([f"{abs(v)}°{'S' if v < 0 else ('N' if v > 0 else '')}" for v in yt])
    # (a) all cities
    ax = cv.ax(10.0, 8.0, 88.0, 40.0, 'a'); cv.label(0, 4.6, 'a', 'Study cities')
    sc = mappanel(ax, (-130, 180, -62, 68)); deg(ax, [-120, -60, 0, 60, 120, 180], [-40, 0, 40])
    eu = (-10, 20, 40, 57)
    ax.add_patch(Rectangle((eu[0], eu[2]), eu[1] - eu[0], eu[3] - eu[2], fill=False, lw=0.8, ec='k', ls='--', zorder=4))
    out = [c for c in Cd.index if not (eu[0] <= Cd.lon[c] <= eu[1] and eu[2] <= Cd.lat[c] <= eu[3])]
    FIXA = {NAME['adelaide']: (-1.3, 0.0, 'right', 'center', False), NAME['sydney']: (0.0, 1.3, 'center', 'bottom', False),
            NAME['wellington']: (0.87, 8.2, 'right', 'bottom', True), NAME['christchurch']: (0.99, -1.5, 'right', 'top', False),
            NAME['taipei']: (1.5, 0.2, 'left', 'center', False), NAME['taichung']: (1.5, -1.46, 'left', 'top', False)}
    place_labels(ax, Cd.lon[out].values, Cd.lat[out].values, [NAME[c] for c in out], radii=(3, 5.5, 9, 13, 18, 25, 33, 42), passes=5, fixed=FIXA)
    # (b) Europe
    ax2 = cv.ax(110.0, 8.0, 47.5, 40.0, 'b'); cv.label(101.5, 4.6, 'b', 'Europe')
    mappanel(ax2, (-11, 21, 39.0, 58.5)); deg(ax2, [-10, 0, 10, 20], [40, 45, 50, 55])
    inn = [c for c in Cd.index if c not in out]
    place_labels(ax2, Cd.lon[inn].values, Cd.lat[inn].values, [NAME[c] for c in inn], radii=(3, 5.5, 9, 13, 18, 25, 33, 42), passes=5)
    # size legend and colour scale under the maps
    hs = [plt.scatter([], [], s=sz(k), c='w', edgecolor='k', lw=0.4) for k in (1000, 50000, 300000)]
    cv.legend(hs, ['1,000', '50,000', '300,000 trees'], 10.0, 58.0, ncol=3, handletextpad=0.4, columnspacing=1.6)
    colorbar(cv, sc, 110.0, 59.0, 47.5, 2.0, 'CHM v2 detection rate of trees ≥12 m (%)', ticks=[0.5, 0.75, 1.0], ticklabels=['50', '75', '100'])
    # (c) acquisition months and (d) CHM v1 and v2 at all trees and at the gap midpoints (v38: CHM v1 at the same midpoints, S34.gap_version),
    #     cities ordered by CHM v2 detection of trees >= 12 m
    D = Cd.sort_values('om_v2_ge12', ascending=True); order = list(D.index); nR = len(order); RH = 3.45; y0 = 81.0; hh = RH * nR
    ax3 = cv.ax(40.0, y0, 58.0, hh, 'c'); cv.label(0, y0 - 4.4, 'c', 'Acquisition month')
    for i, c in enumerate(order):
        lat = Cd.lat[c]; lo_m = [11, 12, 1, 2, 3] if lat > 28 else ([5, 6, 7, 8, 9] if lat < -28 else [])
        for m in lo_m: ax3.add_patch(Rectangle((m - 0.5, i - 0.5), 1, 1, color=C['leafoff'], alpha=0.13, lw=0, gid='decor'))
        blocks = CITY[c]['blocks_ge3000']; tot = sum(blocks.values())
        for b, nb in blocks.items():
            m = int(b[5:7]); off = m in lo_m
            ax3.scatter(m, i, s=5 + 42 * nb / tot, color=C['leafoff'] if off else C['base'], edgecolor=C['edge'], lw=0.35, zorder=3)
        main = max(blocks, key=blocks.get)
        cv.text(105.0, y0 + RH * (i + 0.5), main[:4], ha='right', va='center')
    cv.text(105.0, y0 - 1.0, 'year', ha='right', va='baseline', fontweight='bold')
    ax3.set_xlim(0.5, 12.5); ax3.set_xticks(range(1, 13)); ax3.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax3.set_ylim(nR - 0.5, -0.5); ax3.set_yticks(range(nR)); ax3.set_yticklabels([f"{NAME[c]} ({KG[c]['majority']})" for c in order]); ax3.tick_params(axis='y', length=0)
    ax3.set_xlabel('Month'); grid(ax3, 'y')
    ax4 = cv.ax(110.0, y0, 40.0, hh, 'd'); cv.label(101.5, y0 - 4.4, 'd', 'Trees and between-tree midpoints')
    gp = {c: SPc[c]['gap_5px'] for c in order}
    GVc = F['S34.gap_version']['per_city']
    gp1 = {c: (GVc[c]['gap_v1'] if gp[c] is not None else None) for c in order}
    assert all((gp[c] is not None) == GVc[c]['in_summary'] and (gp[c] is None or gp[c] == GVc[c]['gap_v2']) for c in order)
    for i, c in enumerate(order):
        vals = [1 - D.om_v1[c], 1 - D.om_v2[c]] + ([gp[c], gp1[c]] if gp[c] is not None else [])
        ax4.plot([min(vals), max(vals)], [i, i], color='0.78', lw=1.0, zorder=1)
        cv.text(161.0, y0 + RH * (i + 0.5), f"{CITY[c]['n'] / 1000:.0f}k", ha='right', va='center')
    ax4.plot(1 - D.om_v1, range(nR), ls='none', marker=MK['v1'], color=C['v1'], ms=3.6, zorder=2)
    ax4.plot(1 - D.om_v2, range(nR), ls='none', marker=MK['v2'], color=C['v2'], ms=3.8, zorder=3)
    gi_ = [i for i, c in enumerate(order) if gp[c] is not None]
    ax4.plot([gp1[order[i]] for i in gi_], gi_, ls='none', marker=MK['v1'], mfc='white', mec=C['v1'], mew=1.0, ms=3.6, zorder=2)
    ax4.plot([gp[order[i]] for i in gi_], gi_, ls='none', marker=MK['v2'], mfc='white', mec=C['v2'], mew=1.0, ms=3.8, zorder=3)
    cv.text(161.0, y0 - 1.0, 'trees', ha='right', va='baseline', fontweight='bold')
    ax4.set_ylim(nR - 0.5, -0.5); ax4.set_yticks([]); ax4.spines['left'].set_visible(False)
    ax4.set_xlim(0.0, 1.0); pct_axis(ax4, 'x', (0, 0.2, 0.4, 0.6, 0.8, 1.0)); ax4.set_xlabel('Share with window maximum ≥2 m (%)'); grid(ax4, 'x')
    hd = [handle(C['edge'], 'o', ms=4.5, mfc=C['leafoff'], mec=C['edge'], mew=0.35), handle(C['edge'], 'o', ms=4.5, mfc=C['base'], mec=C['edge'], mew=0.35),
          patch_handle(C['leafoff'], ec='none')]
    hd[2].set_alpha(0.13)
    cv.legend(hd, ['leaf-off month (dot size: share of trees)', 'other month', 'leaf-off months, calendar rule'], 0, y0 + hh + 11.0, ncol=1)
    hd = [handle(C['v1'], MK['v1'], ms=3.6), handle(C['v1'], MK['v1'], mfc='white', mec=C['v1'], mew=1.0, ms=3.6),
          handle(C['v2'], MK['v2'], ms=3.8), handle(C['v2'], MK['v2'], mfc='white', mec=C['v2'], mew=1.0, ms=3.8)]
    cv.legend(hd, ['CHM v1, inventoried trees', 'CHM v1, midpoints', 'CHM v2, inventoried trees', 'CHM v2, midpoints'], 84.0, y0 + hh + 11.0, ncol=2)
    save(cv, os.path.join(OUTF, 'Fig1'))
    dump('Fig1', {c: dict(det_v1=float(1 - D.om_v1[c]), det_v2=float(1 - D.om_v2[c]), gap_v1=gp1[c], gap_v2=gp[c], det_v2_ge12=float(1 - D.om_v2_ge12[c]), n=int(CITY[c]['n']),
                          koppen=KG[c]['majority'], blocks=CITY[c]['blocks_ge3000']) for c in order})


# ================================================================================================ Fig 1: one street block in three products
def _draw_framework(cv, top=13.0):
    """Study framework (v31: moved from Fig. S1 into Fig. 1a). Draws on a transparent axis spanning the canvas, coordinates in mm from the
    top-left corner; returns the bottom of the drawing (mm)."""
    from matplotlib.patches import FancyBboxPatch
    import matplotlib.text as _mt
    fig = cv.fig
    ax = cv.ax(0, 0, W, cv.h, 'diagram'); ax._kit_panel = False
    ax.set_xlim(0, W); ax.set_ylim(cv.h, 0); ax.axis('off')
    r = fig.canvas.get_renderer(); boxes = []
    def box(x, y, w, h, text, fc, ls='-'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=fc, ec='0.35', lw=0.6, ls=ls))
        t = ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=FS_ANN, linespacing=1.12, gid='cell')
        boxes.append((x, y, w, h, t)); return (x, y, w, h)
    def th(text):
        tmp = _mt.Text(0, 0, text, fontsize=FS_ANN, linespacing=1.12); tmp.set_figure(fig); e = tmp.get_window_extent(r)
        return e.width / PT_PER_MM, e.height / PT_PER_MM
    gx = 6.0; cw = (W - 3 * gx) / 4
    COLS = [(name, k * (cw + gx), cw) for k, name in enumerate(('Data', 'Per-tree variables', 'Analyses', 'Outputs'))]
    for name, x, w in COLS: ax.text(x + w / 2, top - 2.6, name, ha='center', va='baseline', fontsize=FS_PTITLE, fontweight='bold')
    S1s = F['S1.summary']
    data = [f"Tree inventories\n({S1s['n_cities']} cities, {S1s['n_trees'] / 1e6:.2f} M trees)", 'CHM v1 and v2 tiles\n(1 m, Meta and WRI)',
            'Building footprints\n(Overture Maps)', 'Sentinel-2 NDVI and\nCopernicus DEM', 'Crown diameter and\nplanting year',
            f"Airborne LiDAR\n({F['S25.als']['summary']['n_sites_total']} sites)", 'Street-level imagery\n(Mapillary)', '10 m canopy height\n(ETH, 2020)',
            'Name lists\n(TaiCOL, YList, WFO, GBIF)', 'Orthophotos\n(IGN, NAIP, GSI, NLSC)']
    n_main = 4
    var = ['Inventory height,\nDBH and species', 'CHM window maximum\n(5 × 5 pixels)', 'Acquisition month\nand leaf-off season', 'Building flags\nand H/W',
           'Tree density\n(15 m and 50 m)', 'Terrain and\nsun incidence', 'NDVI phenology\n(r and A)']
    ana = ['Detection rule\nand ablations', 'Detection and\nbackground rates', 'Reference checks\n(LiDAR, street view)', 'Crown diameter\nand tree height', 'Acquisition season\nand leaf habit',
           'Building shadow and\nanti-solar control', 'Genera and species', 'Composition of\nundetected trees', 'Transfer and\nlocal samples', 'Sensitivity and\nsecond implementation']
    out = ['City detection rates', 'Crown-size\ndetection functions', 'Genus and species\nreference tables', 'Undetected shares\nby source',
           'Local sample size', 'Image cases on\northophotos', 'Register of facts\nand open code']
    gap = 1.3
    HB = max(th(t)[1] for t in data + var + ana + out) + 2.2          # one box height for every step
    span = len(data) * HB + (len(data) - 1) * gap
    def column(items, x, w, fc, dashed_from=None):
        for t in items: assert th(t)[0] <= w - 1.6, (t, th(t)[0], w)
        g = (span - len(items) * HB) / (len(items) - 1); out_ = []
        for i, t in enumerate(items):
            out_.append(box(x, top + i * (HB + g), w, HB, t, fc, ls='-' if dashed_from is None or i < dashed_from else (0, (3, 2))))
        return out_
    DB = column(data, COLS[0][1], COLS[0][2], '#E8F1FA', dashed_from=n_main)
    VB = column(var, COLS[1][1], COLS[1][2], '#EAF5EA')
    AB = column(ana, COLS[2][1], COLS[2][2], '#FDF1E4')
    OB = column(out, COLS[3][1], COLS[3][2], '#F3EAF7')
    def bus(src, dst, xb, col='0.3'):
        ys = [b[1] + b[3] / 2 for b in src]; yd = [b[1] + b[3] / 2 for b in dst]; x0 = src[0][0] + src[0][2]; x1 = dst[0][0]
        ax.plot([xb, xb], [min(ys + yd), max(ys + yd)], color=col, lw=0.8)
        for y in ys: ax.plot([x0, xb], [y, y], color=col, lw=0.8)
        for y in yd: ax.annotate('', xy=(x1, y), xytext=(xb, y), arrowprops=dict(arrowstyle='-|>', color=col, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))
    bus(DB[:n_main], VB, (COLS[0][1] + COLS[0][2] + COLS[1][1]) / 2)
    bus(VB, AB, (COLS[1][1] + COLS[1][2] + COLS[2][1]) / 2)
    bus(AB, OB, (COLS[2][1] + COLS[2][2] + COLS[3][1]) / 2)
    lg = cv.legend([handle('0.3', ls='-', lw=0.8), patch_handle('#E8F1FA', ec='0.35', lw=0.6)], ['per-tree table of every city', 'reference data for some cities, joined by position'],
                   0, top + span + 7.0, ncol=2)
    for p_ in cv.fig.legends[-1].get_patches(): p_.set_linestyle((0, (3, 2)))
    for x, y, w, h, t in boxes:
        bb = _mt.Text.get_window_extent(t, r)
        assert bb.width / PT_PER_MM <= w - 1.0 and bb.height / PT_PER_MM <= h - 0.8, t.get_text()
    return top + span + 11.0, dict(data=data, variables=var, analyses=ana, outputs=out)


def fig0():
    """Fig. 1 (v31): (a) study framework (former Fig. S1); (b, c) 500 m x 300 m in Taipei (Zhongxiao East Road section 3): CHM v2 and the
    10 m product (2020) with the inventoried trees
    (v30: CHM v1 is compared with CHM v2 only in Fig. 2d; its counts stay checked against Fig0_values.json).
    Inputs (data_root/fig0): windows of the public tiles (CHM v1 132123122, CHM v2 1321231221, ETH 10 m N24E120) and the Overture Maps
    2026-09-23.1 building footprints of the block; trees and detection flags from the per-tree table (vlib.load)."""
    import rasterio, geopandas as gpd
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    from shapely import wkb as swkb
    X0, X1, Y0, Y1 = 303850, 304350, 2770420, 2770720
    V = vlib(); T = V.load('taipei'); T = T[T.x.between(X0, X1) & T.y.between(Y0, Y1)].copy()
    D0 = os.path.join(DATA_ROOT, 'fig0')
    grids = {}
    for key, fn, res in (('v1', 'v1_chm_fig0.tif', 1.0), ('v2', 'v2_chm_fig0.tif', 1.0), ('eth10', 'eth10_N24E120_fig0.tif', 10.0)):
        Wd, Hd = int((X1 - X0) / res), int((Y1 - Y0) / res); dst = np.zeros((Hd, Wd), np.float32)
        with rasterio.open(os.path.join(D0, fn)) as src:
            reproject(rasterio.band(src, 1), dst, dst_transform=from_origin(X0, Y1, res, res), dst_crs='EPSG:3826', resampling=Resampling.nearest)
        dst[dst >= (255 if key == 'eth10' else 251)] = np.nan
        grids[key] = dst
    B = pd.read_parquet(os.path.join(D0, 'overture_buildings_fig0.parquet'))
    B = gpd.GeoDataFrame(B[['id']], geometry=[swkb.loads(bytes(b)) for b in B.wkb], crs=4326).to_crs(3826)
    B = B[B.area >= 20].clip((X0, Y0, X1, Y1))
    raw = pd.read_csv(os.path.join(DATA_ROOT, 'trees_canyon.csv.gz'), usecols=['TWD97X', 'TWD97Y', 'sun_az'])
    raw = raw[raw.TWD97X.between(X0, X1) & raw.TWD97Y.between(Y0, Y1)]; saz = float(raw.sun_az.median())
    ii = ((Y1 - T.y) / 10).astype(int).clip(0, grids['eth10'].shape[0] - 1); jj = ((T.x - X0) / 10).astype(int).clip(0, grids['eth10'].shape[1] - 1)
    ev = grids['eth10'][ii.values, jj.values]
    miss = {'v1': T.miss1.values == 1, 'v2': T.miss2.values == 1, 'eth10': ~(ev >= 3)}
    NOD = int(np.isnan(ev).sum())
    F0 = json.load(open(os.path.join(ROOT, 'figures', 'Fig0_values.json')))
    assert len(T) == F0['n_trees'] and int(miss['v1'].sum()) == F0['omitted_v1'] and int(miss['v2'].sum()) == F0['omitted_v2']
    assert int(miss['eth10'].sum()) == F0['omitted_eth10'] and NOD == F0['nodata_eth10'] and int(T.shaded.sum()) == F0['n_sunward'], 'Fig 1 counts differ from v24'
    # (a) study framework on top; its height comes from a dry run on a scratch canvas
    tmp = Canvas(300.0); fw_bottom, FW = _draw_framework(tmp); plt.close(tmp.fig)
    gap = 2.6; pw = (W - gap) / 2; ph = pw * 0.6; y0 = fw_bottom + 10.0
    cv = Canvas(y0 + ph + 34.0)
    _draw_framework(cv); cv.label(0, 4.4, 'a', 'Study framework')
    cmap = plt.get_cmap(SEM['cmap_height']).copy(); cmap.set_bad('0.80')
    TIT = {'v2': 'CHM v2: {} of {} detected', 'eth10': '10 m product: {} of {} at ≥3 m'}
    for k, key in enumerate(('v2', 'eth10')):
        x0 = k * (pw + gap)
        ax = cv.ax(x0, y0, pw, ph, 'bc'[k]); cv.label(x0, y0 - 3.4, 'bc'[k], TIT[key].format(int((~miss[key]).sum()), len(T)))
        im = ax.imshow(grids[key], extent=(X0, X1, Y0, Y1), cmap=cmap, vmin=0, vmax=25, interpolation='nearest')
        B.boundary.plot(ax=ax, color='0.35', lw=0.35)
        m = miss[key]
        ax.scatter(T.x[~m], T.y[~m], s=8, facecolor='k', edgecolor='k', lw=0.4, zorder=3)
        ax.scatter(T.x[m], T.y[m], s=8, facecolor='w', edgecolor='k', lw=0.5, zorder=3)
        sw = T[T.shaded == 1]; ax.scatter(sw.x, sw.y, s=28, facecolor='none', edgecolor=C['sun'], lw=0.8, zorder=4)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_xticks([]); ax.set_yticks([]); boxed(ax); ax.set_xlabel(''); ax.set_ylabel('')
        if k == 0:
            ax.annotate('', xy=(X1 - 35, Y1 - 55), xytext=(X1 - 35 - 45 * np.sin(np.radians(saz)), Y1 - 55 - 45 * np.cos(np.radians(saz))),
                        arrowprops=dict(arrowstyle='->', color=C['sun'], lw=1.3))
    yl = y0 + ph + 5.0
    hd = [handle('k', 'o', ms=3.3, mew=0.4), handle('k', 'o', ms=3.3, mfc='w', mew=0.5), handle(C['sun'], 'o', ms=6.0, mfc='none', mec=C['sun'], mew=0.8),
          patch_handle('0.80', ec='none'), handle('0.35', ls='-', lw=0.6)]
    cv.legend(hd, ['canopy at the tree', 'no canopy at the tree', 'sun-side building flag', 'no height value', 'building outline'], 0, yl, ncol=2, columnspacing=1.2)
    # sun azimuth arrow and scale bar under the legend (left), colour bar under panel b
    ys = yl + 14.6
    dx, dy = 4.4 * np.sin(np.radians(saz)), -4.4 * np.cos(np.radians(saz))          # east and south components in mm (page y grows downward)
    cv.fig.add_artist(mpl.patches.FancyArrowPatch(posA=cv.mm(2.4 - dx / 2, ys - dy / 2), posB=cv.mm(2.4 + dx / 2, ys + dy / 2),
                                                  transform=cv.fig.transFigure, arrowstyle='->', mutation_scale=7, color=C['sun'], lw=1.2))
    tx = cv.text(5.8, ys, f'sun azimuth (March, 10:30), {saz:.0f}°', ha='left', va='center')
    cv.fig.canvas.draw(); x_end = (tx.get_window_extent(cv.fig.canvas.get_renderer()).x1 / cv.fig.dpi) / MM      # right end of the text (mm)
    sb = pw * 100 / (X1 - X0); xs = x_end + 4.0
    cv.fig.add_artist(Line2D([cv.mm(xs, 0)[0], cv.mm(xs + sb, 0)[0]], [cv.mm(0, ys)[1]] * 2, transform=cv.fig.transFigure, color='k', lw=1.5, solid_capstyle='butt'))
    cv.text(xs + sb + 1.5, ys, '100 m', ha='left', va='center')
    colorbar(cv, im, pw + gap + 2.0, yl + 0.8, pw - 4.0, 2.0, 'Canopy height (m)', ticks=[0, 5, 10, 15, 20, 25])
    save(cv, os.path.join(OUTF, 'Fig0'))
    dump('Fig0', dict(extent=[X0, X1, Y0, Y1], n_trees=int(len(T)), n_sunward=int(T.shaded.sum()), omitted_v1=int(miss['v1'].sum()), omitted_v2=int(miss['v2'].sum()),
                      omitted_eth10=int(miss['eth10'].sum()), nodata_eth10=NOD, sun_az=saz, n_buildings=int(len(B)), buildings='Overture Maps 2026-09-23.1, area >= 20 m2',
                      framework=FW))


# ================================================================================================ Fig 1 (v37): detection rule on a Taipei block and its ablation
def figDT():
    """Fig. 1 (v37). (a-c) A 500 m x 300 m Taipei block (TWD97 E 308200-308700, N 2770500-2770800, S33.example): (a) NLSC orthophoto,
    (b) CHM v2 window of the public tile with the Overture Maps 2026-11-18.0 building outlines, (c) 60 m x 40 m zoom on the CHM v2 pixels
    with the 5 x 5 pixel windows of the trees and the between-tree midpoint; markers: circle = inventoried tree, triangle = midpoint,
    black = window maximum >= 2 m, white = below. (d-f) ablation of the rule (S33.window, S33.threshold, S33.shift).
    Map panels are drawn in EPSG:3857 (the grid of CHM v2), points transformed from TWD97."""
    import rasterio, pyproj, geopandas as gpd
    from shapely import wkb as swkb
    import ortho_tiles as O
    EX = F['S33.example']; WN = F['S33.window']; TH = F['S33.threshold']; SH = F['S33.shift']
    BX0, BX1, BY0, BY1 = EX['box_twd97']; ZX0, ZX1, ZY0, ZY1 = EX['zoom_twd97']
    t2m = pyproj.Transformer.from_crs(3826, 3857, always_xy=True)
    def box3857(x0, x1, y0, y1):
        xs, ys = t2m.transform([x0, x1, x0, x1], [y0, y0, y1, y1]); return min(xs), max(xs), min(ys), max(ys)
    MX0, MX1, MY0, MY1 = box3857(BX0, BX1, BY0, BY1); ZM = box3857(ZX0, ZX1, ZY0, ZY1)
    lat = pyproj.Transformer.from_crs(3857, 4326, always_xy=True).transform((MX0 + MX1) / 2, (MY0 + MY1) / 2)[1]
    k = 1 / np.cos(np.radians(lat))                                   # Web Mercator metres per ground metre
    P = pd.read_csv(os.path.join(ROOT, 'outputs', 'fig1_example_points.csv'))
    P['X'], P['Y'] = t2m.transform(P.x.values, P.y.values)
    assert int((P.kind == 'tree').sum()) == EX['n_trees'] and int((P.kind.eq('tree') & P.detected).sum()) == EX['n_detected']
    assert int((P.kind == 'midpoint').sum()) == EX['n_midpoints'] and int((P.kind.eq('midpoint') & P.detected).sum()) == EX['n_midpoints_detected']
    D1 = os.path.join(DATA_ROOT, 'fig1_v37'); os.makedirs(os.path.join(D1, 'ortho'), exist_ok=True)
    with rasterio.open(os.path.join(D1, 'v2_chm_fig1.tif')) as src:
        chm = src.read(1).astype(float); chm[chm > 250] = np.nan; tf = src.transform
    cext = (tf.c, tf.c + tf.a * chm.shape[1], tf.f + tf.e * chm.shape[0], tf.f)
    rgb = O.window('nlsc', MX0, MY0, MX1, MY1, 18, cache=os.path.join(D1, 'ortho'))
    B = pd.read_parquet(os.path.join(DATA_ROOT, 'dl', 'overture_20261118', 'taipei.parquet'))
    B = gpd.GeoDataFrame(B[['id']], geometry=[swkb.loads(bytes(b)) for b in B.wkb], crs=4326)
    B = B.cx[121.4:121.7, 24.9:25.2].to_crs(3857); B = B[B.to_crs(3826).area >= 20].clip((MX0 - 60, MY0 - 60, MX1 + 60, MY1 + 60))
    cmap = plt.get_cmap(SEM['cmap_height']).copy(); cmap.set_bad('0.80')
    def pts(ax, ms):
        for kind, mk in (('tree', 'o'), ('midpoint', 'v')):
            for det, fc, ec in ((True, 'k', 'white'), (False, 'white', 'k')):
                q = P[P.kind.eq(kind) & (P.detected == det)]
                ax.plot(q.X, q.Y, ls='none', marker=mk, mfc=fc, mec=ec, mew=0.45, ms=ms * (1.15 if kind == 'midpoint' else 1.0), zorder=4)
    cv = Canvas(133.0)
    pw = 50.4; ph = pw * (MY1 - MY0) / (MX1 - MX0); zh = ph; zw = zh * (ZM[1] - ZM[0]) / (ZM[3] - ZM[2])
    y0 = 7.0; xs_ = [0.0, pw + 3.2, 2 * pw + 6.4]
    # (a) orthophoto
    ax = cv.ax(xs_[0], y0, pw, ph, 'a'); cv.label(xs_[0], y0 - 2.6, 'a', 'Orthophoto, inventory and midpoints')
    ax.imshow(rgb, extent=(MX0, MX1, MY0, MY1), interpolation='bilinear'); pts(ax, 2.6)
    # (b) CHM v2
    ax2 = cv.ax(xs_[1], y0, pw, ph, 'b'); cv.label(xs_[1], y0 - 2.6, 'b', 'CHM v2')
    im = ax2.imshow(chm, extent=cext, cmap=cmap, vmin=0, vmax=25, interpolation='nearest')
    B.boundary.plot(ax=ax2, color='0.35', lw=0.3); pts(ax2, 2.6)
    for a_ in (ax, ax2):
        a_.add_patch(Rectangle((ZM[0], ZM[2]), ZM[1] - ZM[0], ZM[3] - ZM[2], fill=False, ec=C['ref'], lw=0.9, zorder=5))
        a_.set_xlim(MX0, MX1); a_.set_ylim(MY0, MY1); a_.set_xticks([]); a_.set_yticks([]); boxed(a_); a_.set_aspect('equal'); a_.set_xlabel(''); a_.set_ylabel('')
    # (c) zoom with the 5 x 5 pixel windows
    ax3 = cv.ax(xs_[2], y0, zw, zh, 'c'); cv.label(xs_[2], y0 - 2.6, 'c', 'Windows of 5 × 5 pixels')
    ax3.imshow(chm, extent=cext, cmap=cmap, vmin=0, vmax=25, interpolation='nearest')
    B.boundary.plot(ax=ax3, color='0.35', lw=0.5)
    inv = ~tf
    Z = P[P.X.between(ZM[0], ZM[1]) & P.Y.between(ZM[2], ZM[3])]
    for r in Z.itertuples():
        cc, rr = inv * (r.X, r.Y); cc, rr = int(np.floor(cc)), int(np.floor(rr))
        x0_, y1_ = tf * (cc - 2, rr - 2); x1_, y0_ = tf * (cc + 3, rr + 3)
        ax3.add_patch(Rectangle((x0_, y0_), x1_ - x0_, y1_ - y0_, fill=False, ec='k', lw=0.6, ls='-' if r.kind == 'tree' else '--', zorder=3))
    for kind, mk in (('tree', 'o'), ('midpoint', 'v')):
        for det, fc, ec in ((True, 'k', 'white'), (False, 'white', 'k')):
            q = Z[Z.kind.eq(kind) & (Z.detected == det)]
            ax3.plot(q.X, q.Y, ls='none', marker=mk, mfc=fc, mec=ec, mew=0.6, ms=4.6 if kind == 'tree' else 5.2, zorder=4)
    ax3.set_xlim(ZM[0], ZM[1]); ax3.set_ylim(ZM[2], ZM[3]); ax3.set_xticks([]); ax3.set_yticks([]); boxed(ax3); ax3.set_aspect('equal'); ax3.set_xlabel(''); ax3.set_ylabel('')
    # scale bars (ground metres) under (a) and (c), colour bar under (b), marker legend
    yl = y0 + ph + 3.0
    for x_mm, panel_w, span, ground in ((xs_[0], pw, MX1 - MX0, 100), (xs_[2], zw, ZM[1] - ZM[0], 10)):
        sb = panel_w * ground * k / span
        cv.fig.add_artist(Line2D([cv.mm(x_mm, 0)[0], cv.mm(x_mm + sb, 0)[0]], [cv.mm(0, yl + 1.2)[1]] * 2, transform=cv.fig.transFigure, color='k', lw=1.5, solid_capstyle='butt'))
        cv.text(x_mm + sb + 1.2, yl + 1.2, f'{ground} m', ha='left', va='center')
    colorbar(cv, im, xs_[1] + 2.0, yl + 0.4, pw - 4.0, 1.8, 'Canopy height (m)', ticks=[0, 5, 10, 15, 20, 25])
    hd = [handle('k', 'o', ms=3.4, mfc='k', mec='white', mew=0.45), handle('k', 'o', ms=3.4, mfc='white', mec='k', mew=0.45),
          handle('k', 'v', ms=3.9, mfc='k', mec='white', mew=0.45), handle('k', 'v', ms=3.9, mfc='white', mec='k', mew=0.45),
          handle('k', ls='-', lw=0.6), handle('k', ls='--', lw=0.6), handle('0.35', ls='-', lw=0.6)]
    cv.legend(hd, ['inventoried tree, window maximum ≥2 m', 'inventoried tree, window maximum <2 m', 'between-tree midpoint, ≥2 m', 'between-tree midpoint, <2 m',
                   'window of a tree', 'window of a midpoint', 'building outline'], 0, yl + 12.0, ncol=3, columnspacing=1.2, handlelength=1.6)
    # ---- (d) window width
    y1 = yl + 33.0; h2 = 36.0
    ws = WN['summary']; px = np.array(ws['px'])
    ax = cv.ax(12.0, y1, 40.0, h2, 'd'); cv.label(0, y1 - 3.4, 'd', 'Window width')
    ax.axvline(5, color=C['ref'], ls=':', lw=0.8, zorder=0)
    for key, fill in (('tree', C['v2']), ('gap', 'white')):
        ax.fill_between(px, ws[key]['q25'], ws[key]['q75'], color=C['v2'], alpha=0.14, lw=0, zorder=1)
        ax.plot(px, ws[key]['median'], ls='-', marker=MK['v2'], color=C['v2'], mfc=fill, mec=C['v2'], ms=3.6, zorder=3)
    ax.plot(px, np.array(ws['sep']['median']) / 100, ls='-', color='k', lw=1.1, zorder=4)
    ax.set_xticks([1, 5, 9, 13, 17]); ax.set_xlim(0, 18); ax.set_ylim(0, 1); pct_axis(ax)
    ax.set_xlabel('Window width (pixels)'); ax.set_ylabel('Share or difference (%)')
    # ---- (e) height threshold against airborne LiDAR
    ts = TH['summary']; hh = np.array(ts['h']); pr = TH['per_run']
    ax = cv.ax(66.0, y1, 36.0, h2, 'e'); cv.label(56.0, y1 - 3.4, 'e', 'Height threshold')
    ax.axvline(2, color=C['ref'], ls=':', lw=0.8, zorder=0)
    for r in pr:
        ax.plot(hh, pr[r]['j'], color='0.72', lw=0.6, zorder=1)
    ax.plot(hh, ts['j_median'], ls='-', marker=MK['als'], color=C['ref'], ms=3.4, lw=1.1, zorder=3)
    ax.plot([2.0], [np.median([pr[r]['pt2']['j'] for r in pr])], ls='none', marker=MK['als'], mfc='white', mec=C['ref'], ms=3.8, mew=0.9, zorder=4)
    ax.set_xticks(hh); ax.set_xlim(0.6, 5.4); ax.set_ylim(0, 0.8); pct_axis(ax, 'y', (0, 0.2, 0.4, 0.6, 0.8))
    ax.set_xlabel('CHM v2 threshold (m)'); ax.set_ylabel('ALS-confirmed minus\nunconfirmed (points)')
    # ---- (f) window position
    off = SH['offsets_px']; G = np.array(SH['median_grid'])
    ax = cv.ax(113.0, y1, h2 - 2.0, h2 - 2.0, 'f'); cv.label(104.5, y1 - 3.4, 'f', 'Window shift')
    vlo, vhi = np.floor(G.min() * 20) / 20, np.ceil(G.max() * 20) / 20
    im2 = ax.imshow(G, cmap=CMAP_DET, vmin=vlo, vmax=vhi, origin='upper', extent=(off[0] - 1, off[-1] + 1, off[-1] + 1, off[0] - 1), interpolation='nearest')
    ax.plot(0, 0, ls='none', marker='+', color='k', ms=7, mew=1.0)
    ax.set_xticks(off[::2]); ax.set_yticks(off[::2]); ax.set_xlabel('Shift east (pixels)'); ax.set_ylabel('Shift south (pixels)'); boxed(ax)
    tk = np.arange(np.ceil(vlo * 10) / 10, vhi + 1e-9, 0.1)
    colorbar(cv, im2, 113.0 + h2 - 2.0 + 2.0, y1, 2.0, h2 - 2.0, 'Trees ≥8 m detected (%)', ticks=tk, ticklabels=[f'{t * 100:.0f}' for t in tk], orientation='vertical')
    hd = [handle(C['v2'], MK['v2'], ms=3.6), handle(C['v2'], MK['v2'], ms=3.6, mfc='white', mec=C['v2']), handle('k', ls='-', lw=1.1), patch_handle(C['v2'], ec='none'),
          handle(C['ref'], MK['als'], ms=3.4, lw=1.1, ls='-'), handle(C['ref'], MK['als'], ms=3.8, mfc='white', mec=C['ref']), handle('0.72', ls='-', lw=0.6),
          handle(C['ref'], ls=':', lw=0.8)]
    hd[3].set_alpha(0.14)
    cv.legend(hd, ['inventoried trees', 'between-tree midpoints', 'trees minus midpoints', 'interquartile range of cities',
                   f"median of {ts['n_runs']} ALS surveys, 5 × 5 window", 'median, single pixel at 2 m', 'ALS survey', 'rule of the analysis'],
              0, y1 + h2 + 10.5, ncol=3, columnspacing=1.2, handlelength=1.6)
    save(cv, os.path.join(OUTF, 'FigDT'))
    dump('FigDT', dict(box_twd97=EX['box_twd97'], zoom_twd97=EX['zoom_twd97'], box_3857=[MX0, MX1, MY0, MY1], n_buildings=int(len(B)),
                       buildings='Overture Maps 2026-11-18.0, area >= 20 m2', ortho='NLSC PHOTO2 zoom 18 (OGDL-Taiwan-1.0)',
                       points=dict(trees=EX['n_trees'], detected=EX['n_detected'], midpoints=EX['n_midpoints'], midpoints_detected=EX['n_midpoints_detected']),
                       window=dict(px=ws['px'], tree_median=ws['tree']['median'], gap_median=ws['gap']['median'], sep_median=ws['sep']['median']),
                       threshold=dict(h=ts['h'], j_median=ts['j_median']), shift_median=SH['median_grid']))


def figGA():
    """Graphical abstract (v37): the study framework that was Fig. 1a, drawn alone."""
    tmp = Canvas(300.0); fw_bottom, FW = _draw_framework(tmp); plt.close(tmp.fig)
    cv = Canvas(fw_bottom + 3.0); _draw_framework(cv)
    save(cv, os.path.join(OUTF, 'GraphicalAbstract'))
    dump('GraphicalAbstract', dict(framework=FW))


if __name__ == '__main__':
    for f in (sys.argv[1:] or ['fig0', 'fig1', 'figSP', 'figAL', 'figCX', 'figCN', 'figCM', 'fig8']):
        globals()[f]()
