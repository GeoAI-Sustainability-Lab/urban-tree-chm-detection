# -*- coding: utf-8 -*-
"""Fig. 9: Discussion image cases. Each panel is a 120 m x 84 m window (ground metres, north up) chosen by the rules of
verify/verify_27_cases.py (outputs/discussion_cases.json): a public orthophoto, the CHM v2 >= 2 m mask (pale vermilion fill and outline)
and every inventoried tree in the window (filled = detected by CHM v2, open = not detected). The CHM v1 window is archived as well.
usage: python3 code/figs6_cases.py [figCS | preview]
Writes figures_v27/FigCS.(png|pdf), FigCS_values.json; the orthophoto and CHM windows go to data_root/cases/ for the dataset archive."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verify'))
from f6base import *          # noqa
import ortho_tiles as O
import taxa

os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'
CASEDIR = os.path.join(DATA_ROOT, 'cases')
os.makedirs(CASEDIR, exist_ok=True)
HALF_W, HALF_H = 60.0, 42.0
BASE2 = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm'
BASE1 = 'https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm'
SRC = dict(lyon=('ign2020', 19), lacounty=('naip', None), tokyo=('gsi', 18), taipei=('nlsc', 19))      # v42: Lyon on BD ORTHO 2020
CITYN = dict(lyon='Lyon', lacounty='Los Angeles County', tokyo='Tokyo', taipei='Taipei')
SEL = json.load(open(os.path.join(ROOT, 'outputs', 'discussion_cases.json')))


def archived(case, c, box):
    """v42: the orthophoto and CHM windows archived by an earlier run for the same box (data_root/cases), or None."""
    js = os.path.join(CASEDIR, f'case{case}_{c}_ortho.json')
    if not os.path.exists(js):
        return None
    meta = json.load(open(js))
    if not np.allclose(meta['box_epsg3857'], box, rtol=0, atol=1e-6):
        return None
    import rasterio
    from PIL import Image as PILImage
    out = dict(img=np.asarray(PILImage.open(os.path.join(CASEDIR, f'case{case}_{c}_ortho.png')).convert('RGB')),
               src={k: v for k, v in meta.items() if k != 'box_epsg3857'})
    for ver in (1, 2):
        with rasterio.open(os.path.join(CASEDIR, f'case{case}_{c}_chm_v{ver}.tif')) as r:
            out[f'v{ver}'] = (r.read(1), r.transform, r.tags()['source'], r.crs)
    return out
V = vlib()


def quadkey(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
    q = ''
    for i in range(z, 0, -1):
        d = 0
        m = 1 << (i - 1)
        if x & m:
            d += 1
        if y & m:
            d += 2
        q += str(d)
    return q


_FS, _OPEN = None, []


def chm(lon, lat, X0, Y0, X1, Y1, ver):
    """CHM window (EPSG:3857) covering the box; returns array (nan = no data) and its window transform."""
    global _FS
    import rasterio, fsspec
    from rasterio.windows import from_bounds
    if _FS is None:
        _FS = fsspec.filesystem('https', client_kwargs={'trust_env': True})
    url = f"{BASE2}/{quadkey(lon, lat, 10)}.tif" if ver == 2 else f"{BASE1}/{quadkey(lon, lat, 9)}.tif"
    src = rasterio.open(url, opener=_FS.open)
    _OPEN.append(src)                                   # kept open (closing an fsspec-backed dataset raises here)
    w = from_bounds(X0, Y0, X1, Y1, src.transform).round_offsets().round_lengths()
    a = src.read(1, window=w, boundless=True, fill_value=255)
    tr = src.window_transform(w)
    return a, tr, url, src.crs


def window(case, rank=0):
    """Everything a panel needs for the rank-th window of a case."""
    S = SEL[case]
    c, t = S['city'], S['top'][rank]
    lon0, lat0 = t['lon'], t['lat']
    k = math.cos(math.radians(lat0))
    Xc, Yc = O.merc(lon0, lat0)
    X0, X1, Y0, Y1 = Xc - HALF_W / k, Xc + HALF_W / k, Yc - HALF_H / k, Yc + HALF_H / k
    svc, z = SRC[c]
    A0 = archived(case, c, (X0, Y0, X1, Y1)) if rank == 0 else None
    if A0 is not None:
        img, src_info = A0['img'], A0['src']
    elif svc == 'naip':
        img, used = O.naip_pc(X0, Y0, X1, Y1, 800, 560, year=2020, cache=CASEDIR)
        src_info = dict(service='naip_pc', attribution=O.NAIP_PC['attribution'], licence=O.NAIP_PC['licence'], items=used)
    else:
        img = O.window(svc, X0, Y0, X1, Y1, z, cache=CASEDIR)
        src_info = dict(service=svc, zoom=z, attribution=O.SERVICES[svc]['attribution'], licence=O.SERVICES[svc]['licence'],
                        **({'year': O.SERVICES[svc]['year']} if 'year' in O.SERVICES[svc] else {}))
    if A0 is not None:
        a2, t2, u2, crs = A0['v2']
        a1, t1, u1, _ = A0['v1']
    else:
        a2, t2, u2, crs = chm(lon0, lat0, X0, Y0, X1, Y1, 2)
        a1, t1, u1, _ = chm(lon0, lat0, X0, Y0, X1, Y1, 1)
    T = V.load(c)
    T = T.assign(X=R_ * np.radians(T.lon), Y=R_ * np.log(np.tan(np.pi / 4 + np.radians(T.lat) / 2)))
    T = T[T.X.between(X0, X1) & T.Y.between(Y0, Y1)].copy()
    A = pd.read_parquet(os.path.join(DATA_ROOT, 'species_trees.parquet'), filters=[('city', '==', c)])
    T = T.merge(A[['row', 'genus', 'spec', 'lh', 'lodec', 'crown_m', 'det', 'det1']], on='row', how='left')
    T['palm'] = T.genus.isin(taxa.PALM_GENERA)
    T['gx'], T['gy'] = (T.X - Xc) * k, (T.Y - Yc) * k
    sun_az = None
    if c == 'taipei':
        raw = pd.read_csv(os.path.join(DATA_ROOT, 'trees_canyon.csv.gz'), usecols=['TWD97X', 'TWD97Y', 'sun_az'])
        from pyproj import Transformer
        tx, ty = Transformer.from_crs(4326, 3826, always_xy=True).transform(lon0, lat0)
        sel = raw[raw.TWD97X.between(tx - 60, tx + 60) & raw.TWD97Y.between(ty - 42, ty + 42)]
        sun_az = float(sel.sun_az.median())
    return dict(case=case, city=c, rank=rank, sel=t, lon0=lon0, lat0=lat0, k=k, Xc=Xc, Yc=Yc, box=(X0, Y0, X1, Y1), img=img, src=src_info,
                v2=(a2, t2, u2), v1=(a1, t1, u1), crs=str(crs), trees=T, sun_az=sun_az, acq=T.acq.astype(str).str[:7].mode().iloc[0])


def ground(arr, tr, W):
    """Pixel-centre coordinates (ground metres from the window centre) of a CHM array."""
    h, w = arr.shape
    xs = (tr.c + (np.arange(w) + 0.5) * tr.a - W['Xc']) * W['k']
    ys = (tr.f + (np.arange(h) + 0.5) * tr.e - W['Yc']) * W['k']
    return xs, ys


def draw_panel(ax, W, crowns=False):
    ax.imshow(W['img'], extent=(-HALF_W, HALF_W, -HALF_H, HALF_H), interpolation='bilinear', zorder=0)
    a, tr, _ = W['v2']
    m = ((a >= 2) & (a <= 250)).astype(float)
    xs, ys = ground(a, tr, W)
    ax.contourf(xs, ys, m, levels=[0.5, 1.5], colors=[C['v2_pale']], alpha=0.38, zorder=1, antialiased=True)
    ax.contour(xs, ys, m, levels=[0.5], colors=[C['edge']], linewidths=2.0, alpha=0.75, zorder=2)
    ax.contour(xs, ys, m, levels=[0.5], colors=[C['v2_pale']], linewidths=1.1, zorder=2.1)
    T = W['trees']
    if crowns:
        for r in T[T.crown_m.notna()].itertuples():
            ax.add_patch(mpl.patches.Circle((r.gx, r.gy), r.crown_m / 2, fill=False, ec='white', lw=0.6, zorder=3))
    det = T.miss2 == 0
    ax.scatter(T.gx[det], T.gy[det], s=16, facecolor='k', edgecolor='white', lw=0.6, zorder=6)
    ax.scatter(T.gx[~det], T.gy[~det], s=16, facecolor='white', edgecolor='k', lw=0.8, zorder=6)
    ax.set_xlim(-HALF_W, HALF_W)
    ax.set_ylim(-HALF_H, HALF_H)
    ax.set_xticks([])
    ax.set_yticks([])
    boxed(ax)


def ring(ax, T, mask, color):
    ax.scatter(T.gx[mask], T.gy[mask], s=62, facecolor='none', edgecolor='white', lw=2.8, zorder=6.5)
    ax.scatter(T.gx[mask], T.gy[mask], s=62, facecolor='none', edgecolor=color, lw=1.5, zorder=7)


def preview(cases='abcd'):
    for case in cases:
        for rank in range(min(3, len(SEL[case]['top']))):
            W = window(case, rank)
            fig = plt.figure(figsize=(6, 4.2), dpi=110)
            ax = fig.add_axes([0, 0, 1, 1])
            draw_panel(ax, W, crowns=case in 'ab')
            T = W['trees']
            if case == 'b':
                ring(ax, T, T.palm, C['tree'])
            if case == 'c':
                ring(ax, T, T.lh == 'D', C['dec'])
                ring(ax, T, T.lh == 'E', C['eve'])
            if case == 'd':
                ring(ax, T, T.shaded == 1, C['sun'])
            fig.savefig(f'/tmp/case_{case}_{rank}.png')
            plt.close(fig)
            print(case, rank, W['city'], W['acq'], W['src'].get('dates', ''), len(T), flush=True)


def figCS():
    pw, gap = 78.85, 4.0
    ph = pw * HALF_H / HALF_W
    x0s = (0.0, pw + gap)
    y0s = (5.0, 5.0 + ph + 17.5)
    cv = Canvas(y0s[1] + ph + 27.0)
    vals = {}
    TIT = dict(a='Crown size, {}', b='Palms, {}', c='Leaf-off image, {}', d='Sun-side buildings, {}')
    for i, case in enumerate('abcd'):
        W = window(case, 0)
        x0, y0 = x0s[i % 2], y0s[i // 2]
        ax = cv.ax(x0, y0, pw, ph, f'case{case}')
        cv.label(x0, y0 - 2.0, case, TIT[case].format(CITYN[W['city']]) + f", image {W['acq']}")
        draw_panel(ax, W, crowns=case in 'ab')
        T = W['trees']
        S = W['sel']
        if case == 'a':
            g = pd.cut(T.crown_m, [0, 4, 8, 100], right=False)
            parts = []
            for lab, iv in (('crown <4 m', 0), ('4 to <8 m', 1), ('≥8 m', 2)):
                m = (g.cat.codes == iv) & (T.lodec == 0) & (T.shaded == 0)
                parts.append(f"{lab}, {int((T.miss2[m] == 0).sum())} of {int(m.sum())}")
            ref = SEL['a']['ref']
            line2 = f"Whole city: {ref['crown<4'] * 100:.0f}%, {ref['crown4-8'] * 100:.0f}% and {ref['crown>=8'] * 100:.0f}%"
        elif case == 'b':
            ring(ax, T, T.palm, C['tree'])
            ok = (T.height_m >= 12) & (T.lodec == 0) & (T.shaded == 0)
            parts = [f"palms ≥12 m, {int((T.miss2[ok & T.palm] == 0).sum())} of {int((ok & T.palm).sum())}",
                     f"other trees ≥12 m, {int((T.miss2[ok & ~T.palm] == 0).sum())} of {int((ok & ~T.palm).sum())}"]
            ref = SEL['b']['ref']
            line2 = f"Whole county: {ref['palm>=12'] * 100:.0f}% and {ref['other>=12'] * 100:.0f}%"
        elif case == 'c':
            ring(ax, T, T.lh == 'D', C['dec'])
            ring(ax, T, T.lh == 'E', C['eve'])
            ok = (T.height_m >= 8) & (~T.palm) & (T.shaded == 0)
            parts = [f"deciduous ≥8 m, {int((T.miss2[ok & (T.lh == 'D')] == 0).sum())} of {int((ok & (T.lh == 'D')).sum())}",
                     f"evergreen ≥8 m, {int((T.miss2[ok & (T.lh == 'E')] == 0).sum())} of {int((ok & (T.lh == 'E')).sum())}"]
            ref = SEL['c']['ref']
            line2 = f"Same image, whole city: {ref['deciduous>=8'] * 100:.0f}% and {ref['evergreen>=8'] * 100:.0f}%"
        else:
            ring(ax, T, T.shaded == 1, C['sun'])
            ok = T.height_m >= 8
            parts = [f"flagged ≥8 m, {int((T.miss2[ok & (T.shaded == 1)] == 0).sum())} of {int((ok & (T.shaded == 1)).sum())}",
                     f"not flagged ≥8 m, {int((T.miss2[ok & (T.shaded == 0)] == 0).sum())} of {int((ok & (T.shaded == 0)).sum())}"]
            ref = SEL['d']['ref']
            line2 = f"Whole city: {ref['sun-side>=8'] * 100:.0f}% and {ref['no flag>=8'] * 100:.0f}%"
            az = W['sun_az']
            ax.annotate('', xy=(HALF_W - 9 + 7 * math.sin(math.radians(az)), HALF_H - 9 + 7 * math.cos(math.radians(az))),
                        xytext=(HALF_W - 9 - 7 * math.sin(math.radians(az)), HALF_H - 9 - 7 * math.cos(math.radians(az))),
                        arrowprops=dict(arrowstyle='->', color=C['sun'], lw=1.6, mutation_scale=9), zorder=8)
        cv.text(x0, y0 + ph + 1.4, 'Detected: ' + '; '.join(parts), ha='left', va='top')
        cv.text(x0, y0 + ph + 4.7, line2, ha='left', va='top')
        # scale bar under the panel, right-aligned
        sb = pw * 20 / (2 * HALF_W)
        xr = x0 + pw
        cv.fig.add_artist(Line2D([cv.mm(xr - sb, 0)[0], cv.mm(xr, 0)[0]], [cv.mm(0, y0 + ph + 5.9)[1]] * 2, transform=cv.fig.transFigure,
                                 color='k', lw=1.4, solid_capstyle='butt'))
        cv.text(xr - sb - 1.2, y0 + ph + 5.9, '20 m', ha='right', va='center')
        vals[case] = dict(city=W['city'], rank=0, centre=[W['lon0'], W['lat0']], box_epsg3857=[float(v) for v in W['box']], chm_image=W['acq'],
                          n_trees=int(len(T)), counts=parts, city_reference=line2, selection=S, orthophoto=W['src'],
                          chm_v2=W['v2'][2], chm_v1=W['v1'][2], sun_azimuth=W['sun_az'])
        # archive the windows used
        import rasterio
        for ver in (1, 2):
            a, tr, u = W[f'v{ver}']
            with rasterio.open(os.path.join(CASEDIR, f'case{case}_{W["city"]}_chm_v{ver}.tif'), 'w', driver='GTiff', width=a.shape[1], height=a.shape[0],
                               count=1, dtype=a.dtype, crs=W['crs'], transform=tr, compress='deflate') as dst:
                dst.write(a, 1)
                dst.update_tags(source=u)
        from PIL import Image as PILImage
        PILImage.fromarray(W['img']).save(os.path.join(CASEDIR, f'case{case}_{W["city"]}_ortho.png'))
        json.dump(dict(box_epsg3857=[float(v) for v in W['box']], **W['src']),
                  open(os.path.join(CASEDIR, f'case{case}_{W["city"]}_ortho.json'), 'w'), indent=1)
    yl = y0s[1] + ph + 12.5
    hd = [patch_handle(C['v2_pale'], ec=C['edge'], lw=0.9),
          handle('k', 'o', ms=3.6, mec='k', mew=0.5), handle('k', 'o', ms=3.6, mfc='w', mew=0.8),
          handle('0.55', 'o', ms=6.5, mfc='none', mec='0.55', mew=0.6),
          handle(C['tree'], 'o', ms=6.5, mfc='none', mec=C['tree'], mew=1.2), handle(C['dec'], 'o', ms=6.5, mfc='none', mec=C['dec'], mew=1.2),
          handle(C['eve'], 'o', ms=6.5, mfc='none', mec=C['eve'], mew=1.2), handle(C['sun'], 'o', ms=6.5, mfc='none', mec=C['sun'], mew=1.2),
          handle(C['sun'], r'$\rightarrow$', ms=9, mec=C['sun'], mew=0.4)]
    LB = ['CHM v2 ≥2 m', 'detected by CHM v2', 'not detected', 'recorded crown (white circle)', 'palm', 'deciduous', 'evergreen',
          'sun-side building flag', 'sun azimuth at the acquisition (10:30)']
    cv.legend(hd[:6], LB[:6], 0, yl, ncol=2, columnspacing=1.4)          # under the left column of panels
    cv.legend(hd[6:], LB[6:], x0s[1], yl, ncol=1)                        # under the right column of panels
    save(cv, os.path.join(OUTF, 'FigCS'))
    dump('FigCS', vals)


R_ = 6378137.0

if __name__ == '__main__':
    a = sys.argv[1:] or ['figCS']
    if a[0] == 'preview':
        preview(*(a[1:] or ['abcd']))
    else:
        for f in a:
            globals()[f]()
