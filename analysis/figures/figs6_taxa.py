# -*- coding: utf-8 -*-
"""v26 figures on detection by taxon: FigTX (main text, genera) and FigTC (supplement, representative trees with street-level photos).
Values come from outputs/verified_facts.json (S27.*) and photos/taxa.csv; each figure writes <figdir>/<name>_values.json.
usage: python3 code/figs6_taxa.py [figTX figTC]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f6base import *          # noqa

PARTS = ['size', 'season', 'shadow', 'form']
PCOL = dict(size=C['tree'], season=C['leafoff'], shadow=C['sun'], form='white')
PHATCH = dict(form='/////')
PLAB = dict(city='city: other trees of the same cities', size='height class', season='deciduous tree in a leaf-off image',
            shadow='sun-side building flag', form='remaining difference')


def part_bar(ax, y, parts, h=0.62, **kw):
    """Stacked horizontal bar: positive parts to the right of 0, negative parts to the left, in the order of PARTS."""
    lp, ln = 0.0, 0.0
    for k in PARTS:
        v = parts[k]
        if abs(v) < 1e-9: continue
        left = lp if v > 0 else ln + v
        ax.barh(y, abs(v), left=left, height=h, color=PCOL[k], edgecolor=C['tree'] if k == 'form' else C['edge'], lw=0.3,
                hatch=PHATCH.get(k), zorder=3, **kw)
        if v > 0: lp += v
        else: ln += v


# ================================================================================================ Fig 6: detection by genus
def figTX():
    G = F['S27.genus']; S = F['S27.summary']; CR = F['S27.crown']
    rows = sorted([t for t in S['form_sign_multi'] if G[t]['n'] >= 10000], key=lambda t: -G[t]['O'])
    n = len(rows); RH = 3.2; y0 = 9.0; hh = RH * n
    cv = Canvas(y0 + hh + 12.0)
    # (a) detection rate by genus
    ax = cv.ax(23.0, y0, 40.0, hh, 'a'); cv.label(0, 4.6, 'a', 'Detection by genus')
    vals = {}
    for i, t in enumerate(rows):
        v = G[t]; pcs = sorted((c, r['det']) for c, r in v['per_city'].items() if r['n'] >= 200)
        ax.axhline(i, color='0.92', lw=0.35, zorder=0, gid='decor')
        ax.plot([d for _, d in pcs], [i] * len(pcs), ls='none', marker=MK['v2'], ms=2.4, mew=0, color=C['v2_pale'], zorder=2)
        ax.plot([v['E'][1]], [i], ls='none', marker=MK['alltrees'], ms=5.0, mew=1.2, color=C['v2'], zorder=3)
        ax.plot([v['O']], [i], ls='none', marker=MK['v2'], ms=3.6, color=C['v2'], zorder=4)
        vals[t] = dict(n=v['n'], O=v['O'], E1=v['E'][1], cities={c: d for c, d in pcs}, comp=v['comp'], rel=v['O'] - v['E'][1])
    ax.set_yticks(range(n)); ax.set_yticklabels(rows, fontstyle='italic'); ax.tick_params(axis='y', length=0, pad=1.2)
    ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(0, 1.0); pct_axis(ax, 'x'); ax.set_xlabel('CHM v2 detection rate (%)')
    ax.spines['left'].set_visible(False)
    # (b) within-city difference split into size, season, shadow and form
    ax = cv.ax(67.0, y0, 32.0, hh, 'b'); cv.label(63.8, 4.6, 'b', 'Difference within cities')
    for i, t in enumerate(rows):
        ax.axhline(i, color='0.92', lw=0.35, zorder=0, gid='decor')
        part_bar(ax, i, G[t]['comp'])
    ax.axvline(0, color=C['ref'], ls=':', lw=0.8, zorder=1)
    ax.set_yticks([]); ax.set_ylim(n - 0.5, -0.5); ax.spines['left'].set_visible(False)
    ax.set_xlim(-0.36, 0.36); ax.set_xticks([-0.3, -0.15, 0, 0.15, 0.3]); ax.set_xticklabels(['−30', '−15', '0', '15', '30'])
    ax.set_xlabel('Percentage points')
    # (d) remaining difference with height classes and with crown classes (14 cities with inventory crown diameters)
    CG = CR['genus']; cg = sorted(t for t, r in CG.items() if r['n'] >= 1000)
    xs = np.array([CG[t]['form_height'] for t in cg]); ys = np.array([CG[t]['form_crown'] for t in cg])
    ax = cv.ax(116.5, 66.5, 43.0, 43.0, 'd'); cv.label(104.2, 62.4, 'd', 'Remaining difference')
    lim = (-0.40, 0.32)
    ax.plot(lim, lim, ls=':', color=C['ref'], lw=0.8, zorder=1); ax.axhline(0, ls=':', color=C['ref'], lw=0.8, zorder=1); ax.axvline(0, ls=':', color=C['ref'], lw=0.8, zorder=1)
    ax.plot(xs, ys, ls='none', marker=MK['v2'], ms=3.0, color=C['tree'], mew=0.5, mec='white', zorder=3)
    ax.set_xlim(*lim); ax.set_ylim(*lim); tk = [-0.4, -0.2, 0, 0.2]
    ax.set_xticks(tk); ax.set_xticklabels(['−40', '−20', '0', '20']); ax.set_yticks(tk); ax.set_yticklabels(['−40', '−20', '0', '20'])
    ax.set_xlabel('Height classes (points)'); ax.set_ylabel('Crown-diameter classes (points)')
    LAB = ['Washingtonia', 'Ginkgo', 'Pyrus', 'Gleditsia', 'Crataegus', 'Pinus']
    li = [cg.index(t) for t in LAB if t in cg]
    for an in place_labels(ax, xs[li], ys[li], [cg[i] for i in li], fixed={'Washingtonia': (-0.2, 17.5, 'left', 'bottom', True), 'Ginkgo': (-1.8, 3.6, 'right', 'bottom', True)}): an.set_fontstyle('italic')
    # (c) shares of the between-taxon variance
    ax = cv.ax(104.2, y0, 55.3, 36.0, 'c'); cv.label(104.2, 4.6, 'c', 'Shares of the variance between taxa')
    def alt(sh):
        d = dict(sh['share']); d.update(sh['share_size_first']); return d
    GS, SS = S['genus_shares'], S['species_shares']
    SH = [(f"Genera ({GS['n_taxa']}): city first", GS['share']), (f"Genera ({GS['n_taxa']}): height class first", alt(GS)),
          (f"Species ({SS['n_taxa']}): city first", SS['share']), (f"Species ({SS['n_taxa']}): height class first", alt(SS))]
    for i, (lab, sh) in enumerate(SH):
        yy = i * 1.0
        ax.barh(yy, sh['city'], left=0, height=0.42, color=C['base'], edgecolor=C['edge'], lw=0.3, zorder=3)
        lp = sh['city']; ln = 0.0
        for k in PARTS:
            v = sh[k]
            if v > 0:
                ax.barh(yy, v, left=lp, height=0.42, color=PCOL[k], edgecolor=C['tree'] if k == 'form' else C['edge'], lw=0.3, hatch=PHATCH.get(k), zorder=3); lp += v
            elif v < 0:
                ax.barh(yy, -v, left=ln + v, height=0.42, color=PCOL[k], edgecolor=C['tree'] if k == 'form' else C['edge'], lw=0.3, hatch=PHATCH.get(k), zorder=3); ln += v
        ax.text(0, yy - 0.30, lab, ha='left', va='bottom', fontsize=FS_ANN)
    ax.set_ylim(len(SH) - 0.6, -0.95); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlim(0, 1.0); pct_axis(ax, 'x'); ax.set_xlabel('Share of the variance (%)')
    # legend
    hd = [handle(C['v2'], MK['v2'], ms=3.6), handle(C['v2_pale'], MK['v2'], ms=2.4, mew=0), handle(C['v2'], MK['alltrees'], ms=5.0, mew=1.2),
          patch_handle(C['base']), patch_handle(C['tree']), patch_handle(C['leafoff']), patch_handle(C['sun']), patch_handle('white', C['tree'], hatch='/////'),
          handle(C['tree'], MK['v2'], ms=3.0, mec='white', mew=0.5)]
    lb = ['genus, all cities (a)', 'genus, one city with ≥200 trees (a)', 'other trees of the same cities (a)', PLAB['city'] + ' (c)', PLAB['size'],
          PLAB['season'], PLAB['shadow'], PLAB['form'], 'genus, cities with crown data (d)']
    cv.legend(hd, lb, 104.2, 124.0, ncol=1, handlelength=1.4)
    save(cv, os.path.join(OUTF, 'FigTX'))
    dump('FigTX', dict(rows=rows, genera=vals, crown_scatter={t: [CG[t]['form_height'], CG[t]['form_crown']] for t in cg}, shares=dict(SH)))


# ================================================================================================ Fig S-taxa: representative trees with photos
def sciname(sp):
    """mathtext: genus and epithet italic, hybrid sign upright"""
    w = sp.split(' ')
    return ' '.join('×' if x in ('x', '×') else r'$\it{' + x + '}$' for x in w)


def figTC():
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
        """CHM v2 chip of at least 2 x half ground metres around the tree. The tiles are web-mercator, so a pixel covers
        res x cos(lat) ground metres; extent (ground metres, tree at 0, 0) and the 5 x 5 window are returned in ground metres."""
        X, Y = tr.transform(lon, lat)
        src = rasterio.open(f'{BASE}/{quadkey(lon, lat)}.tif', opener=FS.open); OPEN.append(src)      # kept open (closing an fsspec-backed dataset raises here)
        k = math.cos(math.radians(lat)); g = src.res[0] * k
        r, c = src.index(X, Y); n = int(math.ceil(half / g))
        a = src.read(1, window=Window(c - n, r - n, 2 * n + 1, 2 * n + 1), boundless=True, fill_value=255).astype(float)
        a[a > 250] = np.nan
        Xc, Yc = src.xy(r, c); ox, oy = (Xc - X) * k, (Yc - Y) * k        # centre of the tree's pixel relative to the tree
        e = (n + 0.5) * g
        return a, n, g, (X, Y), (ox - e, ox + e, oy - e, oy + e), (ox - 2.5 * g, oy - 2.5 * g, 5 * g)
    M = pd.read_csv(os.path.join(ROOT, 'photos', 'taxa.csv'), dtype={'image_id': str})
    LEFT = ['aesculus_par', 'eucalyptus_bog', 'platanus_bcn', 'tilia_ber', 'ficus_tpe']
    RIGHT = ['prunus_chc', 'washingtonia_la', 'gleditsia_ams', 'pyrus_vie', 'ginkgo_tyo']
    CROPY = dict(pyrus_vie=0.30, prunus_chc=0.40, tilia_ber=0.40, ficus_tpe=0.35, platanus_bcn=0.40, aesculus_par=0.45)   # vertical centre of the crop (0 top, 1 bottom)
    CITYN = dict(paris='Paris', bogota='Bogotá', barcelona='Barcelona', berlin='Berlin', taipei='Taipei', christchurch='Christchurch',
                 lacounty='Los Angeles County', amsterdam='Amsterdam', wien='Vienna', tokyo='Tokyo')
    PH = 27.0; PW = 46.5; CW = 27.0; GAP = 2.5; COLW = PW + GAP + CW; COLX = (0.0, W - COLW); pitch = 40.6; y0 = 12.0
    cv = Canvas(y0 + 5 * pitch + 6.0)
    cv.text(COLX[0], 3.6, 'Detected by CHM v2 (window maximum ≥2 m)', ha='left', va='baseline', fontsize=FS_PTITLE, fontweight='bold')
    cv.text(COLX[1], 3.6, 'Not detected by CHM v2', ha='left', va='baseline', fontsize=FS_PTITLE, fontweight='bold')
    cmap = plt.get_cmap(SEM['cmap_height']).copy(); cmap.set_bad('0.80')
    vals = {}; letters = iter('abcdefghij')
    for col, cases in enumerate((LEFT, RIGHT)):
        for i, case in enumerate(cases):
            r = M[M.case == case].iloc[0]; L = next(letters)
            x0 = COLX[col]; y = y0 + i * pitch
            cv.label(x0, y - 2.0, L, f"{sciname(r.species)}, {CITYN[r.city]}")
            im = PILImage.open(os.path.join(ROOT, 'photos', 'taxa', r.file)).convert('RGB'); w, h = im.size
            tw = min(w, int(round(h * PW / PH))); th = int(round(tw * PH / PW)); cy = CROPY.get(case, 0.40)
            top = int(min(max(cy * h - th / 2, 0), h - th)); left = (w - tw) // 2
            im = im.crop((left, top, left + tw, top + th))
            ax = cv.ax(x0, y, PW, PH, f'{case}photo'); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); boxed(ax)
            a, n, g, (X, Y), ext, (wx, wy, ws) = chip(r.lon, r.lat); mx = np.nanmax(a[n - 2:n + 3, n - 2:n + 3])
            assert abs(mx - r.v2_max5) < 0.5, (case, mx, r.v2_max5)
            ax = cv.ax(x0 + PW + GAP, y, CW, CW, f'{case}chip')
            imc = ax.imshow(a, cmap=cmap, vmin=0, vmax=25, extent=ext, interpolation='nearest')
            ax.scatter([0], [0], s=110, facecolor='none', edgecolor=C['ref'], lw=1.0, zorder=4); ax.add_patch(Rectangle((wx, wy), ws, ws, fill=False, ec='k', lw=0.7, zorder=4))
            cx_, cy_ = tr.transform(r.cam_lon, r.cam_lat); dx, dy = cx_ - X, cy_ - Y
            k = math.cos(math.radians(r.lat)); dx, dy = dx * k, dy * k          # web-mercator metres to ground metres
            ax.plot([dx], [dy], ls='none', marker='o', ms=2.6, color='k', mec='white', mew=0.5, zorder=5)
            ang = math.radians(90 - r.compass); L5 = 7.0
            ax.annotate('', xy=(dx + L5 * math.cos(ang), dy + L5 * math.sin(ang)), xytext=(dx, dy), arrowprops=dict(arrowstyle='-|>', color='k', lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=5)
            ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_xticks([]); ax.set_yticks([]); boxed(ax)
            cr = '' if pd.isna(r.crown_m) else f", crown {r.crown_m:.1f} m"
            cv.text(x0, y + PH + 1.0, f"tree {r.height_m:.1f} m{cr}; CHM v2 {mx:.0f} m (imagery {r.acq[:7]})\n"
                                      f"photo {r.captured[:7]}, {r.creator} (Mapillary), CC BY-SA 4.0", ha='left', va='top', linespacing=1.12)
            assert (mx >= 2) == (col == 0), (case, mx)
            vals[case] = dict(letter=L, species=r.species, city=r.city, tree_id=str(r.tree_id), height_m=float(r.height_m), crown_m=None if pd.isna(r.crown_m) else float(r.crown_m),
                              chm_v2_window_max=float(mx), chm_v1_window_max=float(r.v1_max5), chm_image=r.acq, photo=r.file, image_id=str(r.image_id), captured=r.captured,
                              creator=r.creator, camera_distance_m=float(r.dist_m), bearing_offset_deg=float(r.bearing_off), chip_pixel_ground_m=round(g, 3), chip_pixels=2 * n + 1)
    colorbar(cv, imc, W - COLW + PW + GAP, y0 + 5 * pitch - 2.4, CW, 1.6, 'CHM v2 height (m)', ticks=[0, 10, 20])
    save(cv, os.path.join(OUTF, 'FigTC'))
    dump('FigTC', vals)


if __name__ == '__main__':
    for f in (sys.argv[1:] or ['figTX', 'figTC']):
        globals()[f]()
