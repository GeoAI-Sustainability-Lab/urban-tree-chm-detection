# -*- coding: utf-8 -*-
"""v25 figure layout kit.

Every figure is drawn on a canvas exactly as wide as the text column of the manuscript (161.7 mm), is placed in the PDF at that
size, and so has the same scale as every other figure: 7.5 pt in the file is 7.5 pt on the page. Panels are placed in millimetres
from the top-left corner. Each panel has its letter (9.5 pt bold) and its title (8.5 pt) on one line above the panel.

save() runs audit() before writing the files. The audit draws the figure, records every text that is actually drawn, and reports
  - text smaller than 7.5 pt,
  - text outside the canvas,
  - text overlapping other text,
  - text or a legend overlapping plotted data (lines, markers, error bars, bars, filled areas, images, hexagons, spines, leader lines),
  - text of one panel inside the plotting area of another panel, and panels overlapping each other.
Geometry is tested with shapely in display units (the figure is drawn at 72 dpi, so one unit = 1 pt).

Encodings used in every figure (Table S4):
  colour = meaning (fig_style.SEM); black = inventory, airborne LiDAR, local sample, models and reference lines;
           light grey with a dark edge = the baseline group (no flagged building, other acquisition months, none of the listed conditions)
  shape  = data source: CHM v2 circle, CHM v1 square, 10 m product triangle, airborne LiDAR diamond, local sample plus,
           model fitted on other cities x, inventory records that are not trees hexagon (vacant site or stump) and pentagon (vacant planting site),
           all inventoried trees a vertical tick
  fill   = filled for trees, detected or confirmed trees; open for non-tree locations (gap midpoints), undetected trees, trees without a height
           value; lower half filled for background-adjusted estimates
  line   = solid observed, dashed adjusted or alternative definition, dotted reference (one-to-one, 50 %, odds ratio 1, zero, analysis window),
           thin pale lines individual cities
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
from matplotlib.collections import PathCollection, LineCollection, PolyCollection, QuadMesh, PatchCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from shapely.geometry import Polygon, LineString, Point, box, MultiPoint
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import affinity

MM = 1 / 25.4
PT_PER_MM = 72 / 25.4
W = 161.7                       # canvas width (mm) = text column of the manuscript
FS_LETTER, FS_PTITLE, FS_LABEL, FS_TICK, FS_LEG, FS_ANN = 9.5, 8.5, 8.0, 7.5, 7.5, 7.5
MIN_FS = 7.5

C = dict(v1='#7a7a7a', v2='#D55E00', v1_pale='#d0d0d0', v2_pale='#f3c6a4', eth10='#000000', ref='#000000', base='#e3e3e3', edge='#333333',
         leafoff='#0072B2', dec='#E69F00', eve='#009E73', sun='#CC79A7', anti='#56B4E9', tree='#8C510A')
MK = dict(v2='o', v1='s', eth10='^', als='D', local='P', model='x', vacant='h', site='p', alltrees='|')


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_PTITLE, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEG, "legend.title_fontsize": FS_LEG, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.borderaxespad": 0.3, "legend.handletextpad": 0.4,
        "legend.borderpad": 0.25, "legend.labelspacing": 0.35, "legend.columnspacing": 1.0, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": None, "figure.dpi": 72, "lines.markeredgewidth": 0.8,
        "lines.linewidth": 1.1, "lines.markersize": 4.2, "hatch.linewidth": 0.5, "axes.titlepad": 3.0,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
    })


style()


class Canvas:
    """A figure 161.7 mm wide; every position is given in millimetres from the top-left corner."""

    def __init__(self, h):
        self.h = float(h)
        self.fig = plt.figure(figsize=(W * MM, self.h * MM), dpi=72)
        self.fig._kit = self
        self.panels = []

    def ax(self, x, y, w, h, name='', **kw):
        a = self.fig.add_axes([x / W, 1 - (y + h) / self.h, w / W, h / self.h], **kw)
        a._kit_name = name or f'#{len(self.panels) + 1}'
        a._kit_panel = True
        self.panels.append(a)
        return a

    def cax(self, x, y, w, h, parent=None, name='cbar'):
        """Colour bar or inset axes (not a panel of its own)."""
        a = self.fig.add_axes([x / W, 1 - (y + h) / self.h, w / W, h / self.h])
        a._kit_name = name; a._kit_panel = False; a._kit_parent = parent
        return a

    def mm(self, x, y):
        return x / W, 1 - y / self.h

    def label(self, x, y, letter, title=''):
        """Panel letter at (x, y) mm (left end of its baseline); the title follows on the same baseline."""
        f = self.fig
        t1 = f.text(x / W, 1 - y / self.h, letter, fontsize=FS_LETTER, fontweight='bold', ha='left', va='baseline', gid=f'panel:{letter}:{x:.2f}:{y:.2f}')
        t2 = None
        if title:
            r = f.canvas.get_renderer()
            wl = t1.get_window_extent(r).width / PT_PER_MM
            t2 = f.text((x + wl + 1.4) / W, 1 - y / self.h, title, fontsize=FS_PTITLE, ha='left', va='baseline', gid=f'panel:{letter}:{x:.2f}:{y:.2f}')
        return t1, t2

    def text(self, x, y, s, **kw):
        kw.setdefault('fontsize', FS_ANN)
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)

    def legend(self, handles, labels, x, y, ncol=1, loc='upper left', **kw):
        """Figure-level legend anchored at (x, y) mm."""
        kw.setdefault('fontsize', FS_LEG)
        lg = self.fig.legend(handles, labels, loc=loc, bbox_to_anchor=(x / W, 1 - y / self.h), ncol=ncol, frameon=False, borderaxespad=0, **kw)
        return lg


def handle(color='k', marker=None, ls='none', ms=4.2, mfc=None, mec=None, lw=1.1, fillstyle=None, **kw):
    d = dict(color=color, marker=marker, ls=ls, ms=ms, lw=lw, mew=kw.pop('mew', 0.8))
    if mfc is not None: d['mfc'] = mfc
    if mec is not None: d['mec'] = mec
    if fillstyle is not None: d['fillstyle'] = fillstyle
    d.update(kw)
    return Line2D([], [], **d)


def patch_handle(fc, ec='#333333', hatch=None, lw=0.4):
    from matplotlib.patches import Rectangle
    return Rectangle((0, 0), 1, 1, fc=fc, ec=ec, lw=lw, hatch=hatch)


def half(ax, x, y, color, marker='o', ms=4.2, mew=0.8, **kw):
    """Background-adjusted estimate: lower half filled, white upper half."""
    return ax.plot(x, y, ls='none', marker=marker, ms=ms, mew=mew, color=color, mec=color, mfc=color, mfcalt='white', fillstyle='bottom', **kw)


# ================================================================================================================ geometry
def _text_poly(t, bb, r):
    """Polygon of a drawn text in display units (rotated rectangle for rotated text)."""
    rot = t.get_rotation() % 360
    if abs(rot) < 0.01 or abs(rot - 360) < 0.01:
        return box(bb.x0, bb.y0, bb.x1, bb.y1)
    tmp = mtext.Text(0, 0, t.get_text(), fontproperties=t.get_fontproperties(), linespacing=t.get_linespacing())
    tmp.set_figure(t.figure)
    b0 = tmp.get_window_extent(r)
    w, h = b0.width, b0.height
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    p = box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return affinity.rotate(p, rot, origin=(cx, cy))


def _runs(xy):
    ok = np.isfinite(xy).all(axis=1)
    runs, cur = [], []
    for i, f in enumerate(ok):
        if f: cur.append(xy[i])
        elif cur: runs.append(np.array(cur)); cur = []
    if cur: runs.append(np.array(cur))
    return runs


def _clip(geom, art, ax):
    if ax is None or not art.get_clip_on():
        return geom
    bb = ax.bbox
    return geom.intersection(box(bb.x0 - 0.5, bb.y0 - 0.5, bb.x1 + 0.5, bb.y1 + 0.5))


def _paths_polys(paths, tr, offsets=None, otr=None):
    out = []
    if offsets is not None and len(offsets) and otr is not None:
        D = otr.transform(np.asarray(offsets, float))
        n = len(paths)
        for i, d in enumerate(D):
            if not np.isfinite(d).all(): continue
            p = paths[i % n]
            for poly in p.to_polygons(tr if tr is not None else None):
                if len(poly) >= 3:
                    out.append(Polygon(poly + d).buffer(0))
    else:
        for p in paths:
            for poly in p.to_polygons(tr):
                if len(poly) >= 3:
                    out.append(Polygon(poly).buffer(0))
    return out


def _has_offsets(col):
    off = col.get_offsets()
    return off is not None and len(off) and not np.allclose(off, 0)


def data_geoms(ax, renderer):
    """Display-space geometries of everything plotted in ax (tagged by kind)."""
    G = []
    for ln in ax.lines:
        if not ln.get_visible() or ln.get_gid() == 'decor':
            continue
        x, y = ln.get_xdata(orig=False), ln.get_ydata(orig=False)
        if len(x) == 0:
            continue
        try:
            xy = ln.get_transform().transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
        except Exception:
            continue
        if ln.get_linestyle() not in ('None', 'none', '', ' ') and ln.get_linewidth() > 0:
            for run in _runs(xy):
                g = LineString(run) if len(run) > 1 else Point(run[0])
                G.append(('line', _clip(g.buffer(max(ln.get_linewidth() / 2, 0.3)), ln, ax), ln))
        mk = ln.get_marker()
        if mk not in (None, 'None', 'none', '', ' ') and ln.get_markersize() > 0:
            rr = ln.get_markersize() / 2 + ln.get_markeredgewidth() / 2
            pts = xy[np.isfinite(xy).all(axis=1)]
            if mk in ('|', '_'):
                for px, py in pts:
                    seg = LineString([(px, py - rr), (px, py + rr)]) if mk == '|' else LineString([(px - rr, py), (px + rr, py)])
                    G.append(('marker', _clip(seg.buffer(ln.get_markeredgewidth() / 2 + 0.2), ln, ax), ln))
            else:
                for px, py in pts:
                    G.append(('marker', _clip(Point(px, py).buffer(rr, 8), ln, ax), ln))
    for col in ax.collections:
        if not col.get_visible() or col.get_gid() == 'decor':
            continue
        if isinstance(col, PathCollection):
            off = col.get_offsets()
            if off is None or not len(off):
                continue
            D = col.get_offset_transform().transform(np.asarray(off, float))
            sz = np.asarray(col.get_sizes(), float)
            if not len(sz): sz = np.array([36.0])
            sz = np.resize(sz, len(D))
            lw = np.resize(np.asarray(col.get_linewidths(), float) if len(col.get_linewidths()) else np.array([0.0]), len(D))
            for (px, py), s, l in zip(D, sz, lw):
                if np.isfinite([px, py]).all():
                    G.append(('marker', _clip(Point(px, py).buffer(math.sqrt(s) / 2 + l / 2, 8), col, ax), col))
        elif isinstance(col, LineCollection):
            tr = col.get_transform()
            lws = col.get_linewidths() if len(col.get_linewidths()) else [1.0]
            for i, seg in enumerate(col.get_segments()):
                seg = np.asarray(seg, float)
                if len(seg) < 2: continue
                xy = tr.transform(seg)
                for run in _runs(xy):
                    if len(run) > 1:
                        G.append(('line', _clip(LineString(run).buffer(max(lws[i % len(lws)] / 2, 0.3)), col, ax), col))
        elif isinstance(col, QuadMesh):
            try:
                crd = col.get_coordinates().reshape(-1, 2)
                xy = col.get_transform().transform(crd)
                G.append(('area', _clip(MultiPoint(xy).envelope, col, ax), col))
            except Exception:
                pass
        else:   # PolyCollection, PatchCollection, fill_between, hexbin, bar-like collections
            fc = col.get_facecolor(); ec = col.get_edgecolor()
            filled = len(fc) and np.max(np.asarray(fc)[:, 3]) > 0
            try:
                if _has_offsets(col):
                    polys = _paths_polys(col.get_paths(), col.get_transform(), col.get_offsets(), col.get_offset_transform())
                else:
                    polys = _paths_polys(col.get_paths(), col.get_transform())
            except Exception:
                polys = []
            for p in polys:
                if p.is_empty: continue
                g = p if filled else p.boundary.buffer(0.4)
                G.append(('area', _clip(g, col, ax), col))
    for p in ax.patches:
        if not p.get_visible() or p.get_gid() == 'decor':
            continue
        try:
            polys = p.get_path().to_polygons(p.get_transform())
        except Exception:
            continue
        fill = p.get_fill() and p.get_facecolor()[3] > 0
        for poly in polys:
            if len(poly) < 3: continue
            pg = Polygon(poly).buffer(0)
            g = pg if fill else pg.boundary.buffer(max(p.get_linewidth() / 2, 0.3))
            G.append(('area', _clip(g, p, ax), p))
    for im in ax.images:
        if im.get_visible() and im.get_gid() != 'decor':
            bb = im.get_window_extent(renderer)
            G.append(('area', _clip(box(bb.x0, bb.y0, bb.x1, bb.y1), im, ax), im))
    for name, sp in ax.spines.items():
        if not sp.get_visible() or sp.get_linewidth() <= 0:
            continue
        try:
            path = sp.get_path().transformed(sp.get_transform())
            v = path.vertices
            if len(v) > 1:
                G.append(('spine', LineString(v).buffer(max(sp.get_linewidth() / 2, 0.3)), sp))
        except Exception:
            pass
    return [(k, g, a) for k, g, a in G if g is not None and not g.is_empty]


def _arrow_geoms(texts):
    out = []
    for t in texts:
        ap = getattr(t, 'arrow_patch', None)
        if ap is not None and ap.get_visible():
            try:
                v = ap.get_path().vertices
                if len(v) > 1:
                    out.append(('leader', LineString(v).buffer(0.35), t))
            except Exception:
                pass
    return out


# ================================================================================================================ audit
def _drawn_texts(fig):
    rec = []
    orig = mtext.Text.draw

    def draw(self, renderer):
        orig(self, renderer)
        try:
            if self.get_visible() and self.get_text().strip() and self.get_alpha() != 0:
                rec.append((self, mtext.Text.get_window_extent(self, renderer)))   # text only (an Annotation's own extent includes its arrow)
        except Exception:
            pass
    mtext.Text.draw = draw
    try:
        fig.canvas.draw()
    finally:
        mtext.Text.draw = orig
    seen, out = set(), []
    for t, bb in rec:
        if id(t) in seen: continue
        seen.add(id(t)); out.append((t, bb))
    return out


def _roles(fig):
    """Map id(text) -> (role, owner axes)."""
    R = {}
    for ax in fig.axes:
        for t in ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'):
            R[id(t)] = ('tick', ax)
        for t in (ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
            R[id(t)] = ('axlabel', ax)
        for t in (ax.title, ax._left_title, ax._right_title):
            R[id(t)] = ('title', ax)
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts() + [lg.get_title()]:
                R[id(t)] = ('legend', ax)
        for t in ax.texts:
            R[id(t)] = ('text', ax)
    for lg in fig.legends:
        for t in lg.get_texts() + [lg.get_title()]:
            R[id(t)] = ('figlegend', None)
    for t in fig.texts:
        R[id(t)] = ('figtext', None)
    return R


def audit(fig, min_area=0.8):
    fig.set_dpi(72)
    texts = _drawn_texts(fig)
    r = fig.canvas.get_renderer()
    roles = _roles(fig)
    Wp, Hp = fig.bbox.width, fig.bbox.height
    canvas = box(-0.6, -0.6, Wp + 0.6, Hp + 0.6)
    issues = []
    T = []
    for t, bb in texts:
        role, owner = roles.get(id(t), ('text', t.axes))
        poly = _text_poly(t, bb, r).buffer(-0.25)
        if poly.is_empty: continue
        T.append(dict(t=t, poly=poly, role=role, owner=owner, s=t.get_text().replace('\n', ' ')[:38]))
    import re as _re
    for d in T:
        if _re.search(r'(?<![A-Za-z0-9])-\d', d['t'].get_text()):
            issues.append(f"hyphen used as minus sign: '{d['s']}'")
    for d in T:
        fs = d['t'].get_fontsize()
        if fs < MIN_FS - 1e-6:
            issues.append(f"font {fs:.2f} pt: '{d['s']}'")
        if not canvas.contains(d['poly']):
            b = d['poly'].bounds
            issues.append(f"outside canvas: '{d['s']}' x {b[0] / PT_PER_MM:.1f}–{b[2] / PT_PER_MM:.1f} mm, y {(Hp - b[3]) / PT_PER_MM:.1f}–{(Hp - b[1]) / PT_PER_MM:.1f} mm")
    # text against text
    tree = STRtree([d['poly'] for d in T])
    for i, d in enumerate(T):
        for j in tree.query(d['poly']):
            j = int(j)
            if j <= i: continue
            e = T[j]
            if d['poly'].intersection(e['poly']).area > min_area:
                issues.append(f"text over text: '{d['s']}' / '{e['s']}'")
    # texts on the same line closer than 1.2 pt (they read as one word)
    for i, d in enumerate(T):
        if abs(d['t'].get_rotation() % 360) > 0.01: continue
        a = d['poly'].bounds
        for j in tree.query(d['poly'].buffer(1.5)):
            j = int(j)
            if j <= i: continue
            e = T[j]
            if abs(e['t'].get_rotation() % 360) > 0.01: continue
            b = e['poly'].bounds
            yo = min(a[3], b[3]) - max(a[1], b[1])
            if yo < 0.5 * min(a[3] - a[1], b[3] - b[1]): continue
            gap = max(b[0] - a[2], a[0] - b[2])
            if -0.1 < gap < 1.2:
                issues.append(f"texts too close ({gap / PT_PER_MM:.2f} mm): '{d['s']}' / '{e['s']}'")
    # a panel letter or title keeps >= 2 mm from any text on its line other than its own letter/title
    gid = lambda d: d['t'].get_gid() or ''
    for i, d in enumerate(T):
        if not gid(d).startswith('panel:'): continue
        a = d['poly'].bounds
        for j, e in enumerate(T):
            if j == i or gid(e) == gid(d) or (gid(e).startswith('panel:') and j < i): continue
            b = e['poly'].bounds
            if min(a[3], b[3]) - max(a[1], b[1]) <= 0: continue
            gap = max(b[0] - a[2], a[0] - b[2])
            if -0.1 < gap < 2.0 * PT_PER_MM:
                issues.append(f"panel title within 2 mm of another text ({gap / PT_PER_MM:.2f} mm): '{d['s']}' / '{e['s']}'")
    # data geometry of every axes + leader lines
    G = []
    for ax in fig.axes:
        if not ax.get_visible(): continue
        for k, g, a in data_geoms(ax, r):
            G.append((k, g, a, ax))
    for k, g, a in _arrow_geoms([d['t'] for d in T]):
        G.append((k, g, a, None))
    gtree = STRtree([g for _, g, _, _ in G]) if G else None
    def hits(poly, skip):
        out = []
        if gtree is None: return out
        for j in gtree.query(poly):
            k, g, a, ax = G[int(j)]
            if skip(k, a, ax): continue
            if poly.intersection(g).area > min_area:
                out.append((k, ax))
        return out
    for d in T:
        t, role, owner = d['t'], d['role'], d['owner']
        def skip(k, a, ax, t=t, role=role, owner=owner):
            if a is t: return True                                     # own leader line
            if role in ('tick', 'axlabel', 'title') and ax is owner: return True
            if t.get_gid() == 'cell' and ax is owner and k in ('area', 'spine'): return True
            if role in ('legend',) and ax is owner and k == 'spine': return False
            return False
        hs = hits(d['poly'], skip)
        if hs:
            k, ax = hs[0]
            issues.append(f"text over {k} of {getattr(ax, '_kit_name', 'fig') if ax is not None else 'leader'}: '{d['s']}'")
    # legend boxes against data
    legs = [(lg, ax) for ax in fig.axes for lg in ([ax.get_legend()] if ax.get_legend() else [])] + [(lg, None) for lg in fig.legends]
    for lg, own in legs:
        if not lg.get_visible(): continue
        bb = lg.get_window_extent(r)
        poly = box(bb.x0, bb.y0, bb.x1, bb.y1).buffer(-0.5)
        hs = hits(poly, lambda k, a, ax: k == 'spine' and ax is own)
        if hs:
            k, ax = hs[0]
            issues.append(f"legend over {k} of {getattr(ax, '_kit_name', '?') if ax is not None else 'leader'}: '{' / '.join(t.get_text() for t in lg.get_texts())[:50]}'")
        if not canvas.contains(poly):
            issues.append("legend outside canvas")
    # text inside the plotting area of another panel; panels overlapping
    P = [a for a in fig.axes if getattr(a, '_kit_panel', False) and a.get_visible()]
    pbox = {a: box(a.bbox.x0, a.bbox.y0, a.bbox.x1, a.bbox.y1) for a in P}
    for d in T:
        t, owner = d['t'], d['owner']
        if t.get_gid() == 'inside': continue
        for a in P:
            if owner is a or getattr(owner, '_kit_parent', None) is a: continue
            if d['poly'].intersection(pbox[a]).area > 1.0:
                issues.append(f"text inside panel {a._kit_name}: '{d['s']}'")
    for lg, own in legs:
        bb = lg.get_window_extent(r); poly = box(bb.x0, bb.y0, bb.x1, bb.y1).buffer(-0.5)
        for a in P:
            if own is a: continue
            if poly.intersection(pbox[a]).area > 1.0:
                issues.append(f"legend inside panel {a._kit_name}")
    for i, a in enumerate(P):
        for b in P[i + 1:]:
            if pbox[a].intersection(pbox[b]).area > 1.0:
                issues.append(f"panels overlap: {a._kit_name} / {b._kit_name}")
    seen, out = set(), []
    for s in issues:
        if s not in seen:
            seen.add(s); out.append(s)
    # extent of the drawn content
    allg = [d['poly'] for d in T] + [pbox[a] for a in P]
    ext = unary_union(allg).bounds if allg else (0, 0, Wp, Hp)
    return out, (ext[0] / PT_PER_MM, ext[2] / PT_PER_MM, (Hp - ext[3]) / PT_PER_MM, (Hp - ext[1]) / PT_PER_MM)


TOP_MM, BOTTOM_MM = 2.0, 1.5          # white margin kept above and below the drawing of every figure


def _rows_drawn(fig, dpi=250):
    """Whitespace (inches) above and below everything drawn on the figure, measured on a rendering."""
    import io
    from PIL import Image as _Im
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=dpi, facecolor='white'); buf.seek(0)
    a = np.asarray(_Im.open(buf).convert('L')); rows = np.where((a < 250).any(axis=1))[0]
    return rows.min() / dpi, (a.shape[0] - 1 - rows.max()) / dpi


def layout(fig):
    """Geometry of the figure in mm from the top-left corner of the canvas: every axes (frame and tight box with its tick labels and
    axis labels), every panel letter, and every text drawn on the figure itself (written next to the figure as <name>_layout.json)."""
    r = fig.canvas.get_renderer()
    Wf, Hf = fig.get_size_inches() / MM
    def mmbox(b, px=False):
        if px: b = b.transformed(fig.dpi_scale_trans.inverted())                 # display units -> inches
        else: b = b.transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        return [round(b.x0 / MM, 2), round(Hf - b.y1 / MM, 2), round(b.x1 / MM, 2), round(Hf - b.y0 / MM, 2)]
    A = []
    for a in fig.axes:
        if not a.get_visible(): continue
        frame = mmbox(a.get_position())
        try: tight = mmbox(a.get_tightbbox(r), px=True)
        except Exception: tight = frame
        A.append(dict(name=getattr(a, '_kit_name', ''), panel=bool(getattr(a, '_kit_panel', False)), frame=frame, tight=tight,
                      ylabel=a.get_ylabel(), xlabel=a.get_xlabel(), cbar=getattr(a, '_kit_name', '') == 'cbar'))
    L = []
    for t in fig.texts:
        if not t.get_visible() or not t.get_text(): continue
        g = t.get_gid() or ''
        bb = mmbox(t.get_window_extent(r), px=True)
        L.append(dict(text=t.get_text()[:40], panel_label=g.startswith('panel:'), box=bb, ha=t.get_ha(), va=t.get_va()))
    return dict(width_mm=round(Wf, 2), height_mm=round(Hf, 2), axes=A, texts=L)


def save(cv, path_noext, dpi=500):
    from matplotlib.transforms import Bbox
    import json as _json
    fig = cv.fig if isinstance(cv, Canvas) else cv
    issues, ext = audit(fig)
    try: _json.dump(layout(fig), open(f"{path_noext}_layout.json", 'w'), ensure_ascii=False, indent=1)
    except Exception as e: print('layout dump failed', e)
    win, hin = fig.get_size_inches()
    top_ws, bot_ws = _rows_drawn(fig)
    y0 = bot_ws - BOTTOM_MM * MM               # may be below 0: the canvas then grows by the missing margin
    y1 = hin - top_ws + TOP_MM * MM
    bb = Bbox([[0.0, y0], [win, y1]])
    fig.savefig(f"{path_noext}.pdf", dpi=dpi, bbox_inches=bb)
    fig.savefig(f"{path_noext}.png", dpi=dpi, bbox_inches=bb)
    plt.close(fig)
    name = path_noext.split('/')[-1]
    h = (y1 - y0) * 25.4
    msg = f"{name}: {W:.1f} x {h:.0f} mm, content x {ext[0]:.1f}–{ext[1]:.1f} mm, y {ext[2]:.1f}–{ext[3]:.1f} mm"
    if issues:
        print(f"!! {msg}: {len(issues)} layout issues")
        for s in issues[:80]:
            print("   ", s)
    else:
        print(f"ok {msg}: audit clean")
    return issues


# ================================================================================================================ label placement
def _candidates(px, py, w, h, rad):
    out = []
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
        k = 0.72 if (sx and sy) else 1.0
        cx = px + sx * (rad * k + w / 2) if sx else px
        cy = py + sy * (rad * k + h / 2) if sy else py
        out.append((cx, cy))
        if sx == 0:
            out += [(px - w / 3, cy), (px + w / 3, cy)]
        if sy == 0:
            out += [(cx, py - h / 2), (cx, py + h / 2)]
    return out


def place_labels(ax, xs, ys, labels, fs=FS_ANN, radii=(3.0, 5.5, 9, 13, 18, 25, 33), extra=(), keep_inside=True, leader_from=5.0, color='k',
                 order=None, linespacing=1.0, inside_pad=1.0, passes=3, grow_mm=(0, 0, 0, 0), fixed=None):
    """Put one label per point where it overlaps nothing already drawn (data of ax, every text of the figure, the other labels and
    their leader lines) and stays inside the axes. Candidates: 16 positions around the point at increasing distances (pt); a label
    farther than `leader_from` pt from its point gets a leader line. Greedy placement (densest points first) followed by `passes`
    rounds in which each label is placed again with all the others fixed.
    `fixed` = {label: (dx_mm, dy_mm, ha, va, leader)} puts that label's anchor at the given offset from its point (ha/va as in
    matplotlib); the other labels are then placed around it."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dg = data_geoms(ax, r)
    obst = [g for _, g, _ in dg]
    mk_pts = np.array([[g.centroid.x, g.centroid.y] for k, g, _ in dg if k == 'marker']) if any(k == 'marker' for k, _, _ in dg) else np.zeros((0, 2))
    for t, bb in _drawn_texts(fig):
        obst.append(box(bb.x0, bb.y0, bb.x1, bb.y1))
    obst += list(extra)
    obst_u = unary_union(obst) if obst else Polygon()
    bb = ax.bbox
    gl, gr, gb, gt = [g * PT_PER_MM for g in grow_mm]          # container grown beyond the axes (left, right, bottom, top), mm
    inside = box(bb.x0 + inside_pad - gl, bb.y0 + inside_pad - gb, bb.x1 - inside_pad + gr, bb.y1 - inside_pad + gt)
    mk_u = unary_union([g for k, g, _ in dg if k == 'marker']) if any(k == 'marker' for k, _, _ in dg) else Polygon()
    P = ax.transData.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
    n = len(labels)

    def ambiguous(i, pg, has_leader):
        # another marker nearer to the label than the label's own point reads as the wrong association
        if not len(mk_pts): return 0.0
        own_d = pg.distance(Point(P[i]))
        far = np.hypot(mk_pts[:, 0] - P[i][0], mk_pts[:, 1] - P[i][1]) > 1.0
        if not far.any(): return 0.0
        dmin = min(pg.distance(Point(q)) for q in mk_pts[far])
        if dmin < own_d - 0.5:
            return 12.0 if has_leader else 60.0
        if dmin < own_d + 2.5:
            return 6.0 if has_leader else 30.0
        return 0.0
    size = []
    for s_ in labels:
        tmp = mtext.Text(0, 0, s_, fontsize=fs, linespacing=linespacing); tmp.set_figure(fig)
        e = tmp.get_window_extent(r); size.append((e.width, e.height))
    if order is None:
        dens = [sum(1 for j in range(n) if j != i and np.hypot(*(P[i] - P[j])) < 30) for i in range(n)]
        order = sorted(range(n), key=lambda i: -dens[i])
    cand = {}; FIX = {}
    for i in range(n):
        if fixed and labels[i] in fixed:
            dx, dy, ha_, va_, lead = fixed[labels[i]]
            w, h = size[i]; px, py = P[i]
            axp, ayp = px + dx * PT_PER_MM, py + dy * PT_PER_MM
            cx = axp + {'left': w / 2, 'center': 0, 'right': -w / 2}[ha_]
            cy = ayp + {'bottom': h / 2, 'center': 0, 'top': -h / 2}[va_]
            pg = box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            ld = LineString([(px, py), (axp, ayp)]).difference(pg.buffer(2.0)).difference(Point(px, py).buffer(4.5)).buffer(0.4) if lead else None
            cand[i] = [(0.0, cx, cy, (1e3 if lead else 0.0), pg, ld)]; FIX[i] = (axp, ayp, ha_, va_, lead)
            continue
        w, h = size[i]; px, py = P[i]; own = Point(px, py).buffer(4.5); L = []
        for rad in radii:
            for cx, cy in _candidates(px, py, w, h, rad):
                pg = box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                base = pg.intersection(obst_u).area * 10
                if keep_inside and not inside.contains(pg):
                    base += 1e4 + pg.difference(inside).area * 10
                ld = None
                if rad > leader_from:
                    ld = LineString([(px, py), (cx, cy)]).difference(pg.buffer(2.0)).difference(own).buffer(0.4)
                    base += ld.intersection(obst_u).area * 3 + ld.intersection(mk_u).area * 25
                base += ambiguous(i, pg, rad > leader_from)
                base += rad * 0.04
                L.append((base, cx, cy, rad, pg, ld))
        L.sort(key=lambda t: t[0])
        cand[i] = L[:60]
    choice = {}

    def cost(i, k):
        base, cx, cy, rad, pg, ld = cand[i][k]
        c = base
        for j, kj in choice.items():
            if j == i: continue
            _, _, _, _, pj, lj = cand[j][kj]
            c += pg.intersection(pj).area * 30
            if lj is not None: c += pg.intersection(lj).area * 30
            if ld is not None: c += ld.intersection(pj).area * 30
            if ld is not None and lj is not None and ld.intersects(lj): c += 400
        return c
    for i in order:
        choice[i] = min(range(len(cand[i])), key=lambda k: cost(i, k))
    for _ in range(passes):
        changed = False
        for i in order:
            k = min(range(len(cand[i])), key=lambda k: cost(i, k))
            if k != choice[i] and cost(i, k) < cost(i, choice[i]) - 1e-9:
                choice[i] = k; changed = True
        if not changed: break
    out = []
    for i in range(n):
        base, cx, cy, rad, pg, ld = cand[i][choice[i]]
        ha_, va_ = 'center', 'center'
        if i in FIX:
            cx, cy, ha_, va_, lead = FIX[i]; rad = 1e3 if lead else 0.0
        xyt = ax.transData.inverted().transform((cx, cy))
        kw = dict(arrowprops=dict(arrowstyle='-', color='0.45', lw=0.45, shrinkA=0.0, shrinkB=2.2)) if rad > leader_from else {}
        if kw and i in FIX:        # a fixed label's leader starts at its anchor corner
            kw['arrowprops']['relpos'] = ({'left': 0.0, 'center': 0.5, 'right': 1.0}[ha_], {'bottom': 0.0, 'center': 0.5, 'top': 1.0}[va_])
        an = ax.annotate(labels[i], (xs[i], ys[i]), xytext=xyt, textcoords='data', ha=ha_, va=va_, fontsize=fs, color=color,
                         linespacing=linespacing, annotation_clip=False, **kw)
        out.append(an)
    return out


def end_labels(ax, xs, ys, labels, fs=FS_ANN, dx_pt=4.0, gap_pt=0.8, colors=None):
    """Direct labels at the right end of lines: each label starts dx_pt right of its point; labels are moved vertically
    (in order) just enough to keep gap_pt between them, with a short leader when a label had to move."""
    fig = ax.figure
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    P = ax.transData.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
    hs = []
    for s_ in labels:
        tmp = mtext.Text(0, 0, s_, fontsize=fs); tmp.set_figure(fig); hs.append(tmp.get_window_extent(r).height)
    idx = np.argsort(P[:, 1])
    y = P[idx, 1].copy(); h = np.array(hs)[idx]
    for _ in range(200):
        moved = False
        for k in range(1, len(y)):
            need = (h[k] + h[k - 1]) / 2 + gap_pt
            if y[k] - y[k - 1] < need:
                d = (need - (y[k] - y[k - 1])) / 2; y[k] += d; y[k - 1] -= d; moved = True
        if not moved: break
    out = []
    for k, i in enumerate(idx):
        tx, ty = P[i, 0] + dx_pt, y[k]
        xyt = ax.transData.inverted().transform((tx, ty))
        far = abs(ty - P[i, 1]) > 1.5
        kw = dict(arrowprops=dict(arrowstyle='-', color='0.45', lw=0.45, shrinkA=0.0, shrinkB=2.0)) if far else {}
        out.append(ax.annotate(labels[i], (xs[i], ys[i]), xytext=xyt, textcoords='data', ha='left', va='center', fontsize=fs,
                               color=(colors[i] if colors else 'k'), annotation_clip=False, **kw))
    return out


def corner_text(ax, s, fs=FS_ANN, order=('ul', 'ur', 'lr', 'll', 'uc', 'lc'), pad=0.025, **kw):
    """Put a note in the first corner of ax where it overlaps no plotted data and no text already drawn."""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    obst = [g for _, g, _ in data_geoms(ax, r) if _ != 'spine'] if False else [g for k, g, _ in data_geoms(ax, r) if k != 'spine']
    obst += [box(bb.x0, bb.y0, bb.x1, bb.y1) for t, bb in _drawn_texts(fig)]
    U = unary_union(obst) if obst else Polygon()
    pos = {'ul': (pad, 1 - pad, 'left', 'top'), 'ur': (1 - pad, 1 - pad, 'right', 'top'), 'lr': (1 - pad, pad, 'right', 'bottom'),
           'll': (pad, pad, 'left', 'bottom'), 'uc': (0.5, 1 - pad, 'center', 'top'), 'lc': (0.5, pad, 'center', 'bottom')}
    best = None
    for o in order:
        x, y, ha, va = pos[o]
        t = ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, **kw)
        bb = mtext.Text.get_window_extent(t, r); a = box(bb.x0, bb.y0, bb.x1, bb.y1).buffer(1.0).intersection(U).area
        if best is None or a < best[0]:
            if best is not None: best[1].remove()
            best = (a, t)
        else:
            t.remove()
        if a == 0: break
    return best[1]
