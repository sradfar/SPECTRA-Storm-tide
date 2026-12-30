"""Shared map helpers and style for the manuscript figures, drawn from data/figure_data/."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from shapely.geometry import Polygon as SPoly, box, Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'figure_data'      # figure-data CSVs shipped with the repository
OUT = ROOT / 'figures' / 'output'
OUT.mkdir(parents=True, exist_ok=True)
PAGE_W = 6.5            # in, \textwidth of the AGU template
DPI = 600

# reference geometry of a single map (marker size and colorbar placement scale with it)
ORIG_MAP_W = 13 * 0.47  # in: reference map width
ORIG_MARKER = 90        # pt^2
CBAR_RECT = [0.55, 0.10, 0.42, 0.028]
LAND_FACE, LAND_EDGE = '#f5f5f2', '#999999'

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'savefig.dpi': DPI, 'figure.facecolor': 'white',
                     'savefig.facecolor': 'white'})


def load_states():
    s = pd.read_csv(DATA / 'us_states_outline.csv')
    rings = [g[['lon', 'lat']].to_numpy() for _, g in s.groupby(['state', 'part'], sort=False)]
    land = unary_union([SPoly(r).buffer(0) for r in rings])
    lon0, lat0, lon1, lat1 = land.bounds
    pad = 0.4
    return rings, land, (lon0 - pad, lon1 + pad, lat0 - pad, lat1 + pad)


RINGS, LAND, EXTENT = load_states()
MAP_ASPECT = (EXTENT[1] - EXTENT[0]) / (EXTENT[3] - EXTENT[2])   # width / height, PlateCarree


def map_axis(fig, rect, scale):
    """rect in figure fraction; draws the state polygons like the original basemap."""
    ax = fig.add_axes(rect)
    ax.set_xlim(EXTENT[0], EXTENT[1]); ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect('equal', adjustable='box', anchor='C')
    ax.axis('off')
    for r in RINGS:
        ax.add_patch(Polygon(r, closed=True, facecolor=LAND_FACE, edgecolor=LAND_EDGE,
                             linewidth=0.5 * scale, zorder=1))
    return ax


def gauges(ax, df, col, vmin, vmax, cmap, scale):
    return ax.scatter(df['lon'], df['lat'], c=df[col], cmap=cmap, vmin=vmin, vmax=vmax,
                      s=ORIG_MARKER * scale ** 2, edgecolor='black',
                      linewidth=0.5 * scale, zorder=3)


def inset_cbar(fig, ax, sc, title, label, fs, ticks=None, fmt=None):
    """Colorbar inset in the lower-right of a map."""
    cax = ax.inset_axes(CBAR_RECT)
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.set_title(title, fontsize=fs['title'], pad=fs['title'] * 0.6)
    cb.set_label(label, fontsize=fs['label'], labelpad=1.5)
    cb.ax.tick_params(labelsize=fs['tick'], length=2, width=0.4, pad=1.5)
    if fmt:
        cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    cb.outline.set_edgecolor('#555555'); cb.outline.set_linewidth(0.4)
    return cb


# ----------------------------------------------------------- overlap checks
def _disp_poly_land(ax):
    """Land and gauge markers of a map axis, in display pixels (shapely)."""
    T = ax.transData
    polys = [SPoly(T.transform(r)).buffer(0) for r in RINGS]
    return unary_union(polys)


def _marker_disc(ax, sc):
    xy = ax.transData.transform(sc.get_offsets())
    r = np.sqrt(sc.get_sizes()[0]) / 2 * ax.figure.dpi / 72
    return unary_union([Point(p).buffer(r) for p in xy])


def text_boxes(cb, renderer):
    arts = [cb.ax.title, cb.ax.xaxis.label] + list(cb.ax.get_xticklabels())
    out = []
    for a in arts:
        if a.get_visible() and a.get_text():
            b = a.get_window_extent(renderer)
            out.append(box(b.x0, b.y0, b.x1, b.y1))
    b = cb.ax.get_window_extent(renderer)
    out.append(box(b.x0, b.y0, b.x1, b.y1))
    return out


def map_overlaps(fig, maps):
    """maps: list of (ax, scatter, colorbar). Returns overlap area (pixels^2) of any
    colorbar text with any land, any gauge marker, or the figure edge."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    obstacles = unary_union([_disp_poly_land(ax) for ax, _, _ in maps] +
                            [_marker_disc(ax, sc) for ax, sc, _ in maps])
    W, H = fig.bbox.width, fig.bbox.height
    frame = box(0, 0, W, H)
    tot = 0.0
    for _, _, cb in maps:
        for b in text_boxes(cb, r):
            tot += b.intersection(obstacles).area + b.difference(frame).area
    return tot


def tick_collisions(fig, cbs):
    """Overlap area between neighbouring tick labels of each colorbar."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tot = 0.0
    for cb in cbs:
        bs = [t.get_window_extent(r) for t in cb.ax.get_xticklabels() if t.get_text()]
        for a, b in zip(bs, bs[1:]):
            tot += max(0, a.x1 + 2 - b.x0) * a.height      # 2-px minimum gap
    return tot


def map_overlaps_split(fig, maps):
    """(overlap with gauge markers, overlap with land, outside figure) in px^2 at 100 dpi."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    land = unary_union([_disp_poly_land(ax) for ax, _, _ in maps])
    mk = unary_union([_marker_disc(ax, sc) for ax, sc, _ in maps])
    frame = box(0, 0, fig.bbox.width, fig.bbox.height)
    a = b = c = 0.0
    for _, _, cb in maps:
        for bb in text_boxes(cb, r):
            a += bb.intersection(mk).area; b += bb.intersection(land).area; c += bb.difference(frame).area
    return a, b, c
