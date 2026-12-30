"""Figures 3 and 4: per-gauge RMSE maps against ADCIRC."""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import *

CMAP = plt.cm.RdYlBu_r
TICKS = np.arange(0, 0.1001, 0.02)


def display(cfg):
    name, years = cfg.rsplit(' ', 1)
    return f'{name} ({years})'


def draw(csv, order, out, fs, gap, hdr_fs=None, save=True):
    df = pd.read_csv(DATA / csv)
    m = 0.03                                   # outer margin, in
    mr = gap + 0.04                            # right margin = colorbar-title overhang
    w = (PAGE_W - m - mr - 3 * gap) / 4        # map width, in (same gap everywhere)
    h = w / MAP_ASPECT
    hdr_fs = hdr_fs or fs['title'] + 1.5
    hh = hdr_fs / 72 * 1.9                     # header band height, in
    nrow = int(np.ceil(len(order) / 2))
    vgap = 0.10
    H = nrow * (hh + h) + (nrow - 1) * vgap + 2 * m + 0.10
    fig = plt.figure(figsize=(PAGE_W, H))
    scale = w / ORIG_MAP_W
    maps = []
    for k, cfg in enumerate(order):
        r, c = divmod(k, 2)
        x0 = m + c * 2 * (w + gap)
        ytop = H - m - r * (hh + h + vgap)
        d = df[df['configuration'] == cfg]
        name = display(cfg)
        # header + grey rule, as in the published composite
        fig.text((x0 + w + gap / 2) / PAGE_W, (ytop - hh * 0.42) / H, name,
                 ha='center', va='center', fontsize=hdr_fs)
        yl = (ytop - hh * 0.92) / H
        fig.add_artist(plt.Line2D([x0 / PAGE_W, (x0 + 2 * w + gap) / PAGE_W], [yl, yl],
                                  transform=fig.transFigure, color='#999999', lw=0.5))
        for j, (col, ttl, lab) in enumerate([('rmse_all_m', 'All-time storm-tide RMSE', 'RMSE (m)'),
                                             ('rmse_top5pct_m', 'Top-5% peak storm-tide RMSE', 'Peak RMSE (m)')]):
            xa = x0 + j * (w + gap)
            ax = map_axis(fig, [xa / PAGE_W, (ytop - hh - h) / H, w / PAGE_W, h / H], scale)
            sc = gauges(ax, d, col, 0, 0.10, CMAP, scale)
            cb = inset_cbar(fig, ax, sc, f'{name}\n{ttl}', lab, fs, ticks=TICKS)
            maps.append((ax, sc, cb))
    bad = map_overlaps(fig, maps) + tick_collisions(fig, [cb for _, _, cb in maps])
    if save:
        fig.savefig(OUT / out, dpi=DPI)
    plt.close(fig)
    return bad


HIST = ['NCEP reanalysis 2011-2014'] + [f'{g} historical 2008-2014' for g in
                                        ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']]
FUT = [f'{g} future 2070-2099' for g in ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']]

