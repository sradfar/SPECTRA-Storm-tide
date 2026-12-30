"""Figure 6: per-gauge error against NOAA observations after observation-informed correction."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import *

G = lambda x, _: f'{x:g}'
ROWS = [  # (col, title, label, vmin, vmax, cmap, ticks)
    [('rmse_adcirc_corrected_m', 'ADCIRC [best config]\nAll-time storm-tide RMSE', 'RMSE (m)', 0.10, 0.30, plt.cm.RdYlBu_r, np.arange(0.1, 0.3001, 0.025)),
     ('rmse_top5pct_adcirc_corrected_m', 'ADCIRC [best config]\nTop-5% peak storm-tide RMSE', 'Peak RMSE (m)', 0.10, 0.30, plt.cm.RdYlBu_r, np.arange(0.1, 0.3001, 0.025))],
    [('rmse_spectra_frozen_context_m', 'SPECTRA [best config]\nAll-time storm-tide RMSE', 'RMSE (m)', 0.10, 0.30, plt.cm.RdYlBu_r, np.arange(0.1, 0.3001, 0.025)),
     ('rmse_top5pct_spectra_frozen_context_m', 'SPECTRA [best config]\nTop-5% peak storm-tide RMSE', 'Peak RMSE (m)', 0.10, 0.30, plt.cm.RdYlBu_r, np.arange(0.1, 0.3001, 0.025))],
    [('improvement_rmse_pct', 'All-time RMSE: SPECTRA vs ADCIRC', 'RMSE improvement (%)', -30, 30, plt.cm.RdBu, np.arange(-30, 31, 10)),
     ('improvement_peak_rmse_pct', 'Peak RMSE: SPECTRA vs ADCIRC', 'Peak RMSE improvement (%)', -30, 30, plt.cm.RdBu, np.arange(-30, 31, 10))],
]


def draw(out, fs, gap=0.15, vgap=0.06, save=True):
    df = pd.read_csv(DATA / 'fig06_per_gauge_error_vs_noaa.csv')
    m, mr = 0.03, gap
    w = (PAGE_W - m - mr - gap) / 2
    h = w / MAP_ASPECT
    H = 3 * h + 2 * vgap + 2 * m
    fig = plt.figure(figsize=(PAGE_W, H)); scale = w / ORIG_MAP_W
    maps = []
    for r, row in enumerate(ROWS):
        for c, (col, ttl, lab, lo, hi, cmap, ticks) in enumerate(row):
            ax = map_axis(fig, [(m + c * (w + gap)) / PAGE_W, (H - m - (r + 1) * h - r * vgap) / H,
                                w / PAGE_W, h / H], scale)
            sc = gauges(ax, df, col, lo, hi, cmap, scale)
            cb = inset_cbar(fig, ax, sc, ttl, lab, fs, ticks=ticks, fmt=G)
            maps.append((ax, sc, cb))
    bad = (map_overlaps(fig, maps), tick_collisions(fig, [cb for *_, cb in maps]))
    if save:
        fig.savefig(OUT / out, dpi=DPI)
    plt.close(fig)
    return bad

