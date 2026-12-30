"""Draw Figures 3-6 and Supporting Figures S1-S13 from data/figure_data/.

    python figures/make_figures.py

Writes PNGs to figures/output/, named after their data files, and prints a
text-overlap check for each figure (0 means no label touches data or another label).
Figure 2 is a schematic (figures/fig02_architecture.tex). Figure 1 panels A-B
show the ADCIRC mesh and bathymetry, and Figure S14 the event trajectories,
which need the full model outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import coherence  # noqa: E402
import correction_maps  # noqa: E402
import gauge_maps  # noqa: E402
import style  # noqa: E402


def overlap_report(fig, maps):
    a, b, c = style.map_overlaps_split(fig, maps)
    print(f"   overlap px2: markers {a:.0f}  land {b:.0f}  outside {c:.0f}")
    return a + b + c


gauge_maps.map_overlaps = overlap_report
correction_maps.map_overlaps = overlap_report

# Figures 3-4: per-gauge RMSE maps (font sizes in pt, gap between map columns)
MAP_FONTS = dict(title=3.5, label=3.5, tick=3.5)
for csv, order in [("fig03_per_gauge_rmse_historical.csv", gauge_maps.HIST),
                   ("fig04_per_gauge_rmse_future.csv", gauge_maps.FUT)]:
    out = csv.replace(".csv", ".png")
    print(out)
    print("   tick collisions", gauge_maps.draw(csv, order, out, MAP_FONTS, 0.12, hdr_fs=7.0))

# Figure 6: error against NOAA observations
print("fig06_per_gauge_error_vs_noaa.png")
print("   ", correction_maps.draw("fig06_per_gauge_error_vs_noaa.png", dict(title=6.0, label=6.0, tick=4.25)))

# Figure 5 and Figures S1-S13: spatial coherence (layout in inches / figure fractions)
FIG5_LAYOUT = {"g_hm": 0.16, "g_sc": 0.3, "g_sc2": 0.45, "gapw": 0.6, "g_cb": 0.08, "hdx": -0.08,
               "hdy": 1.02, "ldx": -0.25, "ldy": 1.02, "mdx": -0.16, "mleft": 0.12, "H": 10.2,
               "hspace": 0.55, "left": 0.04, "right": 0.965, "head": 0.06, "top": 0.92,
               "bottom": 0.06, "ytop": 1.32}
SI_LAYOUT = {"gA": 0.28, "gB": 0.3, "gcb": 0.06, "left": 0.065, "right": 0.93, "top": 0.9,
             "bottom": 0.08, "H": 7.8, "hspace": 0.42, "sup": 0.975}
print("fig05_spatial_coherence_MRI.png overlap",
      coherence.figure5("fig05_spatial_coherence_MRI.png", 1.1, FIG5_LAYOUT))
for csv, heading in coherence.SI:
    out = csv.replace(".csv", ".png")
    print(out, "overlap", coherence.si_figure(pd.read_csv(coherence.DATA / csv), heading, out, 1.4, SI_LAYOUT))
