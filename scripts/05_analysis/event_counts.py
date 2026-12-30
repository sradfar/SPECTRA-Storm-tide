"""
event_counts.py
===============
How extreme events are distributed across
the training, validation and test partitions. CPU only; reads the ADCIRC
storm-tide targets in the training HDF5 files. Nothing is overwritten.

Events follow the Section 2.1 definition (gap and duration constants taken from
spectra/events.py): per gauge, hourly series, threshold =
gauge-specific 95th percentile, exceedances clustered when <= 24 h apart,
clusters shorter than 3 h dropped. The threshold is computed once per
partition (all its seasons pooled), as for the upper-5% metrics reported for
that partition.
Hourly series = horizons 1-6 of each 6-h origin (every hour once), placed on a
gap-free hourly axis so declustering uses true time; each season is treated
separately.

Output: outputs/event_counts/event_counts.csv  (+ printed table)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import h5py

import spectra.events as ev       # Section 2.1 event constants
from spectra import paths

DL = paths.OUTPUT_DIR
OUT = DL / 'event_counts'
STRIDE = 6
GCMS = ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']
YR = lambda a, b: list(range(a, b + 1))
NCEP_SPLITS = [('train', YR(1979, 2005)), ('val', YR(2006, 2010)), ('test', YR(2011, 2014))]
PAST_SPLITS = [('train', YR(1979, 2000)), ('val', YR(2001, 2007)), ('test', YR(2008, 2014))]
FUT_SPLITS = [('train', YR(1979, 2008)), ('val', YR(2009, 2014)), ('test', YR(2070, 2099))]


def load(h5_path):
    with h5py.File(h5_path, 'r') as f:
        origin = f['origin_utc_h'][...].astype(np.int64)
        season = f['season'][...].astype(int)
        tgt = f['target'][...].astype(np.float64)              # [N, 12, G]
        offs = None
        for k in ('horizon_offsets_h', 'forecast_offsets_h'):
            if k in f.attrs:
                offs = np.asarray(f.attrs[k]); break
            if k in f:
                offs = f[k][...]; break
    offs = np.arange(1, 13) if offs is None else np.asarray(offs, dtype=np.int64)
    if tgt.shape[1] != 12:
        raise ValueError(f'{h5_path}: target shape {tgt.shape}')
    return origin, season, tgt, offs


def season_series(origin, tgt, offs, mask):
    """Gap-free hourly storm-tide series [L, G] for the origins in `mask`."""
    hsel = np.where(offs - offs.min() < STRIDE)[0]
    hours = (origin[mask][:, None] + offs[None, hsel]).ravel()
    wl = tgt[mask][:, hsel, :].reshape(-1, tgt.shape[2])
    hours, first = np.unique(hours, return_index=True)
    axis = np.arange(hours.min(), hours.max() + 1)
    out = np.full((len(axis), wl.shape[1]), np.nan)
    out[hours - hours.min()] = wl[first]
    return out


def count(origin, season, tgt, offs, years):
    sel = [s for s in years if np.any(season == s)]
    series = [season_series(origin, tgt, offs, season == s) for s in sel]
    if not series:
        return None
    G = tgt.shape[2]
    allv = np.concatenate(series, axis=0)
    thr = np.nanquantile(allv, 0.95, axis=0)                    # partition-specific, per gauge
    per_gauge = np.zeros(G, int)
    for x in series:
        for g in range(G):
            per_gauge[g] += len(events_above(x[:, g], thr[g]))
    return dict(n_seasons=len(sel), total=int(per_gauge.sum()),
                median_per_gauge=float(np.median(per_gauge)), min_per_gauge=int(per_gauge.min()),
                max_per_gauge=int(per_gauge.max()),
                per_gauge_per_season=float(np.median(per_gauge) / len(sel)))


def events_above(series, thr):
    """Section 2.1 clustering (24-h gap, >=3-h duration) with a given threshold.
    Mirrors ev.extract_events, which derives the threshold from the series."""
    finite = np.isfinite(series)
    idx = np.where(finite & (series > thr))[0]
    if len(idx) == 0:
        return []
    clusters, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > ev.MIN_EVENT_GAP_H:
            clusters.append(cur); cur = [b]
        else:
            cur.append(b)
    clusters.append(cur)
    return [c for c in clusters if c[-1] - c[0] + 1 >= ev.MIN_EVENT_DURATION_H]


def main():
    OUT.mkdir(exist_ok=True)
    from spectra.config import paths_for
    jobs = [('NCEP', '-', DL / 'pact_dataset_ncep_hybrid.h5', None, NCEP_SPLITS)]
    for g in GCMS:
        p = paths_for(g)
        jobs.append((g, 'past_only', p['h5_hist_hybrid'], None, PAST_SPLITS))
        jobs.append((g, 'future_period', p['h5_hist_hybrid'], p['h5_future_hybrid'], FUT_SPLITS))
    rows, cache = [], {}
    for name, cfg, h5a, h5b, splits in jobs:
        for part, years in splits:
            h5 = h5b if (h5b is not None and part == 'test') else h5a
            if h5 not in cache:
                cache.clear()
                cache[h5] = load(h5)
            r = count(*cache[h5], years)
            if r is None:
                print(f'  {name} {cfg} {part}: no seasons found'); continue
            rows.append(dict(forcing=name, configuration=cfg, partition=part,
                             years=f'{years[0]}-{years[-1]}', **r))
            print(f'{name:6s} {cfg:13s} {part:5s} {years[0]}-{years[-1]}  seasons={r["n_seasons"]:2d}  '
                  f'events={r["total"]:6d}  per gauge median={r["median_per_gauge"]:6.1f} '
                  f'(min {r["min_per_gauge"]}, max {r["max_per_gauge"]})  '
                  f'per gauge-season={r["per_gauge_per_season"]:.1f}', flush=True)
    with open(OUT / 'event_counts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'wrote {OUT / "event_counts.csv"}')


if __name__ == '__main__':
    main()
