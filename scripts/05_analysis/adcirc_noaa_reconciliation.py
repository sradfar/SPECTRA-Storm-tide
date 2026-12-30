"""
adcirc_noaa_reconciliation.py
=============================
Reconcile the two ADCIRC-vs-NOAA evaluations
    Section 2.1 / Fig 1C : event peaks, all historical cold seasons
    Table 5 (raw ADCIRC) : every hour, 2011-2014
CPU only. No SPECTRA model involved. Nothing existing is overwritten.

PART A  Table 5, exactly as computed (observation_dataset_ncep.npz, eval split =
        2011-2014 windows, definitions of output_mapping):
          - reproduce RMSE / peak RMSE / d
          - same samples, "peak" = top 5% of OBSERVED level (high water only)
            instead of top 5% of |observed| (which also includes low water)
PART B  Hourly series 2011-2014 seasons (each hour once; horizons 1-6 of each
        6-h origin), NOAA referenced to monthly MSL as in both scripts:
          - per-gauge mean bias ADCIRC - NOAA (datum check)
          - error split: tide term  T_adcirc - (tide_noaa - offset)
                         surge term S_adcirc - surge_noaa
PART C  Section 2.1 event procedure (functions imported unchanged from
        spectra/events.py) on proper hourly series:
          - all seasons in the HDF5 (published number)
          - 2011-2014 seasons only (Table 5 period)

Output: outputs/adcirc_noaa_reconciliation/{summary.txt, per_gauge_hourly.csv, events_*.csv}
"""
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

import spectra.events as ev     # Section 2.1 code, used unchanged
from spectra import paths

DL = paths.OUTPUT_DIR
H5 = DL / 'pact_dataset_ncep_hybrid.h5'
RESID = DL / 'observation_correction' / 'observation_dataset_ncep.npz'
OUT = DL / 'adcirc_noaa_reconciliation'
TEST_SEASONS = [2011, 2012, 2013, 2014]
STRIDE = 6

lines = []
def say(s=''):
    print(s, flush=True)
    lines.append(s)


def willmott(p, o):
    ob = o.mean()
    den = ((np.abs(p - ob) + np.abs(o - ob)) ** 2).sum()
    return float(1 - ((p - o) ** 2).sum() / den) if den > 0 else np.nan


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


# ----------------------------------------------------------------------------
def part_a():
    d = np.load(RESID)
    p = d['eval_eta_adcirc'].astype(np.float64)
    o = d['eval_obs_wl_msl'].astype(np.float64)
    v = d['eval_valid_mask'].astype(bool)
    g = d['eval_gauge_idx']
    rows = []
    for k in range(int(g.max()) + 1):
        m = v & (g == k)
        if m.sum() == 0:
            continue
        pk, ok = p[m], o[m]
        thr_abs = np.percentile(np.abs(ok), 95)
        thr_hi = np.percentile(ok, 95)
        ma, mh = np.abs(ok) >= thr_abs, ok >= thr_hi
        rows.append(dict(rmse=rms(pk - ok), d=willmott(pk, ok),
                         peak_abs=rms(pk[ma] - ok[ma]), peak_hi=rms(pk[mh] - ok[mh]),
                         frac_low_in_abs=float(np.mean(ok[ma] < 0))))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    say('PART A  Table 5 raw ADCIRC, observation_dataset_ncep.npz eval split (2011-2014 windows)')
    say(f'  gauges={len(rows)}')
    say(f'  RMSE                                   = {mean("rmse"):.3f}   (Table 5: 0.288)')
    say(f'  Willmott d                             = {mean("d"):.3f}   (Table 5: 0.839)')
    say(f'  peak RMSE, top 5% of |obs| (published) = {mean("peak_abs"):.3f}   (Table 5: 0.398)')
    say(f'    share of those hours that are LOW water (obs < 0) = {mean("frac_low_in_abs"):.2f}')
    say(f'  peak RMSE, top 5% of obs (high only)   = {mean("peak_hi"):.3f}')
    say()


# ----------------------------------------------------------------------------
def load_h5():
    with h5py.File(H5, 'r') as f:
        origin = f['origin_utc_h'][...].astype(np.int64)
        season = f['season'][...].astype(int)
        tgt = f['target'][...].astype(np.float64)
        tide = f['tide_at_gauges'][...].astype(np.float64)
        if tgt.shape[1] != 12 or tide.shape != tgt.shape:
            raise ValueError(f'target {tgt.shape} tide {tide.shape}')
        offs = None
        for k in ('horizon_offsets_h', 'forecast_offsets_h'):   # as spectra.observations.load_horizon_offsets_h
            if k in f.attrs:
                offs = np.asarray(f.attrs[k]); break
            if k in f:
                offs = f[k][...]; break
    if offs is None:
        offs = np.arange(1, 13)
    return origin, season, tgt, tide, np.asarray(offs, dtype=np.int64)


def hourly_adcirc(origin, tgt, tide, offs, keep):
    """Dense hourly series from horizons whose offset lies in the first 6 h
    of each 6-h origin, so every hour appears once."""
    hsel = np.where(offs - offs.min() < STRIDE)[0]
    hours = (origin[keep][:, None] + offs[None, hsel]).ravel()
    wl = tgt[keep][:, hsel, :].reshape(-1, tgt.shape[2])
    td = tide[keep][:, hsel, :].reshape(-1, tide.shape[2])
    hours, first = np.unique(hours, return_index=True)
    return hours, wl[first], td[first]


def obs_hourly(gid, hours):
    idx = pd.to_datetime(hours * 3600, unit='s', utc=True)
    frames = [df for y in sorted(set(idx.year)) if (df := ev._load_obs_year(gid, y)) is not None]
    nan = np.full(len(hours), np.nan)
    if not frames:
        return idx, nan, nan, nan
    obs = pd.concat(frames).sort_index()
    obs = obs[~obs.index.duplicated(keep='first')].reindex(idx)
    ym = list(zip(idx.year, idx.month))
    offs = {k: ev.compute_datum_offset(gid, k[0], k[1]) for k in set(ym)}
    off = np.array([offs[k] for k in ym])
    return (idx, obs['wl'].to_numpy(float) - off, obs['tide'].to_numpy(float) - off,
            obs['surge'].to_numpy(float))


def part_b(origin, season, tgt, tide, offs, gids):
    keep = np.isin(season, TEST_SEASONS)
    hours, wl, td = hourly_adcirc(origin, tgt, tide, offs, keep)
    rows = []
    for g, gid in enumerate(gids):
        _, o_wl, o_td, o_sg = obs_hourly(gid, hours)
        a_wl, a_td = wl[:, g], td[:, g]
        a_sg = a_wl - a_td
        m = np.isfinite(o_wl) & np.isfinite(o_td) & np.isfinite(o_sg) & np.isfinite(a_wl)
        if m.sum() < 100:
            continue
        e_tot = a_wl[m] - o_wl[m]
        e_td = a_td[m] - o_td[m]
        e_sg = a_sg[m] - o_sg[m]
        rows.append(dict(gauge_id=gid, n_hours=int(m.sum()), bias=float(e_tot.mean()),
                         rmse_total=rms(e_tot), rmse_tide_term=rms(e_td), rmse_surge_term=rms(e_sg),
                         crmse_total=rms(e_tot - e_tot.mean()), d_total=willmott(a_wl[m], o_wl[m]),
                         corr_tide_surge_err=float(np.corrcoef(e_td, e_sg)[0, 1])))
    with open(OUT / 'per_gauge_hourly.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    b = np.array([r['bias'] for r in rows])
    say('PART B  Hourly ADCIRC vs NOAA, 2011-2014 seasons, each hour once')
    say(f'  gauges={len(rows)}  mean hours/gauge={mean("n_hours"):.0f}')
    say(f'  RMSE total                 = {mean("rmse_total"):.3f}')
    say(f'    tide term   T_adc - tide_noaa     RMSE = {mean("rmse_tide_term"):.3f}')
    say(f'    surge term  S_adc - surge_noaa    RMSE = {mean("rmse_surge_term"):.3f}')
    say(f'  centred RMSE (bias removed)         = {mean("crmse_total"):.3f}')
    say(f'  per-gauge mean bias ADCIRC-NOAA: median {np.median(b):+.3f}, '
        f'range {b.min():+.3f} to {b.max():+.3f}, |bias|>0.10 m at {int((np.abs(b) > 0.10).sum())} gauges')
    say(f'  Willmott d                          = {mean("d_total"):.3f}')
    say()


# ----------------------------------------------------------------------------
def events(origin, season, tgt, tide, offs, gids, seasons, tag):
    keep = np.isin(season, seasons) if seasons is not None else np.ones(len(season), bool)
    h0, wl0, _ = hourly_adcirc(origin, tgt, tide, offs, keep)
    # place on a gap-free hourly axis (NaN where no ADCIRC sample) so that the
    # 24-h declustering and 48-h pairing use true time
    hours = np.arange(h0.min(), h0.max() + 1)
    wl = np.full((len(hours), wl0.shape[1]), np.nan)
    wl[h0 - h0.min()] = wl0
    have = np.zeros(len(hours), bool); have[h0 - h0.min()] = True
    years = pd.to_datetime(hours * 3600, unit='s', utc=True).year.to_numpy()
    rows = []
    for g, gid in enumerate(gids):
        _, o_wl, _, _ = obs_hourly(gid, hours)
        o_wl = np.where(have, o_wl, np.nan)                 # obs only where ADCIRC exists
        for yr in np.unique(years[have]):
            m = years == yr
            ea, eo = ev.extract_events(wl[m, g]), ev.extract_events(o_wl[m])
            if not ea or not eo:
                continue
            for ov, ot, av, at in ev.pair_and_score(eo, ea):
                rows.append(dict(gauge_id=gid, year=int(yr), obs_peak=ov, adcirc_peak=av,
                                 dt_h=int(at - ot)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'events_{tag}.csv', index=False, float_format='%.5f')
    o, p = df['obs_peak'].to_numpy(), df['adcirc_peak'].to_numpy()
    say(f'PART C  Section 2.1 event procedure, proper hourly series, {tag}')
    say(f'  N paired events = {len(df)}   (published: 2659, all seasons)')
    say(f'  event-peak RMSE = {rms(p - o):.3f}   bias = {np.mean(p - o):+.3f}   d = {willmott(p, o):.3f}'
        f'   (published: 0.235 / -0.005 / 0.969)')
    say(f'  median |peak timing offset| = {np.median(np.abs(df["dt_h"])):.0f} h')
    say()


def main():
    OUT.mkdir(exist_ok=True)
    gids, _ = ev.load_gauge_metadata()
    part_a()
    origin, season, tgt, tide, offs = load_h5()
    say(f'HDF5: N={len(origin)} origins, seasons {season.min()}-{season.max()}, '
        f'origin spacing (median) = {int(np.median(np.diff(np.sort(origin))))} h, horizon offsets {offs.tolist()}')
    say()
    part_b(origin, season, tgt, tide, offs, gids)
    events(origin, season, tgt, tide, offs, gids, None, 'all_seasons')
    events(origin, season, tgt, tide, offs, gids, TEST_SEASONS, '2011_2014')
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print(f'wrote {OUT / "summary.txt"}')


if __name__ == '__main__':
    main()
