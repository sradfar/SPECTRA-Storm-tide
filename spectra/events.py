"""
events.py
=========
ADCIRC vs NOAA observation comparison of storm-tide PEAKS, following the
EXACT PACT paper Section 6.3 / Table 5 event-based methodology (paper
eqs. 36-37), applied here to ADCIRC-vs-observations instead of
SPECTRA-vs-ADCIRC.

METHOD (identical to compute_pact_event_metrics.py's logic):
  1. Reconstruct a continuous HOURLY series per gauge per year (season):
       - ADCIRC: horizon h=0 from each hourly-origin sample in the HDF5
         (origin stride = 1h, so h=0 stitching gives a dense hourly series)
       - Obs: naturally hourly NOAA record, MSL-corrected per month
  2. Within EACH YEAR, compute threshold u_q = 95th percentile of that
     year's series — done independently for obs and ADCIRC.
  3. Find exceedance hours I = {t : y(t) > u_q}.
  4. Cluster exceedances into EVENTS: split whenever the gap between
     consecutive exceedances exceeds 24 hours.
  5. Discard clusters shorter than 3 hours duration.
  6. Event peak = max within each retained cluster.
  7. Same procedure applied independently to obs and ADCIRC series.
  8. Pair events by time-order index within each year, up to
     min(n_obs_events, n_adcirc_events).
  9. Filter pairs with |peak_time_diff| > 48 hours.
  10. Pool paired peaks across ALL years and ALL 49 gauges; compute
      RMSE / MAE / bias / MaxAE and produce the pooled scatter figure.

This uses the FULL NCEP dataset (all seasons in the HDF5), not a train/
test split — this comparison is ADCIRC vs observations, independent of
any model split.

MSL datum correction: tiered lookup from monthly_mean_msl CSVs (T-1 → T-2
→ 3-month avg → prior year → next year), contaminated month = the hour's
own (year, month). Sign: obs_corrected = obs_raw - dc_offset.

OUTPUTS:
  {DL_DIR}/adcirc_vs_obs_events_ncep.csv  — paired event peaks:
      gauge_id, year, obs_peak, adcirc_peak, obs_peak_time, adcirc_peak_time
  {DL_DIR}/adcirc_vs_obs_events_ncep.png  — pooled scatter figure
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import h5py
import matplotlib
from spectra import paths
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# CONFIG
# =============================================================================
DL_DIR   = paths.OUTPUT_DIR
OBS_DIR  = paths.NOAA_OBS_DIR
MMSL_DIR = OBS_DIR / 'monthly_mean_msl'

NCEP_H5 = DL_DIR / 'pact_dataset_ncep_hybrid.h5'
GAUGE_METADATA = DL_DIR / 'gauge_metadata.npz'

OUT_CSV = DL_DIR / 'adcirc_vs_obs_events_ncep.csv'
OUT_SUMMARY_CSV = DL_DIR / 'adcirc_vs_obs_events_ncep_summary.csv'
OUT_FIG = DL_DIR / 'adcirc_vs_obs_events_ncep.png'

# PACT Section 6.3 constants (paper eqs. 36-37)
PEAK_QUANTILE         = 0.95
MIN_EVENT_GAP_H       = 24
MIN_EVENT_DURATION_H  = 3
PEAK_TIME_TOLERANCE_H = 48


# =============================================================================
# GAUGE METADATA
# =============================================================================
def load_gauge_metadata():
    d = np.load(GAUGE_METADATA, allow_pickle=True)
    for key in ('gauge_id', 'id', 'station_id'):
        if key in d.files:
            ids = d[key]
            break
    else:
        raise KeyError(f'no id field in {GAUGE_METADATA.name}; has {d.files}')
    names = d['name'] if 'name' in d.files else np.array(
        [str(i) for i in ids])
    ids_str = np.array([f'{int(i):07d}' if str(i).isdigit()
                        else str(i) for i in ids])
    names_str = np.array([str(n) for n in names])
    return ids_str, names_str


# =============================================================================
# MSL DATUM CORRECTION — tiered lookup (matches Marsooli .m code)
# =============================================================================
_mmsl_cache: dict[str, pd.DataFrame | None] = {}


def _load_mmsl(gid):
    if gid in _mmsl_cache:
        return _mmsl_cache[gid]
    p = MMSL_DIR / f'{gid}_monthly_mean_msl.csv'
    if not p.exists():
        _mmsl_cache[gid] = None
        return None
    try:
        df = pd.read_csv(p)
        need = {'year', 'month', 'monthly_mean_msl_m'}
        if not need.issubset(df.columns):
            _mmsl_cache[gid] = None
            return None
        df = df[['year', 'month', 'monthly_mean_msl_m']].dropna()
        df['year'] = df['year'].astype(int)
        df['month'] = df['month'].astype(int)
        _mmsl_cache[gid] = df.reset_index(drop=True)
    except Exception:
        _mmsl_cache[gid] = None
    return _mmsl_cache[gid]


def _shift_month(y, m, delta):
    total = y * 12 + (m - 1) + delta
    return total // 12, (total % 12) + 1


def _lookup_month(df, y, m):
    hit = df[(df.year == y) & (df.month == m)]
    if len(hit) == 0:
        return None
    return float(hit['monthly_mean_msl_m'].iloc[0])


def compute_datum_offset(gid, storm_year, storm_month):
    df = _load_mmsl(gid)
    if df is None:
        return 0.0
    contaminated = {(storm_year, storm_month)}

    y, m = _shift_month(storm_year, storm_month, -1)
    if (y, m) not in contaminated:
        v = _lookup_month(df, y, m)
        if v is not None:
            return v

    y, m = _shift_month(storm_year, storm_month, -2)
    if (y, m) not in contaminated:
        v = _lookup_month(df, y, m)
        if v is not None:
            return v

    vs = []
    for d in (-1, -2, -3):
        y, m = _shift_month(storm_year, storm_month, d)
        if (y, m) in contaminated:
            continue
        v = _lookup_month(df, y, m)
        if v is not None:
            vs.append(v)
    if len(vs) >= 2:
        return float(np.mean(vs))

    v = _lookup_month(df, storm_year - 1, storm_month)
    if v is not None:
        return v

    v = _lookup_month(df, storm_year + 1, storm_month)
    if v is not None:
        return v

    return 0.0


# =============================================================================
# OBS LOADER — build continuous hourly MSL-corrected series per gauge
# =============================================================================
_obs_cache: dict[tuple[str, int], pd.DataFrame | None] = {}


def _load_obs_year(gid, yr):
    key = (gid, yr)
    if key in _obs_cache:
        return _obs_cache[key]
    p = OBS_DIR / gid / f'{gid}_{yr}.csv'
    if not p.exists():
        _obs_cache[key] = None
        return None
    try:
        df = pd.read_csv(p)
        df['time'] = pd.to_datetime(df['time'], utc=True, errors='coerce')
        df = df.dropna(subset=['time']).set_index('time').sort_index()
        _obs_cache[key] = df
    except Exception:
        _obs_cache[key] = None
    return _obs_cache[key]


def build_obs_hourly_series(gid, start_dt, end_dt):
    """
    Returns (hourly_index, wl_corrected) as a dense hourly series (NaN where
    missing) spanning [start_dt, end_dt], MSL-corrected per-hour using that
    hour's own (year, month) datum offset.
    """
    hourly_index = pd.date_range(start_dt, end_dt, freq='h', tz='UTC')
    years_needed = sorted(set(hourly_index.year))
    frames = [df for yr in years_needed
             if (df := _load_obs_year(gid, yr)) is not None]
    if not frames:
        return hourly_index, np.full(len(hourly_index), np.nan)
    obs = pd.concat(frames).sort_index()
    obs = obs[~obs.index.duplicated(keep='first')]
    aligned = obs.reindex(hourly_index)
    wl_raw = aligned['wl'].to_numpy(dtype=float)

    ym_pairs = [(t.year, t.month) for t in hourly_index]
    unique_ym = sorted(set(ym_pairs))
    offsets = {ym: compute_datum_offset(gid, ym[0], ym[1]) for ym in unique_ym}
    offset_arr = np.array([offsets[ym] for ym in ym_pairs])
    wl_corrected = wl_raw - offset_arr

    return hourly_index, wl_corrected


# =============================================================================
# HDF5 LOADING — full dataset, stitched hourly ADCIRC series via h=0
# =============================================================================
def load_all_samples(h5_path):
    """
    Returns (origin_utc_h [N], target [N, 49, 12]) for ALL samples in the
    HDF5 — no train/val/test split filtering.
    """
    with h5py.File(h5_path, 'r') as f:
        if 'origin_utc_h' in f:
            origin_all = f['origin_utc_h'][...]
        elif 'origin_utc' in f:
            origin_all = f['origin_utc'][...]
        else:
            raise KeyError(f'no origin_utc[_h] in {h5_path}')

        tgt_key = 'target' if 'target' in f else \
                  ('targets' if 'targets' in f else None)
        if tgt_key is None:
            raise KeyError(f'no target[s] in {h5_path}; has {list(f.keys())}')
        target_all = f[tgt_key][...].astype(np.float64)   # [N, 12, 49] in HDF5

    if target_all.ndim != 3 or target_all.shape[1] != 12 \
            or target_all.shape[2] != 49:
        raise ValueError(f'unexpected target shape {target_all.shape} '
                         f'(expected [N, 12, 49] from HDF5)')
    if len(origin_all) != target_all.shape[0]:
        raise ValueError(
            f'origin_utc_h N={len(origin_all)} != target N='
            f'{target_all.shape[0]}')

    target_all = np.transpose(target_all, (0, 2, 1))   # -> [N, 49, 12]
    return origin_all, target_all


def build_adcirc_hourly_series(origin_all, target_all, gauge_idx):
    """
    Stitches a continuous hourly ADCIRC series for one gauge using horizon
    h=0 from each sample (origin stride = 1h in the builder, so this yields
    one value per hour). Returns (datetime_index, values) sorted by time,
    duplicates dropped (keep first).
    """
    origin_dt = np.array([
        datetime.fromtimestamp(int(h) * 3600, tz=timezone.utc)
        for h in origin_all
    ])
    vals = target_all[:, gauge_idx, 0]   # h=0 -> [N]
    order = np.argsort(origin_dt)
    origin_dt_sorted = origin_dt[order]
    vals_sorted = vals[order]

    _, first_idx = np.unique(origin_dt_sorted, return_index=True)
    first_idx = np.sort(first_idx)
    return origin_dt_sorted[first_idx], vals_sorted[first_idx]


# =============================================================================
# EVENT EXTRACTION (matches PACT eq 36-37 / compute_pact_event_metrics.py)
# =============================================================================
def extract_events(series, min_gap_h=MIN_EVENT_GAP_H,
                   min_duration_h=MIN_EVENT_DURATION_H,
                   quantile=PEAK_QUANTILE):
    """
    series : 1D array, one value per hour (may contain NaN — never counted
             as an exceedance).
    Returns list of (peak_value, peak_hour_index).
    """
    finite = np.isfinite(series)
    if finite.sum() < min_duration_h:
        return []
    thr = np.nanquantile(series[finite], quantile)
    excee_idx = np.where(finite & (series > thr))[0]
    if len(excee_idx) == 0:
        return []

    clusters = []
    current = [excee_idx[0]]
    for i in range(1, len(excee_idx)):
        gap = excee_idx[i] - excee_idx[i - 1]
        if gap > min_gap_h:
            clusters.append(current)
            current = [excee_idx[i]]
        else:
            current.append(excee_idx[i])
    clusters.append(current)

    events = []
    for c in clusters:
        duration = c[-1] - c[0] + 1
        if duration < min_duration_h:
            continue
        c_arr = np.asarray(c)
        peak_vals = series[c_arr]
        peak_pos = int(c_arr[np.argmax(peak_vals)])
        peak_val = float(peak_vals.max())
        events.append((peak_val, peak_pos))
    return events


def pair_and_score(events_a, events_b, peak_time_tol_h=PEAK_TIME_TOLERANCE_H):
    """
    Pair by time-order index up to min(len_a, len_b), keep pairs within
    peak_time_tol_h of each other. Returns list of (val_a, t_a, val_b, t_b).
    """
    m = min(len(events_a), len(events_b))
    kept = []
    for i in range(m):
        val_a, t_a = events_a[i]
        val_b, t_b = events_b[i]
        if abs(t_a - t_b) <= peak_time_tol_h:
            kept.append((val_a, t_a, val_b, t_b))
    return kept


# =============================================================================
# MAIN
# =============================================================================
def main():
    print('Loading gauge metadata...')
    gauge_ids, gauge_names = load_gauge_metadata()
    n_gauges = len(gauge_ids)
    print(f'  {n_gauges} gauges')

    print(f'Loading full NCEP dataset (ALL samples): {NCEP_H5.name}')
    origin_all, target_all = load_all_samples(NCEP_H5)   # [N], [N,49,12]
    N = target_all.shape[0]
    print(f'  {N} total samples')

    all_rows = []

    for g in range(n_gauges):
        gid = gauge_ids[g]
        print(f'  [{g+1}/{n_gauges}] gauge {gid}...')

        adcirc_dt, adcirc_vals = build_adcirc_hourly_series(
            origin_all, target_all, g)
        if len(adcirc_dt) == 0:
            continue

        years = np.array([t.year for t in adcirc_dt])
        for yr in sorted(set(years)):
            mask_yr = (years == yr)
            adcirc_series_yr = adcirc_vals[mask_yr]
            if mask_yr.sum() < MIN_EVENT_DURATION_H:
                continue

            start_dt = adcirc_dt[mask_yr].min()
            end_dt = adcirc_dt[mask_yr].max()

            obs_idx, obs_series_full = build_obs_hourly_series(
                gid, start_dt, end_dt)
            obs_series_yr = pd.Series(obs_series_full, index=obs_idx) \
                .reindex(adcirc_dt[mask_yr]).to_numpy()

            ev_obs = extract_events(obs_series_yr)
            ev_adcirc = extract_events(adcirc_series_yr)
            if not ev_obs or not ev_adcirc:
                continue

            pairs = pair_and_score(ev_obs, ev_adcirc)
            for obs_val, obs_t, adcirc_val, adcirc_t in pairs:
                all_rows.append(dict(
                    gauge_id=gid, year=int(yr),
                    obs_peak=obs_val, adcirc_peak=adcirc_val,
                    obs_peak_hour_idx=obs_t, adcirc_peak_hour_idx=adcirc_t,
                ))

    print(f'\nTotal paired events: {len(all_rows)}')
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False, float_format='%.6f')
    print(f'Wrote {OUT_CSV}')

    if len(df) == 0:
        print('[warn] no paired events found — check data coverage')
        return

    n_gauges_with_data = df['gauge_id'].nunique()

    o = df['obs_peak'].to_numpy()
    p = df['adcirc_peak'].to_numpy()
    n = len(o)
    err = p - o
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    maxae = float(np.max(np.abs(err)))

    obar = float(np.mean(o))
    num = float(np.sum((p - o) ** 2))
    den = float(np.sum((np.abs(p - obar) + np.abs(o - obar)) ** 2))
    skill_willmott_d = 1.0 - num / den if den > 0 else np.nan

    print(f'\nPooled event-based stats (ADCIRC vs obs, PACT Table-5 style):')
    print(f'  n_gauges = {n_gauges_with_data}')
    print(f'  N        = {n}')
    print(f'  RMSE(m)  = {rmse:.3f}')
    print(f'  MAE(m)   = {mae:.3f}')
    print(f'  Bias(m)  = {bias:.3f}')
    print(f'  MaxAE(m) = {maxae:.3f}')
    print(f'  Skill    = {skill_willmott_d:.3f}')

    summary = dict(
        n_gauges=n_gauges_with_data,
        N=n,
        rmse=rmse,
        mae=mae,
        bias=bias,
        maxae=maxae,
        skill_willmott_d=skill_willmott_d,
    )
    pd.DataFrame([summary]).to_csv(OUT_SUMMARY_CSV, index=False,
                                   float_format='%.6f')
    print(f'Wrote {OUT_SUMMARY_CSV}')

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(o, p, s=14, facecolors='none', edgecolors='#EB4C42',
              linewidths=0.7, alpha=0.7)

    lims = [0, max(float(np.nanmax(o)), float(np.nanmax(p))) * 1.05]
    ax.plot(lims, lims, 'k--', linewidth=1.2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')

    ax.set_xlabel('Observed storm-tide peak at NOAA gauges (m)', fontsize=18)
    ax.set_ylabel('ADCIRC Modeled storm-tide peak (m)', fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
#    ax.set_title(f'Pooled events: 49 gauges (n_gauges={n_gauges_with_data})')

    stats_text = (f'RMSE(m)={rmse:.3f}\n'
                 f'MAE(m)={mae:.3f}\n'
                 f'Bias(m)={bias:.3f}\n'
                 f'Skill={skill_willmott_d:.3f}\n'
                 f'N={n}')
    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes,
           va='top', ha='left', fontsize=14,
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200)
    print(f'Wrote {OUT_FIG}')


if __name__ == '__main__':
    main()
