"""
observations.py
===============
Compare SPECTRA and ADCIRC storm-tide predictions against real NOAA gauge
observations, with monthly-mean-MSL datum correction.

Loops over the NCEP baseline plus every (GCM, split) run listed in spectra.config
(only past_only splits — future_period test years have no observations).

For each run and each of the 49 gauges, evaluates:
  storm tide : model_wl vs (obs.wl - dc_offset)
  surge      : (model_wl - obs.tide) vs obs.surge      [no MSL correction]

Per-sample = one 12-h forecast window. Sample-gauge is dropped if any obs
hour in the window is missing.

Bulk metrics (all kept samples, all hours):
  rmse, mae, bias, nse, crmse, nrmse_range, willmott_d, n_samples

Peak metrics (PACT Table-3 style, computed fresh per gauge per run from the
OBSERVED peak distribution — no fixed/reused threshold):
  for pct in {1, 5, 10}:
    rank samples by observed per-sample peak, take top pct% of samples,
    compute peak_rmse / peak_mae / peak_bias on those samples' peak values.

MSL datum correction: tiered lookup from monthly_mean_msl CSVs, T-1 → T-2 →
avg → prior year → next year, contaminated month = origin's (year, month).
Sign: obs_wl_corrected = obs_wl_raw - dc_offset  (matches Marsooli .m code).

OUTPUT: a single master CSV, appended to incrementally (row-by-row per run,
not buffered until all runs finish):
    {DL_DIR}/all_gauges_vs_obs_summary.csv

One row per (run_tag, source, target, gauge_id):
  run_tag in {'ncep', '<GCM>_past_only', ...}
  source  in {'spectra', 'adcirc'}
  target  in {'storm_tide', 'surge'}

Columns: run_tag, source, target, gauge_id, name,
         rmse, mae, bias, nse, crmse, nrmse_range, willmott_d, n_samples,
         n_top1,  peak_rmse_top1,  peak_mae_top1,  peak_bias_top1,
         n_top5,  peak_rmse_top5,  peak_mae_top5,  peak_bias_top5,
         n_top10, peak_rmse_top10, peak_mae_top10, peak_bias_top10

Re-running the script skips (run_tag, source, target) combos already present
in the master CSV, unless FORCE=True.
"""

from __future__ import annotations

import os
import sys
import glob
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import h5py

import warnings
from spectra import paths
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')

# =============================================================================
# CONFIG
# =============================================================================
DL_DIR        = paths.OUTPUT_DIR
OBS_DIR       = paths.NOAA_OBS_DIR
MMSL_DIR      = OBS_DIR / 'monthly_mean_msl'

# NCEP baseline run
NCEP_H5       = DL_DIR / 'pact_dataset_ncep_hybrid.h5'
NCEP_RUN_DIR  = DL_DIR / 'spectra_ncep'
NCEP_TAG      = 'ncep'
# NCEP test years (season = year of origin's boreal winter start)
NCEP_TEST_YEARS = list(range(2011, 2015))   # adjust if different

# GCM runs — imported from spectra.config
try:
    from spectra.config import GCMS, SPLITS, paths_for
    RUN_CONFIG_AVAILABLE = True
except Exception as e:
    print(f'[warn] could not import run_config: {e}')
    print('[warn] processing NCEP only')
    RUN_CONFIG_AVAILABLE = False

GAUGE_METADATA = DL_DIR / 'gauge_metadata.npz'

# Single master output CSV — appended to incrementally as each run completes
MASTER_CSV = DL_DIR / 'all_gauges_vs_obs_summary.csv'

# Which split to evaluate
SPLIT_TAG = 'test'

# Overwrite existing outputs? (if True, MASTER_CSV is deleted/recreated fresh
# and any (run,source,target) combo already in it is redone)
FORCE = False


# =============================================================================
# GAUGE METADATA — 49 gauges, NOAA 7-digit station IDs
# =============================================================================
def load_gauge_metadata():
    d = np.load(GAUGE_METADATA, allow_pickle=True)
    # Common field names — try 'gauge_id' then 'id' then 'station_id'
    for key in ('gauge_id', 'id', 'station_id'):
        if key in d.files:
            ids = d[key]
            break
    else:
        raise KeyError(f'no id field in {GAUGE_METADATA.name}; '
                       f'has {d.files}')
    names = d['name'] if 'name' in d.files else np.array(
        [str(i) for i in ids])
    # Format as 7-digit zero-padded strings (folder-name convention)
    ids_str = np.array([f'{int(i):07d}' if str(i).isdigit()
                        else str(i) for i in ids])
    names_str = np.array([str(n) for n in names])
    return ids_str, names_str


# =============================================================================
# METRICS — mirror the schema of existing per_gauge CSVs
# =============================================================================
def _willmott_d(o, p):
    obar = float(np.mean(o))
    num = float(np.sum((p - o) ** 2))
    den = float(np.sum((np.abs(p - obar) + np.abs(o - obar)) ** 2))
    if den <= 0.0:
        return np.nan
    return 1.0 - num / den


def _nse(o, p):
    obar = float(np.mean(o))
    den = float(np.sum((o - obar) ** 2))
    if den <= 0.0:
        return np.nan
    return 1.0 - float(np.sum((p - o) ** 2)) / den


def _crmse(o, p):
    return float(np.sqrt(np.mean(((p - float(np.mean(p))) -
                                  (o - float(np.mean(o)))) ** 2)))


TOP_PCTS = [1.0, 5.0, 10.0]   # PACT Table-3 style top-N% peak metrics


def _top_pct_metrics(o_peaks, p_peaks, pct):
    """
    Table3-style: rank samples by o_peaks (observed peak), take top pct%,
    compute RMSE/MAE/bias on the peak values of that subset.
    """
    n = len(o_peaks)
    if n == 0:
        return dict(n=0, rmse=np.nan, mae=np.nan, bias=np.nan)
    k = max(int(np.ceil(n * pct / 100.0)), 1)
    top_idx = np.argpartition(-o_peaks, k - 1)[:k]
    o_top = o_peaks[top_idx]
    p_top = p_peaks[top_idx]
    err = p_top - o_top
    return dict(n=int(k),
               rmse=float(np.sqrt(np.mean(err ** 2))),
               mae=float(np.mean(np.abs(err))),
               bias=float(np.mean(err)))


def compute_gauge_metrics(gid, name, o_flat, p_flat, o_peaks, p_peaks):
    """
    o_flat, p_flat   : 1-D arrays, all hourly values across kept samples
    o_peaks, p_peaks : 1-D arrays, per-sample peak (one per kept sample)

    Bulk metrics computed over ALL samples (o_flat/p_flat).
    Peak metrics computed at top-1%/5%/10% of samples, ranked by observed
    peak (o_peaks) — freshly computed per gauge per run, PACT Table-3 style.
    """
    n = int(len(o_flat))
    n_samples = int(len(o_peaks))

    out = dict(gauge_id=gid, name=name, n_samples=n_samples)

    if n < 2:
        out.update(rmse=np.nan, mae=np.nan, bias=np.nan, nse=np.nan,
                   crmse=np.nan, nrmse_range=np.nan, willmott_d=np.nan)
    else:
        err = p_flat - o_flat
        orng = float(np.max(o_flat) - np.min(o_flat))
        out.update(
            rmse=float(np.sqrt(np.mean(err ** 2))),
            mae=float(np.mean(np.abs(err))),
            bias=float(np.mean(err)),
            nse=_nse(o_flat, p_flat),
            crmse=_crmse(o_flat, p_flat),
            nrmse_range=(float(np.sqrt(np.mean(err ** 2))) / orng
                        if orng > 0 else np.nan),
            willmott_d=_willmott_d(o_flat, p_flat),
        )

    for pct in TOP_PCTS:
        tag = f'top{int(pct)}'
        r = _top_pct_metrics(o_peaks, p_peaks, pct) if n_samples > 0 \
            else dict(n=0, rmse=np.nan, mae=np.nan, bias=np.nan)
        out[f'n_{tag}'] = r['n']
        out[f'peak_rmse_{tag}'] = r['rmse']
        out[f'peak_mae_{tag}'] = r['mae']
        out[f'peak_bias_{tag}'] = r['bias']

    return out


# =============================================================================
# MSL DATUM CORRECTION  — port of compute_datum_offset() from the .m code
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
    """
    Tiered lookup — matches Marsooli .m code exactly.
    Returns (offset, tier, source_str).
    Tier meanings:
      1 : T-1 (previous month), if not the storm month
      2 : T-2
      3 : average of T-1..T-3 non-contaminated months (>=2 available)
      4 : same month prior year
      5 : same month next year
      6 : no data (returns 0.0)
     -1 : no MMSL file
    Contaminated = (storm_year, storm_month) itself.
    """
    df = _load_mmsl(gid)
    if df is None:
        return 0.0, -1, 'NO_FILE'
    contaminated = {(storm_year, storm_month)}

    # T-1
    y, m = _shift_month(storm_year, storm_month, -1)
    if (y, m) not in contaminated:
        v = _lookup_month(df, y, m)
        if v is not None:
            return v, 1, f'{y}-{m:02d}'

    # T-2
    y, m = _shift_month(storm_year, storm_month, -2)
    if (y, m) not in contaminated:
        v = _lookup_month(df, y, m)
        if v is not None:
            return v, 2, f'{y}-{m:02d}'

    # avg of T-1, T-2, T-3 (>=2)
    vs, srcs = [], []
    for d in (-1, -2, -3):
        y, m = _shift_month(storm_year, storm_month, d)
        if (y, m) in contaminated:
            continue
        v = _lookup_month(df, y, m)
        if v is not None:
            vs.append(v)
            srcs.append(f'{y}-{m:02d}')
    if len(vs) >= 2:
        return float(np.mean(vs)), 3, 'avg(' + ','.join(srcs) + ')'

    # same month prior year
    v = _lookup_month(df, storm_year - 1, storm_month)
    if v is not None:
        return v, 4, f'{storm_year-1}-{storm_month:02d} (prior yr)'

    # same month next year
    v = _lookup_month(df, storm_year + 1, storm_month)
    if v is not None:
        return v, 5, f'{storm_year+1}-{storm_month:02d} (next yr)'

    return 0.0, 6, 'NO_DATA'


# =============================================================================
# OBS LOADER  — per gauge, per year, cached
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


def get_obs_window(gid, hours_utc):
    """
    hours_utc : 1-D array of pandas.Timestamp (tz-aware UTC), length H.
    Returns (wl, tide, surge) — each shape (H,) with NaN where missing —
    or None if none of the required years are available.
    """
    years_needed = sorted({t.year for t in hours_utc})
    frames = []
    for yr in years_needed:
        df = _load_obs_year(gid, yr)
        if df is not None:
            frames.append(df)
    if not frames:
        return None
    obs = pd.concat(frames).sort_index()
    obs = obs[~obs.index.duplicated(keep='first')]
    idx = pd.DatetimeIndex(hours_utc)
    aligned = obs.reindex(idx)
    return (aligned['wl'].to_numpy(dtype=float),
            aligned['tide'].to_numpy(dtype=float),
            aligned['surge'].to_numpy(dtype=float))


# =============================================================================
# HDF5 + PREDS LOADING
# =============================================================================
def load_test_origins(h5_path, test_years):
    """
    Returns origin_utc_h[test], selected by season ∈ test_years.
    Target and tail_threshold come from preds.npz — no longer read here.
    """
    with h5py.File(h5_path, 'r') as f:
        if 'origin_utc_h' in f:
            origin_all = f['origin_utc_h'][...]
        elif 'origin_utc' in f:
            origin_all = f['origin_utc'][...]
        else:
            raise KeyError(f'no origin_utc[_h] in {h5_path}')

        if 'season' not in f:
            raise KeyError(f'no season field in {h5_path}')
        season = f['season'][...]

    test_mask = np.isin(season, list(int(y) for y in test_years))
    idx = np.where(test_mask)[0]
    if len(idx) == 0:
        raise ValueError(
            f'no samples in {h5_path.name} match test_years={test_years}')
    return idx, origin_all[idx]


RUNS_ROOT = DL_DIR   # outputs/ — fallback location for run dirs


def load_preds(run_dir, split_tag=SPLIT_TAG, gcm=None, split_name=None):
    """
    Load model predictions from {split}_preds.npz.
    Arrays are stored as [N, 49, 12] (gauge, then horizon).
    Returns dict with:
      pred    : [Nt, 49, 12]  median prediction (P_median)
      target  : [Nt, 49, 12]  ADCIRC target (O)
      tail    : [49,]         per-gauge tail threshold

    If {split}_preds.npz is not found under run_dir, and gcm/split_name are
    given, falls back to RUNS_ROOT/spectra_{gcm}_{split_name}/
    (observed actual location for some GCM runs, differing from spectra.config's
    run_dir which points at new_runs/ for those GCMs).
    """
    search_dirs = [run_dir]
    if gcm is not None and split_name is not None:
        fallback_dir = RUNS_ROOT / f'spectra_{gcm}_{split_name}'
        if fallback_dir not in search_dirs:
            search_dirs.append(fallback_dir)

    path = None
    for d in search_dirs:
        for fname in (f'{split_tag}_preds.npz',
                     f'{split_tag}_predictions.npz', 'preds.npz'):
            cand = d / fname
            if cand.exists():
                path = cand
                break
        if path is not None:
            break

    if path is None:
        raise FileNotFoundError(
            f'no preds.npz found in any of {[str(d) for d in search_dirs]}')

    print(f'    preds file: {path}')
    d = np.load(path)

    def _get(keys):
        for k in keys:
            if k in d.files:
                return np.asarray(d[k])
        raise KeyError(f'none of {keys} in {path.name}; has {d.files}')

    pred   = _get(['P_median', 'pred_q50', 'q50', 'pred_median',
                   'median', 'pred_mean', 'pred', 'y_pred']).astype(np.float32)
    target = _get(['O', 'target', 'targets', 'y_true']).astype(np.float32)
    tail   = _get(['tail_threshold', 'tail_thresholds']).astype(np.float32)

    for name, arr in (('pred', pred), ('target', target)):
        if arr.ndim != 3 or arr.shape[1] != 49 or arr.shape[2] != 12:
            raise ValueError(f'unexpected {name} shape {arr.shape} in {path} '
                             f'(expected [N, 49, 12])')
    if tail.shape != (49,):
        raise ValueError(f'unexpected tail shape {tail.shape} in {path}')
    if pred.shape[0] != target.shape[0]:
        raise ValueError(
            f'pred N={pred.shape[0]} != target N={target.shape[0]}')

    return dict(pred=pred, target=target, tail=tail, source_dir=path.parent)


# =============================================================================
# HORIZON OFFSETS
# =============================================================================
def load_horizon_offsets_h(h5_path):
    """
    Returns 1-D array of length 12 giving hour offsets from origin_utc_h to
    each target step. Tries HDF5 attr; falls back to [1..12] (PACT convention).
    """
    with h5py.File(h5_path, 'r') as f:
        for k in ('horizon_offsets_h', 'forecast_offsets_h'):
            if k in f.attrs:
                return np.asarray(f.attrs[k], dtype=int)
            if k in f:
                return f[k][...].astype(int)
    return np.arange(1, 13, dtype=int)   # PACT default: t+1..t+12


# =============================================================================
# MASTER CSV — incremental append, one row per (run, source, target, gauge)
# =============================================================================
MASTER_COLUMNS = [
    'run_tag', 'source', 'target', 'gauge_id', 'name',
    'rmse', 'mae', 'bias', 'nse', 'crmse', 'nrmse_range', 'willmott_d',
    'n_samples',
    'n_top1', 'peak_rmse_top1', 'peak_mae_top1', 'peak_bias_top1',
    'n_top5', 'peak_rmse_top5', 'peak_mae_top5', 'peak_bias_top5',
    'n_top10', 'peak_rmse_top10', 'peak_mae_top10', 'peak_bias_top10',
]


def master_csv_done_combos():
    """Return set of (run_tag, source, target) already present in MASTER_CSV."""
    if not MASTER_CSV.exists():
        return set()
    try:
        df = pd.read_csv(MASTER_CSV, usecols=['run_tag', 'source', 'target'])
    except Exception:
        return set()
    return set(zip(df['run_tag'], df['source'], df['target']))


def append_rows_to_master(rows):
    """Append rows (list of dicts) to MASTER_CSV, writing header if new."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    df = df.reindex(columns=MASTER_COLUMNS)
    write_header = not MASTER_CSV.exists()
    df.to_csv(MASTER_CSV, mode='a', header=write_header, index=False,
             float_format='%.6f')


# =============================================================================
# PER-RUN EVALUATION
# =============================================================================
def evaluate_run(h5_path, run_dir, out_prefix, gauge_ids, gauge_names,
                 test_years, gcm=None, split_name=None):
    """
    h5_path    : Path to per-run HDF5 (NCEP or per-GCM)
    run_dir    : Path where preds.npz is expected (may be wrong; load_preds
                 falls back to RUNS_ROOT/spectra_{gcm}_{split}/)
    out_prefix : 'ncep' or '<GCM>_<split>' — this run's run_tag in MASTER_CSV
    test_years : list[int], years defining the test split

    Writes rows for 4 (source, target) combos directly to MASTER_CSV as soon
    as each is computed:
      source in {'spectra', 'adcirc'} x target in {'storm_tide', 'surge'}
    """
    combo_keys = {
        'spectra_wl':  ('spectra', 'storm_tide'),
        'adcirc_wl':   ('adcirc',  'storm_tide'),
        'spectra_srg': ('spectra', 'surge'),
        'adcirc_srg':  ('adcirc',  'surge'),
    }

    done = master_csv_done_combos()
    if not FORCE and all((out_prefix, src, tgt) in done
                         for src, tgt in combo_keys.values()):
        print(f'  [skip] all 4 combos already in {MASTER_CSV.name} '
              f'for {out_prefix}')
        return

    print(f'  loading preds: {run_dir} (gcm={gcm}, split={split_name})')
    preds = load_preds(run_dir, gcm=gcm, split_name=split_name)

    print(f'  loading HDF5 origins: {h5_path.name}')
    _, origin_test = load_test_origins(h5_path, test_years)

    target_test = preds['target']                                # [Nt,49,12]
    preds_test  = preds['pred']                                  # [Nt,49,12]
    N = target_test.shape[0]
    if N == 0:
        print(f'  [warn] no test samples')
        return
    if len(origin_test) != N:
        raise ValueError(
            f'origins N={len(origin_test)} != preds/target N={N} — '
            f'test_years or split filter mismatch')

    horizon_offsets_h = load_horizon_offsets_h(h5_path)         # (12,)
    assert len(horizon_offsets_h) == 12

    # ---------- Accumulators per gauge per source ------------------------
    accum = {k: {g: {'obs': [], 'mod': [],
                     'o_peak': [], 'm_peak': []}
                 for g in range(49)}
             for k in combo_keys}

    # ---------- Loop over test samples -----------------------------------
    print(f'  processing {N} test samples across 49 gauges...')
    origin_dt_utc = np.array([
        datetime.fromtimestamp(int(h) * 3600, tz=timezone.utc)
        for h in origin_test
    ])

    for i in range(N):
        origin_dt = origin_dt_utc[i]
        hours_utc = pd.DatetimeIndex([
            origin_dt + timedelta(hours=int(h))
            for h in horizon_offsets_h
        ])
        yr = int(origin_dt.year)
        mo = int(origin_dt.month)

        for g in range(49):
            gid = gauge_ids[g]
            obs = get_obs_window(gid, hours_utc)
            if obs is None:
                continue
            wl_raw, tide_raw, surge_raw = obs

            # Storm tide: obs.wl - dc_offset
            dc_offset, _, _ = compute_datum_offset(gid, yr, mo)
            wl_obs = wl_raw - dc_offset

            adcirc_wl = target_test[i, g, :].astype(float)
            spectra_wl = preds_test[i, g, :].astype(float)

            # ---- Storm-tide comparison (wl) ----
            mask_wl = np.isfinite(wl_obs) & np.isfinite(adcirc_wl) \
                      & np.isfinite(spectra_wl)
            if mask_wl.all():
                o = wl_obs
                accum['spectra_wl'][g]['obs'].append(o)
                accum['spectra_wl'][g]['mod'].append(spectra_wl)
                accum['spectra_wl'][g]['o_peak'].append(float(np.max(o)))
                accum['spectra_wl'][g]['m_peak'].append(
                    float(np.max(spectra_wl)))
                accum['adcirc_wl'][g]['obs'].append(o)
                accum['adcirc_wl'][g]['mod'].append(adcirc_wl)
                accum['adcirc_wl'][g]['o_peak'].append(float(np.max(o)))
                accum['adcirc_wl'][g]['m_peak'].append(
                    float(np.max(adcirc_wl)))

            # ---- Surge comparison (detided residual) ----
            #  obs.surge already provided; model surge = model_wl - obs.tide
            mask_srg = np.isfinite(surge_raw) & np.isfinite(tide_raw) \
                       & np.isfinite(adcirc_wl) & np.isfinite(spectra_wl)
            if mask_srg.all():
                o = surge_raw
                spectra_srg = spectra_wl - tide_raw
                adcirc_srg  = adcirc_wl  - tide_raw
                accum['spectra_srg'][g]['obs'].append(o)
                accum['spectra_srg'][g]['mod'].append(spectra_srg)
                accum['spectra_srg'][g]['o_peak'].append(float(np.max(o)))
                accum['spectra_srg'][g]['m_peak'].append(
                    float(np.max(spectra_srg)))
                accum['adcirc_srg'][g]['obs'].append(o)
                accum['adcirc_srg'][g]['mod'].append(adcirc_srg)
                accum['adcirc_srg'][g]['o_peak'].append(float(np.max(o)))
                accum['adcirc_srg'][g]['m_peak'].append(
                    float(np.max(adcirc_srg)))

        if (i + 1) % 500 == 0:
            print(f'    {i+1}/{N}')

    # ---------- Compute per-gauge metrics per source, write immediately --
    for src_key, (source, target) in combo_keys.items():
        if not FORCE and (out_prefix, source, target) in done:
            print(f'  [skip] {out_prefix}/{source}/{target} already in '
                  f'{MASTER_CSV.name}')
            continue

        rows = []
        for g in range(49):
            a = accum[src_key][g]
            if len(a['obs']) == 0:
                row = dict(gauge_id=gauge_ids[g], name=gauge_names[g],
                          n_samples=0, rmse=np.nan, mae=np.nan, bias=np.nan,
                          nse=np.nan, crmse=np.nan, nrmse_range=np.nan,
                          willmott_d=np.nan)
                for pct in TOP_PCTS:
                    tag = f'top{int(pct)}'
                    row[f'n_{tag}'] = 0
                    row[f'peak_rmse_{tag}'] = np.nan
                    row[f'peak_mae_{tag}'] = np.nan
                    row[f'peak_bias_{tag}'] = np.nan
            else:
                o_flat = np.concatenate(a['obs'])
                m_flat = np.concatenate(a['mod'])
                o_peaks = np.array(a['o_peak'])
                m_peaks = np.array(a['m_peak'])
                row = compute_gauge_metrics(
                    gauge_ids[g], gauge_names[g],
                    o_flat, m_flat, o_peaks, m_peaks)
            row['run_tag'] = out_prefix
            row['source'] = source
            row['target'] = target
            rows.append(row)

        append_rows_to_master(rows)
        n_ok = sum(1 for r in rows if r['n_samples'] > 0)
        print(f'  appended {out_prefix}/{source}/{target} to '
              f'{MASTER_CSV.name}  ({n_ok}/49 gauges with data)')


# =============================================================================
# MAIN
# =============================================================================
def main():
    print('Loading gauge metadata...')
    gauge_ids, gauge_names = load_gauge_metadata()
    print(f'  {len(gauge_ids)} gauges')

    runs = []   # each: (h5_path, run_dir, tag, test_years, gcm, split_name)

    # NCEP baseline
    if NCEP_H5.exists() and NCEP_RUN_DIR.exists():
        runs.append((NCEP_H5, NCEP_RUN_DIR, NCEP_TAG, NCEP_TEST_YEARS,
                    None, None))
    else:
        print(f'  [skip NCEP] H5 exists={NCEP_H5.exists()}, '
              f'run_dir exists={NCEP_RUN_DIR.exists()}')

    # GCM runs — only past_only (future_period test = 2070-2099, no obs)
    if RUN_CONFIG_AVAILABLE:
        for gcm in GCMS:
            for split in SPLITS:
                split_name = split['name']
                test_source = split.get('test_source', '')
                test_years = split['test_years']
                if test_source != 'hist':
                    print(f'  [skip {gcm}/{split_name}] test_source='
                          f'{test_source!r} — no obs for future years')
                    continue
                try:
                    p = paths_for(gcm, split_name)
                except Exception as e:
                    print(f'  [skip {gcm}/{split_name}] paths_for failed: {e}')
                    continue
                h5 = Path(p['h5_hist_hybrid'])
                rd = Path(p['run_dir'])
                # NOTE: rd may not be where test_preds.npz actually lives
                # (observed mismatch for some GCMs) — load_preds() falls
                # back to RUNS_ROOT/spectra_{gcm}_{split_name}/.
                # Only gate on the HDF5 existing here.
                if not h5.exists():
                    print(f'  [skip {gcm}/{split_name}] h5 missing: {h5}')
                    continue
                runs.append((h5, rd, f'{gcm}_{split_name}', test_years,
                            gcm, split_name))

    print(f'\n{len(runs)} runs to process:\n')
    for h5, rd, tag, test_years, gcm, split_name in runs:
        print(f'--- {tag} ---')
        try:
            evaluate_run(h5, rd, tag, gauge_ids, gauge_names, test_years,
                        gcm=gcm, split_name=split_name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'  ERROR on {tag}: {type(e).__name__}: {e}')
        print()

    print('Done.')


if __name__ == '__main__':
    main()
