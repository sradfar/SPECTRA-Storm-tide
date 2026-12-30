"""
01_build_observation_dataset.py
===============================

Aligns NCEP SPECTRA val/test predictions with NOAA gauge observations and
writes a residual dataset for training an ADCIRC model-discrepancy net.

Reuses the exact NOAA loader + MSL datum correction from spectra.observations,
so numbers here match the paper's obs-comparison tables byte-for-byte.

Split contract
--------------
* TRAIN residual on NCEP val years  (2006-2010): fits the discrepancy net.
* EVAL  residual on NCEP test years (2011-2014): honest generalization.

SPECTRA/ADCIRC training years (1979-2005) are intentionally NOT used here.

Output
------
{OUT_DIR}/observation_dataset_ncep.npz  with, for split in {train, eval}:
  {split}_eta_spectra   [n, 49, 12]  SPECTRA median storm-tide (P_median)
  {split}_eta_adcirc    [n, 49, 12]  ADCIRC storm-tide target  (O)
  {split}_tide          [n, 49, 12]  deterministic tide-only   (T)
  {split}_obs_wl_msl    [n, 49, 12]  NOAA wl - MSL offset, NaN if missing
  {split}_valid_mask    [n, 49, 12]  bool: all four above finite at that hour
  {split}_month         [n, 49, 12]  int8 1..12, calendar month at that hour
  {split}_gauge_idx     [n, 49, 12]  int16 0..48
  {split}_horizon_idx   [n, 49, 12]  int8  0..11
plus:
  gauge_ids, gauge_names, horizon_offsets_h
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import h5py
from spectra import paths


# =============================================================================
# CONFIG
# =============================================================================
DL_DIR         = paths.OUTPUT_DIR
NCEP_H5        = DL_DIR / 'pact_dataset_ncep_hybrid.h5'
NCEP_RUN_DIR   = DL_DIR / 'spectra_ncep'

# NCEP split years (matches SPECTRA training split)
VAL_YEARS      = list(range(2006, 2011))    # 2006-2010 -> residual TRAIN
TEST_YEARS     = list(range(2011, 2015))    # 2011-2014 -> residual EVAL

OUT_DIR        = DL_DIR / 'observation_correction'
OUT_FILENAME   = 'observation_dataset_ncep.npz'

PROGRESS_EVERY = 200                        # print every N samples

# =============================================================================
# Imports from spectra.observations (single source of truth for NOAA + MSL)
# =============================================================================
from spectra.observations import (
    load_gauge_metadata,
    load_horizon_offsets_h,
    get_obs_window,
    compute_datum_offset,
)


# =============================================================================
# Positional match: reconstruct per-pred origin_utc_h from HDF5, keyed by S
# =============================================================================
def _origins_by_season_match(h5_path: Path, O_pred: np.ndarray,
                             S_pred: np.ndarray, years) -> np.ndarray:
    """
    Assign each pred its TRUE origin_utc_h by matching the pred's ADCIRC target
    field O to the identical row in the HDF5 'target' array, within the same
    season year.

    Why not positional matching: the Nov-1 spin-up patch NaNs the LEADING
    origins of each season, and those rows are dropped from the preds file. A
    k-th-pred -> k-th-HDF5-row match then silently assigns every pred an origin
    shifted earlier by the number of dropped leading rows, which misaligns the
    NOAA obs window by ~half a tidal cycle. Matching on the target field itself
    is immune to dropped rows (leading OR trailing).

    O_pred : [n, 49, 12]  ADCIRC target from the preds file (npz key 'O')

    Prints per-year (preds / HDF5) counts and the worst match distance so any
    problem is visible.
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
        if 'target' not in f:
            raise KeyError(f'no target field in {h5_path}')
        seasons_h5 = f['season'][...]
        tgt_all    = f['target'][...]                       # [N, 12, 49]

    # HDF5 target is [N, H, G]; preds O is [N, G, H] -> align axes
    tgt_all = np.transpose(tgt_all, (0, 2, 1)).astype(np.float32)   # [N, 49, 12]

    n = O_pred.shape[0]
    origin_utc_h = np.full(n, np.nan, dtype=origin_all.dtype)

    print('    per-year sample counts (preds / HDF5), matched by ADCIRC target:')
    for y in sorted(int(x) for x in years):
        h5_idx = np.where(seasons_h5 == int(y))[0]
        pr_idx = np.where(S_pred == int(y))[0]
        n_p, n_h = int(pr_idx.size), int(h5_idx.size)
        if n_p == 0:
            print(f'      {y}:  0 / {n_h}  (no preds this year)')
            continue

        # candidate H5 rows this season with a finite target
        H = tgt_all[h5_idx].reshape(n_h, -1)                # [n_h, 588]
        finite = np.isfinite(H).all(axis=1)
        H = np.nan_to_num(H[finite], nan=0.0)
        h5_idx_f = h5_idx[finite]
        if H.shape[0] == 0:
            raise ValueError(f'season {y}: no finite HDF5 target rows to match')

        P = np.nan_to_num(O_pred[pr_idx].reshape(n_p, -1), nan=0.0)   # [n_p, 588]

        worst = 0.0
        for j, pi in enumerate(pr_idx):
            d = np.sum((H - P[j]) ** 2, axis=1)
            k = int(np.argmin(d))
            worst = max(worst, float(d[k]))
            if d[k] > 1e-3:
                raise ValueError(
                    f'season {y}: pred {int(pi)} has no exact target match in '
                    f'HDF5 (min sq-dist {d[k]:.3e}) - cannot recover origin')
            origin_utc_h[pi] = origin_all[h5_idx_f[k]]

        note = '' if n_p == n_h else f'  (drop-safe: preds != HDF5 by {n_h - n_p})'
        print(f'      {y}:  {n_p} / {n_h}   worst match sq-dist={worst:.2e}{note}')

    if not np.isfinite(origin_utc_h).all():
        raise ValueError(
            f'{int((~np.isfinite(origin_utc_h)).sum())} preds could not be '
            f'matched to an HDF5 origin')
    return origin_utc_h


# =============================================================================
# Load val/test preds directly (need T; load_preds() only returns pred+target)
# =============================================================================
def _load_preds_split(run_dir: Path, split_tag: str) -> dict:
    path = run_dir / f'{split_tag}_preds.npz'
    if not path.exists():
        raise FileNotFoundError(path)
    d = np.load(path)
    def _get(keys):
        for k in keys:
            if k in d.files:
                return np.asarray(d[k])
        raise KeyError(f'none of {keys} in {path.name}; has {list(d.files)}')

    pred   = _get(['P_median']).astype(np.float32)
    target = _get(['O']).astype(np.float32)
    tide   = _get(['T']).astype(np.float32)
    season = _get(['S']).astype(int)

    # Uncertainty priority:
    #   1) {split}_preds_samples.npz, if a separate sample file exists (real σ)
    #   2) P_samples in the main preds file                             (real σ)
    #   3) (Q95 - Q05) / 3.2897                                         (proxy)
    samples_path = run_dir / f'{split_tag}_preds_samples.npz'
    if samples_path.exists():
        ds = np.load(samples_path)
        if 'P_samples' not in ds.files:
            raise KeyError(f'no P_samples in {samples_path.name}; '
                           f'has {list(ds.files)}')
        samples = ds['P_samples'].astype(np.float32)           # [K, N, 49, 12]
        if samples.ndim != 4 or samples.shape[1:] != pred.shape:
            raise ValueError(f'P_samples shape {samples.shape} in '
                             f'{samples_path.name} incompatible with P_median '
                             f'{pred.shape} in {path.name}')
        sigma = samples.std(axis=0).astype(np.float32)
        sigma_src = f'std over K={samples.shape[0]} P_samples ({samples_path.name})'
    elif 'P_samples' in d.files:
        samples = d['P_samples'].astype(np.float32)
        if samples.ndim != 4 or samples.shape[1:] != pred.shape:
            raise ValueError(f'P_samples shape {samples.shape} incompatible '
                             f'with P_median shape {pred.shape} in {path.name}')
        sigma = samples.std(axis=0).astype(np.float32)
        sigma_src = f'std over K={samples.shape[0]} P_samples ({path.name})'
    elif {'Q05', 'Q95'}.issubset(d.files):
        q05 = d['Q05'].astype(np.float32)
        q95 = d['Q95'].astype(np.float32)
        if q05.shape != pred.shape or q95.shape != pred.shape:
            raise ValueError(f'Q05/Q95 shapes {q05.shape}/{q95.shape} do not '
                             f'match P_median {pred.shape} in {path.name}')
        sigma = ((q95 - q05) / 3.2897).astype(np.float32)
        sigma_src = '(Q95 - Q05) / 3.29 [proxy]'
    else:
        raise KeyError(f'no P_samples, no {split_tag}_preds_samples.npz, '
                       f'and no (Q05,Q95) — cannot compute sigma. '
                       f'Main file has {list(d.files)}')

    for name, arr in (('pred', pred), ('target', target), ('tide', tide),
                      ('sigma', sigma)):
        if arr.ndim != 3 or arr.shape[1] != 49 or arr.shape[2] != 12:
            raise ValueError(f'{name} shape {arr.shape} in {path.name}; '
                             f'expected [N, 49, 12]')
    if season.shape[0] != pred.shape[0]:
        raise ValueError(f'season N={season.shape[0]} != preds N={pred.shape[0]}')
    print(f'    {path}   N={pred.shape[0]}  sigma via {sigma_src}  '
          f'sigma_mean={float(sigma.mean()):.4f}m')
    return dict(pred=pred, target=target, tide=tide, sigma=sigma, season=season)


# =============================================================================
# Build one split (val/train or test/eval)
# =============================================================================
def _build_split(h5_path: Path, run_dir: Path, split_tag: str,
                 years, gauge_ids: np.ndarray) -> dict:
    """
    split_tag : 'val'  (residual-train)  or  'test'  (residual-eval)
    years     : year list defining that split
    """
    preds = _load_preds_split(run_dir, split_tag)

    # Filter preds to the requested year set (they should already match)
    keep_mask = np.isin(preds['season'], np.array(years, dtype=int))
    idx_keep  = np.where(keep_mask)[0]
    if idx_keep.size == 0:
        raise ValueError(f'no {split_tag} preds match years={years}')

    S_pred = preds['season'][idx_keep]
    origin_utc_h = _origins_by_season_match(h5_path,
                                           preds['target'][idx_keep],
                                           S_pred, years)

    eta_spectra = preds['pred'][idx_keep]
    eta_adcirc  = preds['target'][idx_keep]
    tide        = preds['tide'][idx_keep]
    sigma_spectra = preds['sigma'][idx_keep]

    horizon_offsets_h = load_horizon_offsets_h(h5_path)     # (12,)
    assert horizon_offsets_h.shape == (12,)

    G, H = 49, 12
    n    = idx_keep.size
    print(f'  {split_tag}: {n} samples x {G} gauges x {H} horizons')

    obs_wl_msl = np.full((n, G, H), np.nan, dtype=np.float32)
    valid      = np.zeros((n, G, H), dtype=bool)
    month      = np.zeros((n, G, H), dtype=np.int8)
    gauge_idx   = np.broadcast_to(np.arange(G, dtype=np.int16)[None, :, None],
                                  (n, G, H)).copy()
    horizon_idx = np.broadcast_to(np.arange(H, dtype=np.int8)[None, None, :],
                                  (n, G, H)).copy()

    for i in range(n):
        origin_dt = datetime.fromtimestamp(int(origin_utc_h[i]) * 3600,
                                           tz=timezone.utc)
        hours_utc = pd.DatetimeIndex([
            origin_dt + timedelta(hours=int(h)) for h in horizon_offsets_h
        ])
        m_row = np.array([t.month for t in hours_utc], dtype=np.int8)   # (H,)
        month[i, :, :] = m_row[None, :]

        yr = int(origin_dt.year)
        mo = int(origin_dt.month)

        pred_finite_row = (np.isfinite(eta_spectra[i]) &
                           np.isfinite(eta_adcirc[i])  &
                           np.isfinite(tide[i])        &
                           np.isfinite(sigma_spectra[i]))               # [G,H]

        for g in range(G):
            gid = gauge_ids[g]
            obs = get_obs_window(gid, hours_utc)
            if obs is None:
                continue
            wl_raw, _tide_obs, _surge_obs = obs
            dc_offset, _, _ = compute_datum_offset(gid, yr, mo)
            wl_msl = wl_raw - dc_offset
            obs_wl_msl[i, g, :] = wl_msl.astype(np.float32)
            valid[i, g, :] = np.isfinite(wl_msl) & pred_finite_row[g]

        if (i + 1) % PROGRESS_EVERY == 0 or (i + 1) == n:
            v_so_far = valid[:i + 1].sum()
            t_so_far = valid[:i + 1].size
            print(f'    sample {i+1}/{n}  valid so far: '
                  f'{v_so_far:,}/{t_so_far:,} ({100*v_so_far/t_so_far:.1f}%)')

    return dict(
        eta_spectra=eta_spectra.astype(np.float32),
        eta_adcirc =eta_adcirc.astype(np.float32),
        tide       =tide.astype(np.float32),
        sigma_spectra=sigma_spectra.astype(np.float32),
        obs_wl_msl =obs_wl_msl,
        valid_mask =valid,
        month      =month,
        gauge_idx  =gauge_idx,
        horizon_idx=horizon_idx,
    )


# =============================================================================
# Main
# =============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print('Loading gauge metadata...')
    gauge_ids, gauge_names = load_gauge_metadata()
    print(f'  {len(gauge_ids)} gauges')

    print('\n=== TRAIN split (val years 2006-2010) ===')
    train_pack = _build_split(NCEP_H5, NCEP_RUN_DIR, 'val', VAL_YEARS, gauge_ids)

    print('\n=== EVAL  split (test years 2011-2014) ===')
    eval_pack  = _build_split(NCEP_H5, NCEP_RUN_DIR, 'test', TEST_YEARS, gauge_ids)

    horizon_offsets_h = load_horizon_offsets_h(NCEP_H5).astype(np.int8)

    save = dict(
        gauge_ids=gauge_ids,
        gauge_names=gauge_names,
        horizon_offsets_h=horizon_offsets_h,
    )
    for split_name, pack in [('train', train_pack), ('eval', eval_pack)]:
        for k, v in pack.items():
            save[f'{split_name}_{k}'] = v

    out_path = OUT_DIR / OUT_FILENAME
    np.savez_compressed(out_path, **save)
    print(f'\n[save] {out_path}')
    for split_name, pack in [('train', train_pack), ('eval', eval_pack)]:
        v = int(pack['valid_mask'].sum())
        t = int(pack['valid_mask'].size)
        print(f'  {split_name}: {v:,} / {t:,} valid ({100*v/t:.1f}%)')


if __name__ == '__main__':
    main()
