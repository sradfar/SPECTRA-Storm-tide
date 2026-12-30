"""
02_extract_gauge_static_features.py
===================================

Builds a small per-gauge static feature table (M2 tide + bathymetry) aligned
to the SAME gauge_ids/order used in observation_dataset_ncep.npz, so it can be
concatenated into the residual MLP's input as an ablation.

Reuses the exact station-feature construction of the training scripts
(build_model_from_run), MINUS coast_dist (SPECTRA's station query already
drops it — 44/49 gauges have coast_dist ~ 0), so we are reusing an existing,
already-normalized feature set rather than inventing a new one.

Features (7 dims, matches SPECTRA's station query minus coast_dist):
  lat_n, lon_n, M2_amp_n, M2_phase_sin, M2_phase_cos, depth_n, shelf50_dist_n

CRITICAL: gauge ordering in the H5 metadata / static_features.npz is NOT
guaranteed to match gauge_ids order in observation_dataset_ncep.npz (which comes
from spectra.observations.load_gauge_metadata / gauge_metadata.npz). This script
aligns explicitly by gauge_id string match and hard-fails if any gauge cannot
be matched, rather than silently assuming index alignment.

Output
------
{OUT_DIR}/gauge_static_feats.npz
  gauge_ids : [G] str            -- SAME order as observation_dataset_ncep.npz
  feats     : [G, 7] float32     -- lat_n, lon_n, M2_amp_n, M2_sin, M2_cos,
                                    depth_n, shelf50_dist_n
"""
import os
import sys
from pathlib import Path
import numpy as np
from spectra import paths


DL_DIR       = paths.OUTPUT_DIR
RESIDUAL_DIR = DL_DIR / 'observation_correction'
OUT_DIR      = RESIDUAL_DIR
RESIDUAL_DATASET = RESIDUAL_DIR / 'observation_dataset_ncep.npz'

from spectra.observations import load_gauge_metadata
from spectra.datasets_ncep import (load_static_metadata, load_static_features,
                                    H5_PATH, STATIC_PATH)


def _gauge_id_candidates(meta_gauge_dict):
    """Try common field names for a per-gauge identifier in meta['gauge']."""
    for key in ('gauge_id', 'id', 'station_id', 'noaa_id'):
        if key in meta_gauge_dict:
            ids = meta_gauge_dict[key]
            return np.array([f'{int(i):07d}' if str(i).isdigit() else str(i)
                             for i in ids])
    raise KeyError(
        f'no gauge-id-like field in meta["gauge"]; has keys '
        f'{list(meta_gauge_dict.keys())}. Cannot align static features to '
        f'residual dataset gauge_ids without an explicit identifier.')


def main():
    print('[load] observation_dataset_ncep.npz (for target gauge_ids/order) ...')
    rd = np.load(RESIDUAL_DATASET, allow_pickle=True)
    target_gauge_ids = np.array([str(x) for x in rd['gauge_ids']])
    G = target_gauge_ids.shape[0]
    print(f'  target order: {G} gauges, first 5 = {target_gauge_ids[:5].tolist()}')

    print('[load] SPECTRA static metadata + features ...')
    meta   = load_static_metadata(H5_PATH)
    static = load_static_features(STATIC_PATH)
    g = meta['gauge']

    src_gauge_ids = _gauge_id_candidates(g)
    print(f'  source order: {len(src_gauge_ids)} gauges, '
          f'first 5 = {src_gauge_ids[:5].tolist()}')

    # ---- Explicit alignment: build index map target -> source -------------
    src_pos = {gid: i for i, gid in enumerate(src_gauge_ids)}
    missing = [gid for gid in target_gauge_ids if gid not in src_pos]
    if missing:
        raise ValueError(
            f'{len(missing)} gauge_ids from observation_dataset_ncep.npz have no '
            f'match in SPECTRA static metadata: {missing[:10]}{"..." if len(missing) > 10 else ""}\n'
            f'Cannot safely build aligned static features. Check id format '
            f'(zero-padding, string vs int) between load_gauge_metadata() and '
            f'meta["gauge"] id field.')
    order = np.array([src_pos[gid] for gid in target_gauge_ids])
    print(f'  aligned all {G} gauges by gauge_id match.')

    # ---- Build the 7-D feature table, reindexed to target order -----------
    lat = g['lat'][order]
    lon = g['lon'][order]
    M2_amp = g['M2_amplitude'][order]
    M2_sin = g['M2_phase_sin'][order]
    M2_cos = g['M2_phase_cos'][order]
    depth  = static['gauge_depth'][order]
    shelf  = static['gauge_shelf50_dist'][order]

    lat_n = (lat - lat.mean()) / (np.ptp(lat) / 2 + 1e-6)
    lon_n = (lon - lon.mean()) / (np.ptp(lon) / 2 + 1e-6)
    M2_amp_n = (M2_amp - np.nanmean(M2_amp)) / (np.nanstd(M2_amp) + 1e-6)
    logd = np.log1p(np.maximum(depth, 0))
    depth_n = (logd - logd.mean()) / (logd.std() + 1e-6)
    shelf_n = (shelf - np.nanmean(shelf)) / (np.nanstd(shelf) + 1e-6)

    feats = np.stack([
        lat_n, lon_n,
        np.nan_to_num(M2_amp_n),
        np.nan_to_num(M2_sin), np.nan_to_num(M2_cos),
        depth_n, np.nan_to_num(shelf_n),
    ], axis=1).astype(np.float32)                                  # [G, 7]

    assert feats.shape == (G, 7), feats.shape
    assert np.isfinite(feats).all(), 'non-finite values in static feats after nan_to_num'

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / 'gauge_static_feats.npz'
    np.savez_compressed(out_path, gauge_ids=target_gauge_ids, feats=feats)
    print(f'[save] {out_path}  feats shape={feats.shape}')
    print(f'  per-column mean/std: '
          f'{feats.mean(axis=0).round(3).tolist()} / {feats.std(axis=0).round(3).tolist()}')


if __name__ == '__main__':
    main()
