"""
10_build_gcm_dataset_future.py
==============================
Build pact_{GCM}_future.h5 for every GCM in spectra.config.GCMS, using the
CMIP6_ETC/{GCM}/{Future|future}/ season folders (2070-2099).

Each GCM's fort.22 uses its OWN native grid and cadence (from fort.15 line 24),
not the NCEP 94x192 6-hourly grid. This version reads the correct per-GCM
grid + cadence from GCM_MET_CONFIG (shared with the historical builder).

Per-GCM values come from fort.15 line 24:
    NLAT NLON LAT0 LON0 DLAT DLON WTIMINC_seconds

ADCIRC stores fort.22 rows north→south, so LAT0 is the *northernmost* latitude
and successive rows step south by DLAT.

No folder overrides for future (clean YYYY_YYYY+1 format for all 9 GCMs).
"""

import os
import sys
import time
import numpy as np
import h5py
from datetime import datetime
from netCDF4 import Dataset


from spectra.m2_phasor import m2_phasor_from_hours, REF_EPOCH
from spectra.config import GCMS, BASE_DIR, paths_for


# =============================================================================
# CONFIG — sample construction (identical to historical builder)
# =============================================================================
SEASON_START_MMDD = (11, 1)

ROI_LAT_MIN   = 28.0
ROI_LAT_MAX   = 50.0
ROI_LON_MIN   = -85.0
ROI_LON_MAX   = -55.0

HISTORY_OFFSETS_H  = [-24, -18, -12, -6, 0]
N_SNAPSHOTS        = len(HISTORY_OFFSETS_H)
ORIGIN_STRIDE_H    = 6
FORECAST_HORIZON_H = 12
FILL_VALUE         = -9999.0

GAUGE_META_PATH    = BASE_DIR / 'gauge_metadata.npz'


# =============================================================================
# PER-GCM MET GRID CONFIGURATION — from fort.15 line 24
# =============================================================================
GCM_MET_CONFIG = {
    'NCEP':     dict(nlat=94,  nlon=192, lat0=88.542,        lon0=-178.125,    dlat=1.9,        dlon=1.875,      dt_h=6.0),
    'AWI':      dict(nlat=59,  nlon=64,  lat0=54.7010257,    lon0=-99.375,     dlat=0.935,      dlon=0.9375,     dt_h=3.0),
    'BCC':      dict(nlat=49,  nlon=53,  lat0=54.3921351608, lon0=-99.0,       dlat=1.12148730, dlon=1.125,      dt_h=3.0),
    'CanESM5':  dict(nlat=140, nlon=140, lat0=70.0,          lon0=-100.0,      dlat=0.5036,     dlon=0.5036,     dt_h=3.0),
    'CNRM':     dict(nlat=39,  nlon=43,  lat0=53.93,         lon0=-99.84375,   dlat=1.4,        dlon=1.40625,    dt_h=3.0),
    'EC_Earth': dict(nlat=78,  nlon=86,  lat0=54.39,         lon0=-99.84375,   dlat=0.70175,    dlon=0.703125,   dt_h=3.0),
    'IPSL':     dict(nlat=143, nlon=144, lat0=90.0,          lon0=-177.5,      dlat=1.26761,    dlon=2.5,        dt_h=3.0),
    'MIROC':    dict(nlat=39,  nlon=43,  lat0=53.929,        lon0=-99.84375,   dlat=1.4008,     dlon=1.40625,    dt_h=3.0),
    'MPI':      dict(nlat=59,  nlon=64,  lat0=54.7010257,    lon0=-99.375,     dlat=0.935,      dlon=0.9375,     dt_h=3.0),
    'MRI':      dict(nlat=49,  nlon=53,  lat0=54.39214,      lon0=-99.0,       dlat=1.12149,    dlon=1.125,      dt_h=3.0),
}


# =============================================================================
# UTILITIES
# =============================================================================
def discover_seasons(future_dir):
    if not os.path.isdir(future_dir):
        return []
    out = []
    for name in sorted(os.listdir(future_dir)):
        full = os.path.join(future_dir, name)
        if not os.path.isdir(full) or '_' not in name:
            continue
        try:
            yr_start = int(name.split('_')[0])
        except ValueError:
            continue
        out.append((yr_start, full))
    return out


def season_start_utc(yr):
    return datetime(yr, SEASON_START_MMDD[0], SEASON_START_MMDD[1], 0, 0, 0)


def hours_since_unix_epoch(dt_utc):
    return (dt_utc - datetime(1970, 1, 1)).total_seconds() / 3600.0


def compute_roi_indices(met_lats_full, met_lons_full):
    lat_mask = (met_lats_full >= ROI_LAT_MIN) & (met_lats_full <= ROI_LAT_MAX)
    lon_mask = (met_lons_full >= ROI_LON_MIN) & (met_lons_full <= ROI_LON_MAX)
    return np.where(lat_mask)[0], np.where(lon_mask)[0]


def build_grid_edges(n_lat, n_lon):
    edges = []
    for i in range(n_lat):
        for j in range(n_lon):
            u = i * n_lon + j
            if j + 1 < n_lon:
                v = i * n_lon + (j + 1)
                edges.append((u, v)); edges.append((v, u))
            if i + 1 < n_lat:
                v = (i + 1) * n_lon + j
                edges.append((u, v)); edges.append((v, u))
    return np.array(edges, dtype=np.int32).T


# =============================================================================
# READERS — now per-GCM
# =============================================================================
def read_fort22_roi(season_path, lat_idx, lon_idx, cfg):
    fort22_path = os.path.join(season_path, 'fort.22')
    if not os.path.exists(fort22_path):
        raise FileNotFoundError(fort22_path)

    nlat = cfg['nlat']
    nlon = cfg['nlon']
    npts = nlat * nlon
    dt_h = cfg['dt_h']

    data = np.fromfile(fort22_path, dtype=np.float32, sep=' ')
    N_t  = data.shape[0] // (npts * 3)
    if N_t == 0:
        raise ValueError(f'fort.22 has no complete timesteps: {fort22_path}')
    data = data[:N_t * npts * 3].reshape(N_t, nlat, nlon, 3)

    forcing_6h = data[:, lat_idx[:, None], lon_idx[None, :], :].astype(np.float32)
    t_h_6h     = np.arange(N_t, dtype=np.float64) * dt_h
    return forcing_6h, t_h_6h


def read_storm_tide_at_gauges(season_path, anchor_node_ids, yr):
    nc_path = os.path.join(season_path, 'fort.63.nc')
    if not os.path.exists(nc_path):
        raise FileNotFoundError(nc_path)

    with Dataset(nc_path, 'r') as nc:
        time_var = nc.variables['time']
        t_raw    = np.array(time_var[:])

        units     = getattr(time_var, 'units', '').lower()
        t_ref_utc = season_start_utc(yr)
        if 'since' in units:
            try:
                ref_str   = units.split('since')[1].strip().split('.')[0]
                t_ref_utc = datetime.strptime(ref_str[:19], '%Y-%m-%d %H:%M:%S')
            except Exception:
                pass

        zeta_raw = np.array(nc.variables['zeta'][:, anchor_node_ids],
                            dtype=np.float32)

    t_h_raw   = (t_raw - t_raw[0]) / 3600.0
    fill_mask = zeta_raw < FILL_VALUE

    t_h_hourly = np.arange(0.0, np.floor(t_h_raw[-1]) + 1.0, 1.0, dtype=np.float64)
    zeta_full  = np.full((len(t_h_hourly), zeta_raw.shape[1]),
                         np.nan, dtype=np.float32)

    for g in range(zeta_raw.shape[1]):
        bad_g = fill_mask[:, g]
        if bad_g.all():
            continue
        good_t = t_h_raw[~bad_g]
        good_v = zeta_raw[~bad_g, g].astype(np.float64)
        col    = np.interp(t_h_hourly, good_t, good_v).astype(np.float32)
        outside = (t_h_hourly < good_t[0]) | (t_h_hourly > good_t[-1])
        col[outside] = np.nan
        zeta_full[:, g] = col

    return zeta_full, t_h_hourly, t_ref_utc


# =============================================================================
# PER-SEASON PROCESSING
# =============================================================================
def process_one_season(yr, season_path, anchor_node_ids,
                       lat_idx, lon_idx, N_lat_roi, N_lon_roi, cfg):
    forcing_6h, t_h_6h               = read_fort22_roi(season_path, lat_idx, lon_idx, cfg)
    zeta_gauges, t_h_zeta, t_ref_utc = read_storm_tide_at_gauges(
        season_path, anchor_node_ids, yr)

    P                  = forcing_6h[..., 2]
    forcing_6h[..., 2] = P - P.mean(axis=(1, 2), keepdims=True)

    dt_h = cfg['dt_h']

    earliest_origin = max(-min(HISTORY_OFFSETS_H), 0)
    latest_origin   = min(t_h_6h[-1], t_h_zeta[-1] - (FORECAST_HORIZON_H - 1))
    origin_hours = np.arange(earliest_origin, latest_origin + 1,
                             ORIGIN_STRIDE_H, dtype=np.float64)

    N_samples = len(origin_hours)
    if N_samples == 0:
        return None

    forcing_out   = np.zeros((N_samples, N_SNAPSHOTS, N_lat_roi * N_lon_roi, 3),
                             dtype=np.float32)
    target_out    = np.full((N_samples, FORECAST_HORIZON_H, len(anchor_node_ids)),
                            np.nan, dtype=np.float32)
    m2_phasor_out = np.zeros((N_samples, 2), dtype=np.float32)
    origin_utc_h  = np.zeros((N_samples,), dtype=np.float64)

    snap_idx = np.rint(
        (origin_hours[:, None] + np.array(HISTORY_OFFSETS_H)[None, :]) / dt_h
    ).astype(np.int32)
    snap_idx = np.clip(snap_idx, 0, forcing_6h.shape[0] - 1)
    targ_idx = (origin_hours[:, None] + np.arange(FORECAST_HORIZON_H)[None, :]).astype(np.int32)
    t_ref_utc_hours_unix = hours_since_unix_epoch(t_ref_utc)

    for i in range(N_samples):
        snaps          = forcing_6h[snap_idx[i]]
        forcing_out[i] = snaps.reshape(N_SNAPSHOTS, N_lat_roi * N_lon_roi, 3)
        target_out[i]  = zeta_gauges[targ_idx[i]]
        origin_utc_h[i] = t_ref_utc_hours_unix + origin_hours[i]
        s, c           = m2_phasor_from_hours(origin_utc_h[i])
        m2_phasor_out[i] = [s, c]

    valid     = np.isfinite(target_out).all(axis=(1, 2))
    n_dropped = (~valid).sum()
    if n_dropped > 0:
        forcing_out   = forcing_out[valid]
        target_out    = target_out[valid]
        m2_phasor_out = m2_phasor_out[valid]
        origin_utc_h  = origin_utc_h[valid]

    print(f'    Season {yr}-{yr+1}: {valid.sum()} samples '
          f'(dropped {n_dropped} NaN)', flush=True)

    return dict(
        forcing      = forcing_out,
        target       = target_out,
        m2_phasor    = m2_phasor_out,
        origin_utc_h = origin_utc_h,
        season       = np.full(valid.sum(), yr, dtype=np.int32),
    )


# =============================================================================
# PER-GCM BUILD
# =============================================================================
def build_one_gcm(gcm):
    if gcm not in GCM_MET_CONFIG:
        print(f'\n========== {gcm} (FUTURE) ==========')
        print(f'  SKIP: no GCM_MET_CONFIG entry for {gcm}')
        return

    cfg = GCM_MET_CONFIG[gcm]

    met_nlat = cfg['nlat']
    met_nlon = cfg['nlon']
    met_lats_full = cfg['lat0'] - np.arange(met_nlat) * cfg['dlat']
    met_lons_full = cfg['lon0'] + np.arange(met_nlon) * cfg['dlon']

    p          = paths_for(gcm)
    h5_path    = str(p['h5_future'])
    future_dir = p['future_dir']

    print(f'\n========== {gcm} (FUTURE) ==========')
    print(f'  HDF5      : {h5_path}')
    print(f'  FutureDir : {future_dir}')
    print(f'  Grid      : {met_nlat}x{met_nlon}  '
          f'lat[{met_lats_full.min():.2f},{met_lats_full.max():.2f}]  '
          f'lon[{met_lons_full.min():.2f},{met_lons_full.max():.2f}]  '
          f'dt={cfg["dt_h"]}h')

    if os.path.exists(h5_path) and os.path.getsize(h5_path) > 0:
        print(f'  SKIP: {h5_path} exists ({os.path.getsize(h5_path)/1e9:.2f} GB)')
        return

    if not os.path.isdir(future_dir):
        print(f'  SKIP: future dir not found: {future_dir}')
        return

    t0 = time.time()

    gmeta           = np.load(GAUGE_META_PATH, allow_pickle=True)
    anchor_node_ids = gmeta['anchor_mesh_idx'].astype(np.int64)
    N_gauges        = len(anchor_node_ids)

    lat_idx, lon_idx     = compute_roi_indices(met_lats_full, met_lons_full)
    N_lat_roi, N_lon_roi = len(lat_idx), len(lon_idx)
    N_nodes_roi          = N_lat_roi * N_lon_roi

    if N_lat_roi == 0 or N_lon_roi == 0:
        print(f'  SKIP: ROI empty for {gcm} '
              f'(check ROI vs grid coverage)')
        return

    roi_lats = met_lats_full[lat_idx]
    roi_lons = met_lons_full[lon_idx]
    node_lat_flat = np.repeat(roi_lats, N_lon_roi).astype(np.float32)
    node_lon_flat = np.tile(roi_lons,   N_lat_roi).astype(np.float32)
    edge_index    = build_grid_edges(N_lat_roi, N_lon_roi)

    seasons = discover_seasons(str(future_dir))
    if not seasons:
        print(f'  SKIP: no season folders under {future_dir}')
        return
    print(f'  Seasons   : {len(seasons)} '
          f'({seasons[0][0]}-{seasons[0][0]+1} … {seasons[-1][0]}-{seasons[-1][0]+1})')
    print(f'  ROI       : {N_lat_roi}×{N_lon_roi} = {N_nodes_roi} nodes')
    print(f'  Gauges    : {N_gauges}')

    all_chunks = []
    for yr, season_path in seasons:
        try:
            chunk = process_one_season(
                yr, season_path, anchor_node_ids,
                lat_idx, lon_idx, N_lat_roi, N_lon_roi, cfg,
            )
            if chunk is not None:
                all_chunks.append(chunk)
        except (FileNotFoundError, ValueError) as e:
            print(f'    Season {yr}-{yr+1}: SKIP ({e})', flush=True)

    if not all_chunks:
        print(f'  No samples built for {gcm}.')
        return

    forcing      = np.concatenate([c['forcing']      for c in all_chunks], axis=0)
    target       = np.concatenate([c['target']       for c in all_chunks], axis=0)
    m2_phasor    = np.concatenate([c['m2_phasor']    for c in all_chunks], axis=0)
    origin_utc_h = np.concatenate([c['origin_utc_h'] for c in all_chunks], axis=0)
    season       = np.concatenate([c['season']       for c in all_chunks], axis=0)
    N            = forcing.shape[0]
    print(f'  Total     : {N:,} samples  '
          f'(forcing={forcing.nbytes/1e9:.2f} GB, target={target.nbytes/1e9:.2f} GB)')

    h5_tmp = h5_path + '.tmp'
    with h5py.File(h5_tmp, 'w') as f:
        f.create_dataset('forcing',      data=forcing,
                         chunks=(1, N_SNAPSHOTS, N_nodes_roi, 3))
        f.create_dataset('target',       data=target,
                         chunks=(1, FORECAST_HORIZON_H, N_gauges))
        f.create_dataset('m2_phasor',    data=m2_phasor)
        f.create_dataset('origin_utc_h', data=origin_utc_h)
        f.create_dataset('season',       data=season)

        f.create_dataset('forcing_node_lat',   data=node_lat_flat)
        f.create_dataset('forcing_node_lon',   data=node_lon_flat)
        f.create_dataset('forcing_edge_index', data=edge_index)
        f.attrs['n_lat_roi']   = N_lat_roi
        f.attrs['n_lon_roi']   = N_lon_roi
        f.attrs['n_nodes_roi'] = N_nodes_roi

        g = f.create_group('gauge_metadata')
        for k in gmeta.files:
            v = gmeta[k]
            if v.dtype.kind == 'U':
                v = np.array([s.encode('utf-8') for s in v])
            g.create_dataset(k, data=v)

        f.attrs['n_samples']          = N
        f.attrs['history_offsets_h']  = np.array(HISTORY_OFFSETS_H)
        f.attrs['n_snapshots']        = N_SNAPSHOTS
        f.attrs['origin_stride_h']    = ORIGIN_STRIDE_H
        f.attrs['forecast_horizon_h'] = FORECAST_HORIZON_H
        f.attrs['feature_names']      = np.array(['u10', 'frozen', 'P_anomaly'], dtype='S')
        f.attrs['ref_epoch']          = str(REF_EPOCH)
        f.attrs['roi_lat_min']        = ROI_LAT_MIN
        f.attrs['roi_lat_max']        = ROI_LAT_MAX
        f.attrs['roi_lon_min']        = ROI_LON_MIN
        f.attrs['roi_lon_max']        = ROI_LON_MAX
        f.attrs['gcm']                = gcm
        f.attrs['era']                = 'future'
        f.attrs['met_nlat']           = met_nlat
        f.attrs['met_nlon']           = met_nlon
        f.attrs['met_dt_h']           = cfg['dt_h']
        f.attrs['source_dir']         = str(future_dir)

    os.replace(h5_tmp, h5_path)
    print(f'  Wrote     : {h5_path}  ({os.path.getsize(h5_path)/1e9:.2f} GB, '
          f'{(time.time()-t0)/60:.1f} min)')


def main():
    print(f'Building FUTURE HDF5 datasets for {len(GCMS)} GCMs: {GCMS}')
    for gcm in GCMS:
        build_one_gcm(gcm)
    print('\nAll GCM future builds complete.')


if __name__ == '__main__':
    main()
