"""
03_build_ncep_dataset.py
========================
One-time preprocessing — builds the training-ready HDF5 dataset for the
PACT-style ETC storm-tide emulator.

For every 6h-aligned forecast origin within every ETC season (1979–2014),
produces one training sample containing:

    Input:
      - 5 atmospheric forcing snapshots at t-24h, t-18h, t-12h, t-6h, t
        (cropped to US Northeast ROI on the NCEP/NCAR V2 grid)
        features per node: [u10, frozen, P_anomaly]
      - M2 tidal phasor at forecast origin t : [sin(omega*t_utc), cos(omega*t_utc)]

    Target:
      - 12-hour hourly storm-tide trajectory at all 49 gauges (lat >= 36°N)
        starting at t :  zeta(t), zeta(t+1h), ..., zeta(t+11h)

Static graph structure (stored once at file root):
      - forcing_node_lat / forcing_node_lon  : ROI grid coords  [N_nodes_roi]
      - forcing_edge_index                    : 4-neighbor grid edges
      - gauge_metadata                        : 49-gauge static metadata

ETC seasons (Nov 1 – Mar 31): 36 seasons × ~600 origins each = ~22 000 samples.
Per-sample size ~30 KB → total HDF5 file ~700 MB.

Run on a login node (no GPU needed); reads fort.22 + fort.63.nc, ~3 min
per season → ~90 min total wall time. Single process, no Slurm needed.

────────────────────────────────────────────────────────────────────────────
2007 FIX (June 2026): NCEP_NCARV2/2007_2008/fort.63.nc has 30-min native
cadence (t_raw[0] = 0.5 h since UTC reference). The previous version built
the hourly zeta grid relative to t_raw[0], which placed zeta_full[k] at
t_ref_utc + t_raw[0] + k = t_ref_utc + 0.5h + k for 2007 — a 30-min
misalignment vs fort.22's integer-UTC origin grid. The corrected
read_storm_tide_at_gauges below builds the hourly grid in absolute hours
since t_ref_utc (starting at hour 1 to match the 1-h-file convention exactly,
which makes the output bit-identical for every other year).
────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
import numpy as np
import h5py
from datetime import datetime, timedelta
from netCDF4 import Dataset


from spectra.m2_phasor import m2_phasor_from_hours, REF_EPOCH
from spectra import paths


# =============================================================================
# CONFIGURATION — edit here
# =============================================================================

# Source data
STORM_BASE       = str(paths.ADCIRC_NCEP_DIR)
GAUGE_META_PATH  = str(paths.OUTPUT_DIR / 'gauge_metadata.npz')

# Output
OUTPUT_DIR       = str(paths.OUTPUT_DIR)
OUTPUT_PATH      = os.path.join(OUTPUT_DIR, 'pact_dataset_ncep.h5')

# Seasons to process
ALL_YEARS        = list(range(1979, 2015))   # 1979-1980 … 2014-2015 (36 seasons)
SEASON_START_MMDD = (11, 1)                  # Nov 1 of start year, 00:00 UTC

# Folder name overrides for non-standard seasons
STORM_FOLDER_MAP = {
    '1992_1993': '1992_1993',
    '1993_1994': '1993_1994',
    '2001_2002': '2001_2002',
}

# Region of interest (US Northeast coast)
ROI_LAT_MIN   = 28.0
ROI_LAT_MAX   = 50.0
ROI_LON_MIN   = -85.0
ROI_LON_MAX   = -55.0

# Forcing grid (NCEP/NCAR V2 — global 94 × 192)
MET_NLAT      = 94
MET_NLON      = 192
MET_LAT0      = 88.542          # northernmost latitude (index 0)
MET_LON0      = -178.125        # westernmost longitude (index 0)
MET_DLAT      = 1.9             # degrees southward per step
MET_DLON      = 1.875           # degrees eastward per step
MET_DT_H      = 6.0             # fort.22 output interval [hours]
MET_NPTS      = MET_NLAT * MET_NLON

MET_LATS_FULL = MET_LAT0 - np.arange(MET_NLAT) * MET_DLAT       # decreasing N->S
MET_LONS_FULL = MET_LON0 + np.arange(MET_NLON) * MET_DLON       # increasing W->E

# Sample construction
HISTORY_OFFSETS_H  = [-24, -18, -12, -6, 0]    # 5 forcing snapshots
N_SNAPSHOTS        = len(HISTORY_OFFSETS_H)
ORIGIN_STRIDE_H    = 6                          # spacing between forecast origins
FORECAST_HORIZON_H = 12                         # hourly predictions for t..t+11h
FILL_VALUE         = -9999.0


# =============================================================================
# UTILITIES
# =============================================================================

def season_folder(yr):
    key = f'{yr}_{yr+1}'
    return STORM_FOLDER_MAP.get(key, key)


def season_start_utc(yr):
    """Absolute UTC datetime of t=0 for season `yr`."""
    return datetime(yr, SEASON_START_MMDD[0], SEASON_START_MMDD[1], 0, 0, 0)


def hours_since_unix_epoch(dt_utc):
    """Number of hours from 1970-01-01 00:00 UTC to dt_utc (float)."""
    return (dt_utc - datetime(1970, 1, 1)).total_seconds() / 3600.0


def compute_roi_indices():
    """Return (lat_idx_slice, lon_idx_slice) into the 94 × 192 NCEP grid."""
    # MET_LATS_FULL is decreasing; pick indices where ROI_LAT_MIN <= lat <= ROI_LAT_MAX
    lat_mask = (MET_LATS_FULL >= ROI_LAT_MIN) & (MET_LATS_FULL <= ROI_LAT_MAX)
    lon_mask = (MET_LONS_FULL >= ROI_LON_MIN) & (MET_LONS_FULL <= ROI_LON_MAX)
    lat_idx  = np.where(lat_mask)[0]
    lon_idx  = np.where(lon_mask)[0]
    return lat_idx, lon_idx


def build_grid_edges(n_lat, n_lon):
    """
    4-neighbor (N, S, E, W) edges for an n_lat × n_lon grid.
    Returns int32 [2, 2E] bidirectional edge_index in flattened (row, col) order.
    """
    edges = []
    for i in range(n_lat):
        for j in range(n_lon):
            u = i * n_lon + j
            if j + 1 < n_lon:                          # east
                v = i * n_lon + (j + 1)
                edges.append((u, v))
                edges.append((v, u))
            if i + 1 < n_lat:                          # south
                v = (i + 1) * n_lon + j
                edges.append((u, v))
                edges.append((v, u))
    return np.array(edges, dtype=np.int32).T          # [2, 2E]


# =============================================================================
# READERS
# =============================================================================

def read_fort22_roi(yr, lat_idx, lon_idx):
    """
    Read fort.22 (NWS=6 OWI, 6-hourly) and crop to ROI.

    Returns
    -------
    forcing_6h : float32 [N_t_6h, N_lat_roi, N_lon_roi, 3]   (u10, frozen, P)
    t_h_6h     : float64 [N_t_6h]   hours from season start (0, 6, 12, ...)
    """
    fort22_path = os.path.join(STORM_BASE, season_folder(yr), 'fort.22')
    if not os.path.exists(fort22_path):
        raise FileNotFoundError(fort22_path)

    data = np.fromfile(fort22_path, dtype=np.float32, sep=' ')
    N_t  = data.shape[0] // (MET_NPTS * 3)
    data = data.reshape(N_t, MET_NLAT, MET_NLON, 3)    # u10, frozen, P

    # Crop to ROI
    forcing_6h = data[:, lat_idx[:, None], lon_idx[None, :], :].astype(np.float32)
    t_h_6h     = np.arange(N_t, dtype=np.float64) * MET_DT_H
    return forcing_6h, t_h_6h


def read_storm_tide_at_gauges(yr, anchor_node_ids):
    """
    Read fort.63.nc storm tide and slice to the 49 gauge anchor nodes, then
    resample to a strict 1-hour grid **aligned to absolute UTC** so downstream
    integer indexing into zeta is correct regardless of the file's native
    output cadence.

    The returned hourly grid satisfies:
        zeta_full[k]  ==  zeta(t_ref_utc + (k + 1) hours)
    i.e., hour-0 of the grid corresponds to t_ref_utc + 1h. This matches the
    convention of native 1-hour files (where t_raw[0] = 1h), so the output is
    bit-identical for those years and *correctly aligned* for 30-min files
    (e.g., 2007, where t_raw[0] = 0.5h).

    Returns
    -------
    zeta_full   : float32 [T_hourly, N_gauges]   on integer-hour grid
    t_h_hourly  : float64 [T_hourly]             hours since t_ref_utc (1, 2, 3, ...)
    t_ref_utc   : datetime                        absolute UTC at hour 0 of grid origin
    """
    nc_path = os.path.join(STORM_BASE, season_folder(yr), 'fort.63.nc')
    with Dataset(nc_path, 'r') as nc:
        time_var = nc.variables['time']
        t_raw    = np.array(time_var[:], dtype=np.float64)   # seconds since t_ref_utc

        # Absolute UTC reference from time:units, with season-start fallback
        units = getattr(time_var, 'units', '').lower()
        t_ref_utc = season_start_utc(yr)
        if 'since' in units:
            try:
                ref_str   = units.split('since')[1].strip().split('.')[0]
                t_ref_utc = datetime.strptime(ref_str[:19], '%Y-%m-%d %H:%M:%S')
            except Exception:
                pass

        zeta_raw = np.array(nc.variables['zeta'][:, anchor_node_ids],
                            dtype=np.float32)

    # ── ABSOLUTE-UTC TIME AXIS (key change vs. previous version) ─────────────
    # Do NOT subtract t_raw[0]; keep raw time in hours since t_ref_utc.
    # This guarantees that integer hours of t_h_raw_abs correspond to integer
    # UTC hours past t_ref_utc — the same zero that fort.22 / origin_utc_h use.
    t_h_raw_abs = t_raw / 3600.0                              # hours since t_ref_utc
    fill_mask   = zeta_raw < FILL_VALUE                       # bool [T, N_gauges]

    # Build strict 1-hour output grid aligned to t_ref_utc.
    # Start at hour 1 (not 0) to match the convention of native 1-hour files
    # (where the first record sits at t_ref_utc + 1h). For 30-min files
    # (e.g., 2007 where t_h_raw_abs starts at 0.5), this also starts at 1.
    t_h_hourly = np.arange(1.0, np.floor(t_h_raw_abs[-1]) + 1.0, 1.0,
                           dtype=np.float64)
    zeta_full  = np.full((len(t_h_hourly), zeta_raw.shape[1]),
                         np.nan, dtype=np.float32)

    # Per-gauge interpolation — drop fill samples first, then re-mask any
    # output hour that falls outside the valid range.
    for g in range(zeta_raw.shape[1]):
        bad_g = fill_mask[:, g]
        if bad_g.all():
            continue                                            # whole column missing
        good_t = t_h_raw_abs[~bad_g]
        good_v = zeta_raw[~bad_g, g].astype(np.float64)
        col    = np.interp(t_h_hourly, good_t, good_v).astype(np.float32)
        # np.interp clamps to endpoints outside the valid range; mark those NaN
        outside = (t_h_hourly < good_t[0]) | (t_h_hourly > good_t[-1])
        col[outside] = np.nan
        zeta_full[:, g] = col

    return zeta_full, t_h_hourly, t_ref_utc


# =============================================================================
# MAIN PER-SEASON PROCESSING
# =============================================================================

def process_one_season(yr, anchor_node_ids, lat_idx, lon_idx, N_lat_roi, N_lon_roi):
    """
    Build all valid forecast-origin samples for one season.

    Returns a dict of arrays ready to append to the HDF5 file.
    """
    forcing_6h, t_h_6h          = read_fort22_roi(yr, lat_idx, lon_idx)
    zeta_gauges, t_h_zeta, t_ref_utc = read_storm_tide_at_gauges(yr, anchor_node_ids)

    # Spatial-mean centering of pressure (PACT convention)
    P              = forcing_6h[..., 2]                           # [N_t_6h, Nlat, Nlon]
    P_mean_per_t   = P.mean(axis=(1, 2), keepdims=True)
    forcing_6h[..., 2] = P - P_mean_per_t                          # P_anomaly

    # ── Index convention for zeta_gauges ─────────────────────────────────────
    # zeta_gauges[k] == zeta(t_ref_utc + (k + 1) hours)   →   offset = 1
    # Therefore targ_idx = origin_hour + h - 1 to land on hour (origin_hour+h).
    # For 1-h-native files this is identical to the previous version (where
    # zeta_full[k] was at t_raw[0] + k = t_ref_utc + 1 + k → same map).
    ZETA_HOUR0_OFFSET = int(round(t_h_zeta[0]))                   # always 1

    # Valid forecast origins: those for which all 5 history snapshots exist
    # AND all 12 target hours exist within the storm-tide record.
    # Origins must lie on the fort.22 6-hour grid.
    earliest_origin = max(-min(HISTORY_OFFSETS_H), 0)              # 24 h
    # latest_origin: last origin h such that h + (FORECAST_HORIZON_H - 1)
    # is still within the zeta record, i.e. last_zeta_hour = t_h_zeta[-1].
    latest_origin   = min(
        t_h_6h[-1],                                                # last forcing snapshot
        t_h_zeta[-1] - (FORECAST_HORIZON_H - 1),                   # last valid target window start
    )
    origin_hours    = np.arange(earliest_origin, latest_origin + 1, ORIGIN_STRIDE_H,
                                dtype=np.float64)

    N_samples = len(origin_hours)
    if N_samples == 0:
        return None

    forcing_out   = np.zeros((N_samples, N_SNAPSHOTS, N_lat_roi * N_lon_roi, 3),
                             dtype=np.float32)
    target_out    = np.full((N_samples, FORECAST_HORIZON_H, len(anchor_node_ids)),
                            np.nan, dtype=np.float32)
    m2_phasor_out = np.zeros((N_samples, 2), dtype=np.float32)
    origin_utc_h  = np.zeros((N_samples,), dtype=np.float64)

    # Precompute mapping origin -> fort.22 timestep indices for the 5 snapshots
    # Snapshot timestamps are at origin + offset for each offset in HISTORY_OFFSETS_H
    t0_6h_index = (origin_hours[:, None] + np.array(HISTORY_OFFSETS_H)[None, :]) / MET_DT_H
    snap_idx    = np.rint(t0_6h_index).astype(np.int32)            # [N_samples, 5]

    # Precompute mapping origin -> hourly zeta indices for the 12 target hours.
    # zeta_gauges[k] is at UTC hour (k + ZETA_HOUR0_OFFSET) past t_ref_utc.
    # We want target hour h at UTC hour (origin_hour + h) past t_ref_utc:
    #     k = origin_hour + h - ZETA_HOUR0_OFFSET
    targ_idx    = (origin_hours[:, None] + np.arange(FORECAST_HORIZON_H)[None, :]
                   - ZETA_HOUR0_OFFSET).astype(np.int32)
    # [N_samples, 12]

    # Absolute UTC reference for this season's t=0
    t_ref_utc_hours_unix = hours_since_unix_epoch(t_ref_utc)

    for i in range(N_samples):
        # Gather forcing snapshots
        snaps = forcing_6h[snap_idx[i]]                              # [5, Nlat, Nlon, 3]
        forcing_out[i] = snaps.reshape(N_SNAPSHOTS, N_lat_roi * N_lon_roi, 3)

        # Gather target window from hourly zeta (now absolute-UTC aligned)
        target_out[i] = zeta_gauges[targ_idx[i]]                     # [12, N_gauges]

        # M2 phasor at the forecast origin (UTC)
        origin_utc_h[i]    = t_ref_utc_hours_unix + origin_hours[i]
        s, c               = m2_phasor_from_hours(origin_utc_h[i])
        m2_phasor_out[i]   = [s, c]

    # Drop any sample whose target contains NaN (gauge data gap)
    valid     = np.isfinite(target_out).all(axis=(1, 2))
    n_dropped = (~valid).sum()
    if n_dropped > 0:
        forcing_out   = forcing_out[valid]
        target_out    = target_out[valid]
        m2_phasor_out = m2_phasor_out[valid]
        origin_utc_h  = origin_utc_h[valid]

    print(f'  Season {yr}-{yr+1}: built {valid.sum()} samples '
          f'(dropped {n_dropped} with NaN target, '
          f'ref_utc={t_ref_utc}, zeta_hour0_offset={ZETA_HOUR0_OFFSET})',
          flush=True)

    return dict(
        forcing      = forcing_out,
        target       = target_out,
        m2_phasor    = m2_phasor_out,
        origin_utc_h = origin_utc_h,
        season       = np.full(valid.sum(), yr, dtype=np.int32),
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    t_total = time.time()

    # ── Load gauge metadata ───────────────────────────────────────────────
    gmeta            = np.load(GAUGE_META_PATH, allow_pickle=True)
    anchor_node_ids  = gmeta['anchor_mesh_idx'].astype(np.int64)
    N_gauges         = len(anchor_node_ids)
    print(f'Gauges: {N_gauges}')

    # ── Determine ROI grid ────────────────────────────────────────────────
    lat_idx, lon_idx = compute_roi_indices()
    N_lat_roi, N_lon_roi = len(lat_idx), len(lon_idx)
    N_nodes_roi      = N_lat_roi * N_lon_roi
    print(f'ROI grid: {N_lat_roi} lat × {N_lon_roi} lon = {N_nodes_roi} nodes')

    roi_lats = MET_LATS_FULL[lat_idx]
    roi_lons = MET_LONS_FULL[lon_idx]
    node_lat_flat = np.repeat(roi_lats, N_lon_roi).astype(np.float32)  # [N_nodes_roi]
    node_lon_flat = np.tile(roi_lons,   N_lat_roi).astype(np.float32)
    edge_index    = build_grid_edges(N_lat_roi, N_lon_roi)
    print(f'  edge_index: {edge_index.shape}')

    # ── Process all seasons, collect in memory ────────────────────────────
    all_chunks = []
    for yr in ALL_YEARS:
        try:
            chunk = process_one_season(
                yr, anchor_node_ids, lat_idx, lon_idx, N_lat_roi, N_lon_roi
            )
            if chunk is not None:
                all_chunks.append(chunk)
        except FileNotFoundError as e:
            print(f'  Season {yr}-{yr+1}: SKIP (missing) {e}', flush=True)

    if not all_chunks:
        sys.exit('No samples built. Aborting.')

    # ── Concatenate ───────────────────────────────────────────────────────
    forcing      = np.concatenate([c['forcing']      for c in all_chunks], axis=0)
    target       = np.concatenate([c['target']       for c in all_chunks], axis=0)
    m2_phasor    = np.concatenate([c['m2_phasor']    for c in all_chunks], axis=0)
    origin_utc_h = np.concatenate([c['origin_utc_h'] for c in all_chunks], axis=0)
    season       = np.concatenate([c['season']       for c in all_chunks], axis=0)
    N            = forcing.shape[0]

    print()
    print(f'Total samples: {N:,}')
    print(f'  forcing  : {forcing.shape}    {forcing.nbytes/1e9:.2f} GB')
    print(f'  target   : {target.shape}     {target.nbytes/1e9:.2f} GB')
    print(f'  m2_phasor: {m2_phasor.shape}')

    # ── Write HDF5 (no compression — fast random access at train time) ────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'\nWriting: {OUTPUT_PATH}')
    with h5py.File(OUTPUT_PATH, 'w') as f:
        # Per-sample (dynamic)
        f.create_dataset('forcing',      data=forcing,
                         chunks=(1, N_SNAPSHOTS, N_nodes_roi, 3))
        f.create_dataset('target',       data=target,
                         chunks=(1, FORECAST_HORIZON_H, N_gauges))
        f.create_dataset('m2_phasor',    data=m2_phasor)
        f.create_dataset('origin_utc_h', data=origin_utc_h)
        f.create_dataset('season',       data=season)

        # Static graph structure
        f.create_dataset('forcing_node_lat',  data=node_lat_flat)
        f.create_dataset('forcing_node_lon',  data=node_lon_flat)
        f.create_dataset('forcing_edge_index', data=edge_index)
        f.attrs['n_lat_roi'] = N_lat_roi
        f.attrs['n_lon_roi'] = N_lon_roi
        f.attrs['n_nodes_roi'] = N_nodes_roi

        # Static gauge metadata
        g = f.create_group('gauge_metadata')
        for k in gmeta.files:
            v = gmeta[k]
            # Convert numpy unicode arrays to ASCII for HDF5 compatibility
            if v.dtype.kind == 'U':
                v = np.array([s.encode('utf-8') for s in v])
            g.create_dataset(k, data=v)

        # Attributes
        f.attrs['n_samples']            = N
        f.attrs['history_offsets_h']    = np.array(HISTORY_OFFSETS_H)
        f.attrs['n_snapshots']          = N_SNAPSHOTS
        f.attrs['origin_stride_h']      = ORIGIN_STRIDE_H
        f.attrs['forecast_horizon_h']   = FORECAST_HORIZON_H
        f.attrs['feature_names']        = np.array(['u10', 'frozen', 'P_anomaly'],
                                                   dtype='S')
        f.attrs['ref_epoch']            = str(REF_EPOCH)
        f.attrs['roi_lat_min']          = ROI_LAT_MIN
        f.attrs['roi_lat_max']          = ROI_LAT_MAX
        f.attrs['roi_lon_min']          = ROI_LON_MIN
        f.attrs['roi_lon_max']          = ROI_LON_MAX

    print(f'  File size: {os.path.getsize(OUTPUT_PATH)/1e9:.2f} GB')
    print(f'\nTotal wall time: {(time.time()-t_total)/60:.1f} min')


if __name__ == '__main__':
    main()
