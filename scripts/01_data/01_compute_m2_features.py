"""
01_compute_m2_features.py
=========================
One-time preprocessing script — run ONCE on a login node.

Reads the tide-only fort.63.nc for every season (1979–2014),
runs UTide harmonic analysis at every nearshore node (0 < h <= 20 m),
extracts the M2 constituent amplitude (A) and phase (g), and saves:

    M2_sin[i] = A[i] * sin(g_rad[i])
    M2_cos[i] = A[i] * cos(g_rad[i])

as a single static file used by dataset.py for all training / val / test seasons.

Why one file across all seasons?
    The M2 tidal constituent at a fixed location is stationary — its amplitude
    and phase do not change year to year (nodal modulation is ~3.7% over 18.6
    years and is already handled inside ADCIRC via NTIF nodal factors). We
    average the UTide fits across all available seasons to get the most stable
    per-node estimate.

Output
------
    {OUTPUT_BASE}/m2_features.npz
    Keys:
        node_idx   : (N_near,)  int   — indices into full 159444-node mesh
        node_lon   : (N_near,)  float — longitude [degrees]
        node_lat   : (N_near,)  float — latitude  [degrees]
        depth      : (N_near,)  float — depth [m], positive = below MSL
        M2_A       : (N_near,)  float — M2 amplitude [m], averaged across seasons
        M2_g       : (N_near,)  float — M2 phase [degrees, Greenwich], averaged
        M2_sin     : (N_near,)  float — A * sin(g_rad), model input feature
        M2_cos     : (N_near,)  float — A * cos(g_rad), model input feature

Run on login node (internet not needed, just file I/O):
    python3 compute_m2_features.py

Expected runtime: ~2–4 hours (36 seasons × ~N_near nodes, UTide per node).
Progress is printed every 100 nodes and per season.
Intermediate per-season results are saved so the script is restartable.
"""

import os
import sys
import subprocess
from spectra import paths

# ---------------------------------------------------------------------------
# Ensure utide is installed in the user environment (safe to run on HPC)
# ---------------------------------------------------------------------------
try:
    import utide
except ImportError:
    print("utide not found — installing to user site-packages ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "utide", "--user", "-q"])
    import utide

import numpy as np
from datetime import datetime, timedelta
from netCDF4 import Dataset
import utide
import warnings
warnings.filterwarnings('ignore')   # suppress UTide convergence warnings

# =============================================================================
# PATHS  (identical to physics_surrogate.py)
# =============================================================================
TIDE_BASE   = str(paths.ADCIRC_TIDE_DIR)
FORT14_PATH = str(paths.MESH_FILE)
OUTPUT_BASE = str(paths.WORK_DIR)
OUTPUT_DIR  = str(paths.OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'm2_features.npz')
CACHE_DIR   = os.path.join(OUTPUT_DIR, 'm2_cache')   # per-season intermediate saves
os.makedirs(CACHE_DIR, exist_ok=True)

# =============================================================================
# SEASON LIST  (all 36 seasons, same as physics_surrogate.py)
# =============================================================================
ALL_YEARS = list(range(1979, 2015))   # 1979-80 through 2014-15

# Non-standard tide folder names (from s1_extract_etc_events.m)
TIDE_FOLDER_MAP = {
    '1992_1993': '1992_1993_newbath',
    '1993_1994': '1993_1994_valid',
    '2001_2002': '2001_2002_newbath',
}

# =============================================================================
# NEARSHORE DEPTH RANGE  (must match physics_surrogate.py and dataset.py)
# =============================================================================
DEPTH_MIN = 0.0    # m  — exclude land (h <= 0)
DEPTH_MAX = 20.0   # m  — exclude deep ocean (h > 20 m)


# =============================================================================
# STEP 1 — READ FORT.14 ONCE: node coordinates, depth, nearshore mask
# =============================================================================

def read_fort14(fort14_path):
    """
    Parse fort.14 ASCII file.

    Returns
    -------
    node_lon  : ndarray [N_nodes]  — longitude [degrees]
    node_lat  : ndarray [N_nodes]  — latitude  [degrees]
    depth     : ndarray [N_nodes]  — depth [m], positive = below MSL
    near_mask : ndarray [N_nodes]  — bool, True = nearshore (0 < h <= 20 m)
    near_idx  : ndarray [N_near]   — integer indices of nearshore nodes (0-based)
    """
    print(f'Reading fort.14: {fort14_path}')
    with open(fort14_path, 'r') as f:
        f.readline()                          # line 1: title
        parts     = f.readline().split()      # line 2: N_elements  N_nodes
        N_nodes   = int(parts[1])

        node_lon = np.zeros(N_nodes)
        node_lat = np.zeros(N_nodes)
        depth    = np.zeros(N_nodes)

        for i in range(N_nodes):
            v = f.readline().split()
            node_lon[i] = float(v[1])
            node_lat[i] = float(v[2])
            depth[i]    = float(v[3])

    near_mask = (depth > DEPTH_MIN) & (depth <= DEPTH_MAX)
    near_idx  = np.where(near_mask)[0]

    print(f'  Total nodes     : {N_nodes}')
    print(f'  Nearshore nodes : {len(near_idx)}  (0 < h <= {DEPTH_MAX} m)')
    return node_lon, node_lat, depth, near_mask, near_idx


# =============================================================================
# STEP 2 — RESOLVE TIDE FOLDER NAME (handles non-standard names)
# =============================================================================

def tide_folder(yr):
    """Return the correct tide folder name for season starting in year yr."""
    key = f'{yr}_{yr+1}'
    return TIDE_FOLDER_MAP.get(key, key)


# =============================================================================
# STEP 3 — READ TIDE-ONLY FORT.63.NC FOR ONE SEASON
# =============================================================================

def read_tide_fort63(yr, near_idx):
    """
    Read zeta from tide-only fort.63.nc for season yr → yr+1.

    Parameters
    ----------
    yr       : int  — start year of season
    near_idx : ndarray [N_near]  — nearshore node indices (0-based)

    Returns
    -------
    times : ndarray [T]  of numpy datetime64
    zeta  : ndarray [T, N_near]  — tidal water level [m]
    lat_near : ndarray [N_near]  — latitude of nearshore nodes (for UTide)

    Returns None, None, None if file not found.
    """
    folder = tide_folder(yr)
    nc_path = os.path.join(TIDE_BASE, folder, 'fort.63.nc')

    if not os.path.exists(nc_path):
        print(f'  WARNING: tide fort.63.nc not found: {nc_path}')
        return None, None, None

    with Dataset(nc_path, 'r') as nc:
        # Time axis
        time_var  = nc.variables['time']
        time_secs = np.array(time_var[:])                # seconds since epoch
        units_str = time_var.units                       # "seconds since YYYY-MM-DD HH:MM:SS UTC"
        epoch_str = units_str.split('since')[-1].strip()[:19]
        epoch     = datetime.strptime(epoch_str, '%Y-%m-%d %H:%M:%S')
        times     = np.array([
            np.datetime64(epoch + timedelta(seconds=float(s)))
            for s in time_secs
        ])

        # Node latitude (needed by UTide for nodal corrections)
        lat_all  = np.array(nc.variables['y'][:])        # [N_nodes]
        lat_near = lat_all[near_idx]

        # Zeta: fort.63.nc shape is [T, N_nodes] — time is first axis
        zeta_all  = np.array(nc.variables['zeta'][:])    # [T, N_nodes]
        zeta_all  = np.where(zeta_all < -9000, np.nan, zeta_all)
        zeta_near = zeta_all[:, near_idx]                # [T, N_near]

    print(f'  Season {yr}-{yr+1}: T={len(times)}, N_near={zeta_near.shape[1]}')
    return times, zeta_near, lat_near


# =============================================================================
# STEP 4 — RUN UTIDE AT EVERY NEARSHORE NODE FOR ONE SEASON
# =============================================================================

def run_utide_season(times, zeta, lat_near):
    """
    Run UTide M2-only harmonic analysis at every nearshore node.

    Parameters
    ----------
    times    : ndarray [T]  datetime64
    zeta     : ndarray [T, N_near]  tidal water level [m]
    lat_near : ndarray [N_near]  latitude of each node

    Returns
    -------
    A_season : ndarray [N_near]  — M2 amplitude [m]
    g_season : ndarray [N_near]  — M2 phase [degrees, Greenwich]
    valid    : ndarray [N_near]  bool — True if UTide converged for this node
    """
    N_near   = zeta.shape[1]
    A_season = np.full(N_near, np.nan)
    g_season = np.full(N_near, np.nan)
    valid    = np.zeros(N_near, dtype=bool)

    for i in range(N_near):
        ts = zeta[:, i]

        # Skip nodes with too many NaNs (dry nodes or fill values)
        if np.isnan(ts).mean() > 0.1:
            continue

        # Fill isolated NaNs by linear interpolation (UTide needs no NaNs)
        if np.any(np.isnan(ts)):
            nans = np.isnan(ts)
            idx  = np.arange(len(ts))
            ts   = np.interp(idx, idx[~nans], ts[~nans])

        try:
            coef = utide.solve(
                times, ts,
                lat      = float(lat_near[i]),
                constit  = ['M2'],
                conf_int = 'none',
                verbose  = False,
            )
            # coef['name'] is ['M2'], coef['A'] and coef['g'] are arrays of length 1
            if 'M2' in list(coef['name']):
                m2_idx       = list(coef['name']).index('M2')
                A_season[i]  = coef['A'][m2_idx]
                g_season[i]  = coef['g'][m2_idx]
                valid[i]     = True
        except Exception:
            pass  # leave as NaN

        if (i + 1) % 500 == 0 or (i + 1) == N_near:
            pct = 100 * (i + 1) / N_near
            print(f'    Node {i+1:6d}/{N_near}  ({pct:.1f}%)  '
                  f'valid so far: {valid[:i+1].sum()}', flush=True)

    return A_season, g_season, valid


# =============================================================================
# STEP 5 — AVERAGE ACROSS SEASONS AND SAVE
# =============================================================================

def main():
    # ── Read mesh ─────────────────────────────────────────────────────────────
    node_lon, node_lat, depth, near_mask, near_idx = read_fort14(FORT14_PATH)
    N_near = len(near_idx)

    # Accumulators: sum A and (sin(g), cos(g)) across seasons for circular mean
    A_sum      = np.zeros(N_near)
    sin_g_sum  = np.zeros(N_near)
    cos_g_sum  = np.zeros(N_near)
    count      = np.zeros(N_near, dtype=int)   # seasons each node contributed to

    # ── Per-season UTide loop ─────────────────────────────────────────────────
    for yr in ALL_YEARS:
        cache_path = os.path.join(CACHE_DIR, f'm2_{yr}_{yr+1}.npz')

        if os.path.exists(cache_path):
            print(f'Season {yr}-{yr+1}: loading from cache')
            c = np.load(cache_path)
            A_s = c['A']; g_s = c['g']; valid = c['valid'].astype(bool)
        else:
            print(f'\nSeason {yr}-{yr+1}: reading tide fort.63.nc ...')
            times, zeta, lat_near = read_tide_fort63(yr, near_idx)

            if times is None:
                print(f'  Skipping season {yr}-{yr+1} (file missing)')
                continue

            print(f'  Running UTide at {N_near} nearshore nodes ...')
            A_s, g_s, valid = run_utide_season(times, zeta, lat_near)

            np.savez(cache_path, A=A_s, g=g_s, valid=valid)
            print(f'  Saved cache: {cache_path}')

        # Accumulate — use circular mean for phase (via sin/cos components)
        ok = valid
        A_sum[ok]     += A_s[ok]
        sin_g_sum[ok] += np.sin(np.deg2rad(g_s[ok]))
        cos_g_sum[ok] += np.cos(np.deg2rad(g_s[ok]))
        count[ok]     += 1

    # ── Compute per-node averages ─────────────────────────────────────────────
    print('\nComputing per-node averages across seasons ...')
    has_data = count > 0

    M2_A = np.full(N_near, np.nan)
    M2_g = np.full(N_near, np.nan)

    M2_A[has_data] = A_sum[has_data] / count[has_data]

    # Circular mean phase: atan2(mean_sin, mean_cos) → degrees [0, 360)
    mean_sin = sin_g_sum[has_data] / count[has_data]
    mean_cos = cos_g_sum[has_data] / count[has_data]
    M2_g[has_data] = np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0

    # ── Compute sin/cos features ──────────────────────────────────────────────
    g_rad  = np.deg2rad(M2_g)
    M2_sin = M2_A * np.sin(g_rad)   # NaN where no data
    M2_cos = M2_A * np.cos(g_rad)

    # ── Save final output ─────────────────────────────────────────────────────
    np.savez(
        OUTPUT_PATH,
        node_idx = near_idx,
        node_lon = node_lon[near_idx],
        node_lat = node_lat[near_idx],
        depth    = depth[near_idx],
        M2_A     = M2_A,
        M2_g     = M2_g,
        M2_sin   = M2_sin,
        M2_cos   = M2_cos,
    )

    print(f'\nDone.')
    print(f'  Nearshore nodes total  : {N_near}')
    print(f'  Nodes with M2 fit      : {has_data.sum()}')
    print(f'  Nodes with NaN (skipped): {(~has_data).sum()}')
    print(f'  M2_A  range : {np.nanmin(M2_A):.3f} – {np.nanmax(M2_A):.3f} m')
    print(f'  M2_g  range : {np.nanmin(M2_g):.1f} – {np.nanmax(M2_g):.1f} deg')
    print(f'  M2_sin range: {np.nanmin(M2_sin):.3f} – {np.nanmax(M2_sin):.3f}')
    print(f'  M2_cos range: {np.nanmin(M2_cos):.3f} – {np.nanmax(M2_cos):.3f}')
    print(f'  Saved to: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
