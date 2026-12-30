"""
02_extract_gauge_metadata.py
============================
One-time preprocessing — builds gauge_metadata.npz for the PACT-style emulator.

For each NOAA gauge with lat >= 36 in gauge_node_map.csv, extracts the
ADCIRC-fitted M2 amplitude and phase from the existing m2_features.npz
(computed by compute_m2_features.py over all 91,813 nearshore nodes).

These per-gauge static tidal characteristics feed the station encoder of
the PACT-style model:
    station_features = [lat, lon, M2_amplitude, M2_phase_sin, M2_phase_cos]

Gauges whose anchor node is NOT in the nearshore set (depth out of
0–20 m range) get NaN — flagged but not dropped; we may want to fall back
to the closest nearshore node instead.

Run on login node — takes < 5 seconds.
"""

import os
import sys
import csv
import numpy as np
from spectra import paths


# =============================================================================
# CONFIG
# =============================================================================
GAUGE_MAP_CSV = str(paths.ADCIRC_SURGE_DIR / 'gauge_node_map.csv')
M2_FILE       = str(paths.OUTPUT_DIR / 'm2_features.npz')
OUTPUT_PATH   = str(paths.OUTPUT_DIR / 'gauge_metadata.npz')

LAT_MIN = 36.0


# =============================================================================
# LOAD GAUGES
# =============================================================================
print('Loading gauges from CSV ...')
gauges = []
with open(GAUGE_MAP_CSV, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        lat = float(row['lat'])
        if lat >= LAT_MIN:
            gauges.append({
                'gauge_id'    : row['gauge_id'],
                'name'        : row['name'],
                'state'       : row['state'],
                'lat'         : lat,
                'lon'         : float(row['lon']),
                'node_idx'    : int(row['node_idx']),    # index into full 159444-node mesh
                'mesh_dist_km': float(row['dist_km']),   # distance from NOAA gauge to its mesh anchor
            })

N_gauges = len(gauges)
print(f'  Gauges with lat >= {LAT_MIN}: {N_gauges}')

anchor_mesh_idx = np.array([g['node_idx'] for g in gauges], dtype=np.int64)


# =============================================================================
# LOAD STATIC M2 FIELD
# =============================================================================
print(f'Loading M2 features: {M2_FILE}')
m2 = np.load(M2_FILE)
nearshore_idx = m2['node_idx']    # [91813] indices into the full 159444-node mesh
M2_A_full     = m2['M2_A']        # [91813] amplitudes (m)
M2_g_full     = m2['M2_g']        # [91813] phases (rad, 0..2pi)
print(f'  Nearshore nodes in M2 file: {len(nearshore_idx)}')


# =============================================================================
# MAP: gauge anchor mesh node -> position in nearshore index
# =============================================================================
global_to_nearshore = {int(g): i for i, g in enumerate(nearshore_idx.tolist())}

gauge_nearshore_pos = np.array(
    [global_to_nearshore.get(a, -1) for a in anchor_mesh_idx.tolist()],
    dtype=np.int64,
)

n_in_nearshore   = int((gauge_nearshore_pos >= 0).sum())
n_outside_filter = int((gauge_nearshore_pos < 0).sum())
print(f'  Gauges with anchor in nearshore set : {n_in_nearshore}')
print(f'  Gauges with anchor outside (depth)  : {n_outside_filter}')


# =============================================================================
# EXTRACT PER-GAUGE M2 AMPLITUDE AND PHASE
# =============================================================================
safe_pos      = np.where(gauge_nearshore_pos >= 0, gauge_nearshore_pos, 0)
M2_amplitude  = np.where(gauge_nearshore_pos >= 0, M2_A_full[safe_pos], np.nan)
M2_phase_rad  = np.where(gauge_nearshore_pos >= 0, M2_g_full[safe_pos], np.nan)

# Decompose phase into [sin, cos] for the station encoder
# (avoids the 2*pi wraparound discontinuity in the raw radians value)
M2_phase_sin = np.where(np.isfinite(M2_phase_rad), np.sin(M2_phase_rad), np.nan)
M2_phase_cos = np.where(np.isfinite(M2_phase_rad), np.cos(M2_phase_rad), np.nan)


# =============================================================================
# REPORT
# =============================================================================
print()
print('Per-gauge M2 characteristics (sorted by latitude):')
print(f'  {"gauge_id":>9s} {"name":<28s} {"state":<3s} {"lat":>6s} {"lon":>7s} '
      f'{"M2_A_m":>8s} {"M2_g_deg":>9s}')
print('  ' + '-' * 84)

order = np.argsort([g['lat'] for g in gauges])
for j in order:
    g = gauges[j]
    A = M2_amplitude[j]
    p = M2_phase_rad[j]
    A_str = f'{A:8.4f}' if np.isfinite(A) else '     NaN'
    p_str = f'{np.degrees(p):9.2f}' if np.isfinite(p) else '      NaN'
    print(f'  {g["gauge_id"]:>9s} {g["name"][:28]:<28s} {g["state"]:<3s} '
          f'{g["lat"]:6.2f} {g["lon"]:7.2f} {A_str} {p_str}')


# =============================================================================
# SAVE
# =============================================================================
print()
print(f'Saving: {OUTPUT_PATH}')
np.savez(
    OUTPUT_PATH,
    gauge_id        = np.array([g['gauge_id'] for g in gauges]),
    name            = np.array([g['name']     for g in gauges]),
    state           = np.array([g['state']    for g in gauges]),
    lat             = np.array([g['lat']      for g in gauges], dtype=np.float32),
    lon             = np.array([g['lon']      for g in gauges], dtype=np.float32),
    anchor_mesh_idx = anchor_mesh_idx,
    mesh_dist_km    = np.array([g['mesh_dist_km'] for g in gauges], dtype=np.float32),
    M2_amplitude    = M2_amplitude.astype(np.float32),
    M2_phase_rad    = M2_phase_rad.astype(np.float32),
    M2_phase_sin    = M2_phase_sin.astype(np.float32),
    M2_phase_cos    = M2_phase_cos.astype(np.float32),
)

print(f'\nDone. {N_gauges} gauges, '
      f'{n_in_nearshore} with M2 fit, {n_outside_filter} without (NaN).')
