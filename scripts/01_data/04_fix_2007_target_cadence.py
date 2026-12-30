"""
04_fix_2007_target_cadence.py
=============================
Surgical fix for the 2007 30-min cadence bug in pact_dataset_ncep.h5.

Background
----------
NCEP_NCARV2/2007_2008/fort.63.nc has 30-min native cadence, with
t_raw[0] = 0.5 h since the file's UTC reference. The original build script
zeroed the hourly grid against t_raw[0], placing zeta_full[k] at
t_ref_utc + 0.5h + k — a 30-min offset vs. fort.22's integer-UTC origin
grid. Measured impact: 0.125 m RMSE in stored target for 2007, inflating
val RMSE from ~0.045 to ~0.151 m.

This script rebuilds only the 2007 target rows in pact_dataset_ncep.h5
in place, leaving every other field and every other year untouched.

Runtime: ~30 seconds.

Safety: the file is opened r+ and only target[2007_indices, :, :] is
overwritten. Make a backup before running if paranoid:
    cp pact_dataset_ncep.h5 pact_dataset_ncep.h5.bak
"""
import os
import numpy as np
import h5py
import netCDF4
from datetime import datetime
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
H5_PATH    = str(paths.OUTPUT_DIR / 'pact_dataset_ncep.h5')
NC_PATH    = str(paths.ADCIRC_NCEP_DIR / '2007_2008/fort.63.nc')
YEAR       = 2007
FILL_VALUE = -9999.0
UNIX_EPOCH = datetime(1970, 1, 1)


def main():
    # ── 1. Load 2007 sample metadata from h5 ─────────────────────────────────
    print(f'Opening {H5_PATH}')
    with h5py.File(H5_PATH, 'r') as f:
        season       = f['season'][:]
        origin_utc_h = f['origin_utc_h'][:]                # hours since unix epoch
        anchor_idx   = f['gauge_metadata/anchor_mesh_idx'][:].astype(np.int64)
        target_shape = f['target'].shape
        H            = target_shape[1]                     # 12 horizons
        G            = target_shape[2]                     # 49 gauges

    sel = np.where(season == YEAR)[0]
    print(f'  {YEAR} samples: {len(sel)}')
    print(f'  horizons: {H}, gauges: {G}')

    # Target absolute UTC hours: origin + (h+1) for h=0..11
    # Shape [n_sel, H]
    target_utc_h = origin_utc_h[sel, None] + (np.arange(H) + 1)[None, :]

    # ── 2. Load 2007 fort.63.nc, build absolute-UTC-aligned zeta ────────────
    print(f'\nReading {NC_PATH}')
    with netCDF4.Dataset(NC_PATH, 'r') as nc:
        time_var = nc.variables['time']
        t_raw    = np.array(time_var[:], dtype=np.float64)         # seconds since t_ref_utc

        # Parse t_ref_utc from units
        units   = time_var.units
        ref_str = units.split('since')[1].strip().split('.')[0]
        t_ref_utc = datetime.strptime(ref_str[:19], '%Y-%m-%d %H:%M:%S')

        zeta_raw = np.array(nc.variables['zeta'][:, anchor_idx], dtype=np.float32)

    print(f'  t_ref_utc      : {t_ref_utc}')
    print(f'  t_raw[0]       : {t_raw[0]} s = {t_raw[0]/3600:.3f} h')
    print(f'  native dt      : {(t_raw[1]-t_raw[0])/3600:.3f} h')
    print(f'  n_raw_records  : {t_raw.size}')

    # Convert raw timestamps to absolute hours since unix epoch
    t_ref_unix_h = (t_ref_utc - UNIX_EPOCH).total_seconds() / 3600.0
    t_raw_unix_h = t_ref_unix_h + t_raw / 3600.0                  # [T_raw]

    # ── 3. Per-gauge interp directly at the required target UTC hours ───────
    fill_mask = zeta_raw < FILL_VALUE
    target_new = np.full((len(sel), H, G), np.nan, dtype=np.float32)
    flat_target_utc_h = target_utc_h.ravel()                       # [n_sel*H]

    for g in range(G):
        bad = fill_mask[:, g]
        if bad.all():
            continue
        good_t = t_raw_unix_h[~bad]
        good_v = zeta_raw[~bad, g].astype(np.float64)
        col    = np.interp(flat_target_utc_h, good_t, good_v).astype(np.float32)
        # Mask any extrapolation
        outside = (flat_target_utc_h < good_t[0]) | (flat_target_utc_h > good_t[-1])
        col[outside] = np.nan
        target_new[:, :, g] = col.reshape(len(sel), H)

    n_nan = np.isnan(target_new).any(axis=(1, 2)).sum()
    print(f'\n  samples with any-NaN in new target: {n_nan} / {len(sel)}')

    # ── 4. Compare against current stored target for sanity ─────────────────
    with h5py.File(H5_PATH, 'r') as f:
        target_old = f['target'][sel]                              # [n_sel, H, G]

    diff = target_new - target_old
    print(f'\nDiff (new − old) for 2007:')
    print(f'  mean |diff| = {np.nanmean(np.abs(diff)):.4f} m')
    print(f'  max  |diff| = {np.nanmax(np.abs(diff)):.4f} m')
    print(f'  RMSE        = {np.sqrt(np.nanmean(diff**2)):.4f} m')
    print(f'  (expected ~0.12 m RMSE if the bug was real)')

    # ── 5. Confirm with user before writing ─────────────────────────────────
    print(f'\nAbout to overwrite {len(sel)} rows of target[] in {H5_PATH}')
    resp = input('Proceed? [y/N] ').strip().lower()
    if resp != 'y':
        print('Aborted, no changes written.')
        return

    # ── 6. Write back in place ──────────────────────────────────────────────
    print(f'\nWriting...')
    with h5py.File(H5_PATH, 'r+') as f:
        # h5py supports advanced indexing on the write side; use a loop only
        # if `sel` isn't contiguous. It usually is contiguous (one season).
        if np.all(np.diff(sel) == 1):
            f['target'][sel[0]:sel[-1]+1] = target_new
        else:
            for k, idx in enumerate(sel):
                f['target'][int(idx)] = target_new[k]
    print(f'  Done. {len(sel)} samples patched.')

    # ── 7. Verify ───────────────────────────────────────────────────────────
    print(f'\nVerifying...')
    with h5py.File(H5_PATH, 'r') as f:
        check = f['target'][sel]
    err = np.nanmax(np.abs(check - target_new))
    print(f'  max |stored − new| = {err:.6e}   (should be 0)')


if __name__ == '__main__':
    main()
