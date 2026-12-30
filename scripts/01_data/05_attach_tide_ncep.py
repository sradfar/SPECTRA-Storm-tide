"""
05_attach_tide_ncep.py
======================
Augments pact_dataset_ncep.h5 with:
  tide_at_gauges[N, H, G]   tide-only ADCIRC water level at prediction times
  target_surge[N, H, G]     = target - tide_at_gauges  (PACT-style surge)

Original `target` (storm tide) is preserved.
Output: pact_dataset_ncep_hybrid.h5

The model trained on this dataset predicts surge, then adds tide_at_gauges
back at inference time to produce storm tide. Loss is computed on storm tide
(after re-adding tide) so peak-aware optimization stays on the quantity
that matters for flood applications.

Runtime: ~10-15 minutes (mainly tide-only fort.63.nc reads).
"""
import os
import numpy as np
import h5py
import netCDF4
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
SRC_H5     = str(paths.OUTPUT_DIR / 'pact_dataset_ncep.h5')
DST_H5     = str(paths.OUTPUT_DIR / 'pact_dataset_ncep_hybrid.h5')
TIDAL_ROOT = str(paths.ADCIRC_TIDE_DIR)
REF_EPOCH  = np.datetime64('1970-01-01T00:00:00')

# Year-specific folder overrides (default is f'{yr}_{yr+1}')
FOLDER_OVERRIDES = {
    1992: '1992_1993_newbath',
    1993: '1993_1994_valid',
    2001: '2001_2002_newbath',
}


# =============================================================================
# TIDE LOADER (same logic as decompose_to_surge.py)
# =============================================================================
def load_tide_series(season_year, anchor_idx, verbose=False):
    folder = FOLDER_OVERRIDES.get(season_year, f'{season_year}_{season_year + 1}')
    path   = os.path.join(TIDAL_ROOT, folder, 'fort.63.nc')
    ds     = netCDF4.Dataset(path, 'r')
    units      = ds.variables['time'].units
    origin_str = units.replace('seconds since ', '').replace(' UTC', '').strip()
    origin_np  = np.datetime64(origin_str.replace(' ', 'T'))
    origin_h   = float((origin_np - REF_EPOCH) / np.timedelta64(1, 'h'))

    # Force plain ndarray, not MaskedArray — netCDF4 sometimes returns masked
    t_raw = ds.variables['time'][:]
    if np.ma.isMaskedArray(t_raw):
        t_sec = np.asarray(t_raw.filled(np.nan), dtype=np.float64)
    else:
        t_sec = np.asarray(t_raw, dtype=np.float64)

    # Drop any NaN timestamps defensively
    finite = np.isfinite(t_sec)
    if not finite.all():
        if verbose:
            print(f'    WARNING: {(~finite).sum()} non-finite timestamps dropped')
        t_sec = t_sec[finite]

    t_utc_h = origin_h + t_sec / 3600.0

    if verbose:
        print(f'    [{folder}] origin_h={origin_h:.1f}  t_sec.size={t_sec.size}  '
              f't_utc_h[0..2]={t_utc_h[:3]}')

    assert t_sec.size > 0, f'Empty time array from {path}'

    zeta_full = ds.variables['zeta']
    zeta = np.empty((t_sec.size, len(anchor_idx)), dtype=np.float32)
    for j, ni in enumerate(anchor_idx):
        col = zeta_full[:, int(ni)]
        if np.ma.isMaskedArray(col):
            col = col.filled(np.nan)
        # Match the subset we kept for time
        zeta[:, j] = np.asarray(col, dtype=np.float32)[finite] if not finite.all() \
                     else np.asarray(col, dtype=np.float32)
    ds.close()
    zeta = np.where(np.abs(zeta) > 100, np.nan, zeta)
    return t_utc_h, zeta


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f'Source : {SRC_H5}')
    print(f'Target : {DST_H5}')
    if os.path.exists(DST_H5):
        os.remove(DST_H5)
        print(f'  (removed existing target)')

    with h5py.File(SRC_H5, 'r') as fs:
        # ── Load everything we need ─────────────────────────────────────────
        season_all = fs['season'][:]
        origin_all = fs['origin_utc_h'][:]
        target_all = fs['target']                                # lazy
        anchor_idx = fs['gauge_metadata/anchor_mesh_idx'][:]
        N, H, G    = target_all.shape
        print(f'\nSamples: N={N}  Horizons={H}  Gauges={G}')

        # ── Allocate output arrays ──────────────────────────────────────────
        tide_at_gauges = np.full((N, H, G), np.nan, dtype=np.float32)
        target_surge   = np.full((N, H, G), np.nan, dtype=np.float32)
        target_full    = target_all[:]                           # storm tide, materialize once
        print(f'  Loaded target into memory: {target_full.nbytes / 1e9:.2f} GB')

        # ── Process per season ──────────────────────────────────────────────
        years = sorted(np.unique(season_all).tolist())
        for k, yr in enumerate(years):
            yr_mask    = season_all == yr
            sample_ids = np.where(yr_mask)[0]
            yr_n       = len(sample_ids)
            print(f'\n  Season {yr}: {yr_n} samples — loading tide...')
            t_utc_h, tide_at = load_tide_series(yr, anchor_idx, verbose=(k == 0))
            t_int = np.round(t_utc_h).astype(np.int64)
            t0    = t_int[0]
            t_end = t_int[-1]

            n_hit = 0
            for n in sample_ids:
                origin_h = int(np.round(origin_all[n]))
                for h in range(H):
                    target_h = origin_h + (h + 1)
                    row = target_h - t0
                    if 0 <= row < len(t_int) and t_int[row] == target_h:
                        tide_at_gauges[n, h, :] = tide_at[row, :]
                        n_hit += 1
            valid_frac = n_hit / (yr_n * H)
            print(f'    valid fraction = {valid_frac:.4f}')

        # Surge = storm tide − tide
        target_surge = target_full - tide_at_gauges
        # Any sample with NaN tide is invalid for training; flag downstream
        n_nan_samples = int(np.isnan(target_surge).any(axis=(1, 2)).sum())
        print(f'\nSamples with any-NaN surge target: {n_nan_samples} / {N}')

        # ── Write output, copying everything from source + adding new ───────
        print(f'\nWriting {DST_H5}...')
        with h5py.File(DST_H5, 'w') as fd:
            # Copy root attrs
            for k, v in fs.attrs.items():
                fd.attrs[k] = v
            fd.attrs['has_hybrid_targets'] = True

            # Copy every existing dataset & group. Use original chunking
            # (1 sample per chunk, NO compression) so random-access reads are fast.
            def _copy(name, obj):
                if isinstance(obj, h5py.Dataset):
                    src_chunks = obj.chunks
                    fd.create_dataset(name, data=obj[()], chunks=src_chunks)
            fs.visititems(_copy)

            # New datasets — chunk at 1 sample, no compression
            fd.create_dataset('tide_at_gauges', data=tide_at_gauges,
                              chunks=(1, H, G))
            fd.create_dataset('target_surge',  data=target_surge,
                              chunks=(1, H, G))
        print(f'  Done.')

        # ── Quick sanity at Battery ─────────────────────────────────────────
        gid = fs['gauge_metadata/gauge_id'][:].astype(str)
        bi  = int(np.where(gid == '8518750')[0][0])
        stm = np.nanstd(target_full[:, :, bi])
        srg = np.nanstd(target_surge[:, :, bi])
        tid = np.nanstd(tide_at_gauges[:, :, bi])
        print(f'\nBattery sanity check (std, all samples × horizons):')
        print(f'  storm tide std = {stm:.4f} m')
        print(f'  tide      std = {tid:.4f} m')
        print(f'  surge     std = {srg:.4f} m  (should be much smaller than tide)')


if __name__ == '__main__':
    main()
