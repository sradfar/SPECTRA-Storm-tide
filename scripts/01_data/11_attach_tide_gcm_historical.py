"""
11_attach_tide_gcm_historical.py
================================
Per-GCM analog of 05_attach_tide_ncep.py for HISTORICAL period.

Reads existing  pact_{GCM}_hist.h5         (untouched, source files are correct)
Writes new     pact_{GCM}_hist_hybrid.h5  augmented with:
    tide_at_gauges [N, 12, 49]   tide-only ADCIRC at prediction times
    target_surge   [N, 12, 49]   = target - tide_at_gauges

Tide source: $SPECTRA_ADCIRC_TIDE_DIR/{YYYY_YYYY}/fort.63.nc
(shared across all GCMs — astronomical tide is GCM-independent)

Folder overrides preserved for 1992, 1993, 2001.
Atomic .tmp → rename. Skip if output exists and is non-empty.
Runtime ~10-15 min per GCM, mostly tide netCDF reads.
"""
import os
import sys
import time
import numpy as np
import h5py
import netCDF4


from spectra.config import GCMS, paths_for, TIDAL_HIST_DIR


# =============================================================================
# CONFIG
# =============================================================================
REF_EPOCH = np.datetime64('1970-01-01T00:00:00')

# Historical-only folder overrides (default is f'{yr}_{yr+1}')
FOLDER_OVERRIDES = {
    1992: '1992_1993_newbath',
    1993: '1993_1994_valid',
    2001: '2001_2002_newbath',
}


# =============================================================================
# TIDE LOADER (same logic as NCEP 05_attach_tide_ncep.py)
# =============================================================================
def load_tide_series(season_year, anchor_idx, tidal_root, verbose=False):
    folder = FOLDER_OVERRIDES.get(season_year, f'{season_year}_{season_year + 1}')
    path   = os.path.join(str(tidal_root), folder, 'fort.63.nc')
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ds = netCDF4.Dataset(path, 'r')
    units      = ds.variables['time'].units
    origin_str = units.replace('seconds since ', '').replace(' UTC', '').strip()
    origin_np  = np.datetime64(origin_str.replace(' ', 'T'))
    origin_h   = float((origin_np - REF_EPOCH) / np.timedelta64(1, 'h'))

    t_raw = ds.variables['time'][:]
    if np.ma.isMaskedArray(t_raw):
        t_sec = np.asarray(t_raw.filled(np.nan), dtype=np.float64)
    else:
        t_sec = np.asarray(t_raw, dtype=np.float64)

    finite = np.isfinite(t_sec)
    if not finite.all():
        if verbose:
            print(f'    WARNING: {(~finite).sum()} non-finite timestamps dropped')
        t_sec = t_sec[finite]

    t_utc_h = origin_h + t_sec / 3600.0

    if verbose:
        print(f'    [{folder}] origin_h={origin_h:.1f}  t_sec.size={t_sec.size}')

    assert t_sec.size > 0, f'Empty time array from {path}'

    zeta_full = ds.variables['zeta']
    zeta = np.empty((t_sec.size, len(anchor_idx)), dtype=np.float32)
    for j, ni in enumerate(anchor_idx):
        col = zeta_full[:, int(ni)]
        if np.ma.isMaskedArray(col):
            col = col.filled(np.nan)
        zeta[:, j] = np.asarray(col, dtype=np.float32)[finite] if not finite.all() \
                     else np.asarray(col, dtype=np.float32)
    ds.close()
    zeta = np.where(np.abs(zeta) > 100, np.nan, zeta)
    return t_utc_h, zeta


# =============================================================================
# PER-GCM AUGMENT
# =============================================================================
def augment_one_gcm(gcm, tidal_root):
    p       = paths_for(gcm)
    src_h5  = str(p['h5_path'])
    dst_h5  = str(p['h5_hist_hybrid'])

    print(f'\n========== {gcm} (HIST HYBRID) ==========')
    print(f'  Source : {src_h5}')
    print(f'  Target : {dst_h5}')

    if not os.path.exists(src_h5):
        print(f'  SKIP: source missing ({src_h5})')
        return
    if os.path.exists(dst_h5) and os.path.getsize(dst_h5) > 0:
        print(f'  SKIP: target exists ({os.path.getsize(dst_h5)/1e9:.2f} GB)')
        return

    t0 = time.time()
    dst_tmp = dst_h5 + '.tmp'
    if os.path.exists(dst_tmp):
        os.remove(dst_tmp)

    with h5py.File(src_h5, 'r') as fs:
        season_all = fs['season'][:]
        origin_all = fs['origin_utc_h'][:]
        target_all = fs['target']
        anchor_idx = fs['gauge_metadata/anchor_mesh_idx'][:]
        N, H, G    = target_all.shape
        print(f'  Samples: N={N}  Horizons={H}  Gauges={G}')

        tide_at_gauges = np.full((N, H, G), np.nan, dtype=np.float32)
        target_full    = target_all[:]
        print(f'  Loaded target into memory: {target_full.nbytes / 1e9:.2f} GB')

        years = sorted(np.unique(season_all).tolist())
        for k, yr in enumerate(years):
            sample_ids = np.where(season_all == yr)[0]
            yr_n       = len(sample_ids)
            print(f'  Season {yr}: {yr_n} samples — loading tide...')
            try:
                t_utc_h, tide_at = load_tide_series(
                    yr, anchor_idx, tidal_root, verbose=(k == 0))
            except FileNotFoundError as e:
                print(f'    SKIP season (tide file missing): {e}')
                continue

            t_int = np.round(t_utc_h).astype(np.int64)
            t0_int = t_int[0]

            n_hit = 0
            for n in sample_ids:
                origin_h = int(np.round(origin_all[n]))
                for h in range(H):
                    target_h = origin_h + (h + 1)
                    row = target_h - t0_int
                    if 0 <= row < len(t_int) and t_int[row] == target_h:
                        tide_at_gauges[n, h, :] = tide_at[row, :]
                        n_hit += 1
            valid_frac = n_hit / (yr_n * H)
            print(f'    valid fraction = {valid_frac:.4f}')

        target_surge  = target_full - tide_at_gauges
        n_nan_samples = int(np.isnan(target_surge).any(axis=(1, 2)).sum())
        print(f'\n  Samples with any-NaN surge target: {n_nan_samples} / {N}')

        # ── Write hybrid h5 ─────────────────────────────────────────────────
        with h5py.File(dst_tmp, 'w') as fd:
            for k, v in fs.attrs.items():
                fd.attrs[k] = v
            fd.attrs['has_hybrid_targets'] = True
            fd.attrs['tidal_source_dir']   = str(tidal_root)

            def _copy(name, obj):
                if isinstance(obj, h5py.Dataset):
                    src_chunks = obj.chunks
                    fd.create_dataset(name, data=obj[()], chunks=src_chunks)
            fs.visititems(_copy)

            fd.create_dataset('tide_at_gauges', data=tide_at_gauges,
                              chunks=(1, H, G))
            fd.create_dataset('target_surge',   data=target_surge,
                              chunks=(1, H, G))

        # ── Battery sanity check ────────────────────────────────────────────
        gid = fs['gauge_metadata/gauge_id'][:].astype(str)
        if '8518750' in gid:
            bi  = int(np.where(gid == '8518750')[0][0])
            stm = np.nanstd(target_full[:, :, bi])
            srg = np.nanstd(target_surge[:, :, bi])
            tid = np.nanstd(tide_at_gauges[:, :, bi])
            print(f'\n  Battery sanity (std):')
            print(f'    storm tide = {stm:.4f} m')
            print(f'    tide       = {tid:.4f} m')
            print(f'    surge      = {srg:.4f} m  (should be << tide)')

    os.replace(dst_tmp, dst_h5)
    print(f'  Wrote  : {dst_h5}  ({os.path.getsize(dst_h5)/1e9:.2f} GB, '
          f'{(time.time()-t0)/60:.1f} min)')


def main():
    print(f'Building HIST HYBRID HDF5 for {len(GCMS)} GCMs: {GCMS}')
    print(f'Tide source (shared): {TIDAL_HIST_DIR}')
    for gcm in GCMS:
        augment_one_gcm(gcm, TIDAL_HIST_DIR)
    print('\nAll GCM hist hybrid builds complete.')


if __name__ == '__main__':
    main()
