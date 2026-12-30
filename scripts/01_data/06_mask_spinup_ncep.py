"""
06_mask_spinup_ncep.py — trim each season to the PACT window (Nov 1 onward) in
pact_dataset_ncep_hybrid.h5.

Why: the ADCIRC storm-tide runs start ~Oct 25/26 with a cold-start tidal
spin-up; the subtracted tide series is already fully spun up, so the surge
residual = storm_tide - tide is corrupted for the first ~2-3 days of every
1979-2004 season (fake anti-phase surge up to +-1.3 m, largest at high-tide
gauges). PACT defines its season as Nov 1 - Mar 31. Masking every origin
before Nov 1 (a) removes the spin-up artifact with margin and (b) aligns the
window to PACT for all seasons. Applied to ALL seasons so every year has an
identical calendar window (clean early-Nov days on 2005+ seasons cost nothing).

origin_utc_h epoch is 1970-01-01 (verified: season-1979 first origin
86040 h = 1979-10-26 00:00). The boundary is computed per season label as
Nov 1 of that label year.

Fix: set target and target_surge to NaN for origins before Nov 1. Every
loader drops non-finite target rows, so masked samples leave train/val/test.

Safety:
  * DRY_RUN=True reports only, modifies nothing.
  * A real run first writes a timestamped .npz backup of every modified row.

Run on a login node:
    python 06_mask_spinup_ncep.py     # DRY_RUN=True first, then False
"""
import time
import datetime as dt
from pathlib import Path

import numpy as np
import h5py
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
H5_PATH = paths.OUTPUT_DIR / 'pact_dataset_ncep_hybrid.h5'

EPOCH        = dt.datetime(1970, 1, 1)   # origin_utc_h reference (verified)
WINDOW_START = (11, 1)                   # (month, day): keep origins >= Nov 1
APPLY_SEASONS = None                     # None = all seasons; or e.g.
                                         # tuple(range(1979, 2005))
DRY_RUN      = False
# =============================================================================


def nov1_hours(season_label_year):
    """Hours from EPOCH to Nov 1 00:00 of the season's start (label) year."""
    boundary = dt.datetime(season_label_year, WINDOW_START[0], WINDOW_START[1])
    return (boundary - EPOCH).total_seconds() / 3600.0


def main():
    mode = 'r' if DRY_RUN else 'r+'
    with h5py.File(H5_PATH, mode) as f:
        season = f['season'][:].astype(int)
        tut = f['origin_utc_h'][:].astype(np.float64)

        mask = np.zeros(len(season), dtype=bool)
        seasons = sorted(set(season.tolist()))
        if APPLY_SEASONS is not None:
            seasons = [s for s in seasons if s in APPLY_SEASONS]

        print(f'{"DRY RUN — " if DRY_RUN else ""}masking origins before '
              f'Nov 1 (per season label year)')
        for yr in seasons:
            m_yr = season == yr
            if not m_yr.any():
                continue
            bnd = nov1_hours(yr)
            m = m_yr & (tut < bnd)
            mask |= m
            t0 = tut[m_yr].min()
            start_str = (EPOCH + dt.timedelta(hours=float(t0))).strftime('%b %d')
            print(f'  {yr}: start {start_str}, {m.sum():2d} origins masked '
                  f'(of {m_yr.sum()})')

        idx = np.where(mask)[0]
        print(f'TOTAL: {len(idx)} origins '
              f'({100.0 * len(idx) / len(season):.2f}% of dataset)')

        if DRY_RUN:
            print('\nDRY RUN complete — nothing modified. '
                  'Set DRY_RUN = False to apply.')
            return

        stamp = time.strftime('%Y%m%d_%H%M%S')
        backup = H5_PATH.with_name(
            H5_PATH.stem + f'_nov1_trim_backup_{stamp}.npz')
        srt = np.sort(idx)
        np.savez_compressed(
            backup, row_index=srt,
            target=f['target'][srt], target_surge=f['target_surge'][srt])
        print(f'Backup written: {backup.name}')

        for key in ('target', 'target_surge'):
            ds = f[key]
            for i in srt:
                ds[i] = np.nan
        f.flush()

        chk = f['target_surge'][srt[:5]]
        assert np.isnan(chk).all(), 'verification failed'
        print(f'Patched {len(idx)} rows in target and target_surge. '
              f'Verification OK.')
        print('Restore by writing backup["target"]/["target_surge"] back at '
              'backup["row_index"].')


if __name__ == '__main__':
    main()
