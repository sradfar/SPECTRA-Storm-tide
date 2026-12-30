"""
config.py
=========
Static catalog for per-GCM SPECTRA runs, matching PACT paper splits.

Exports:
    GCMS                       list of 9 GCMs (NCEP excluded - already done)
    SPLITS                     list of 2 split dicts (future_period, past_only)
    BASE_DIR, CMIP6_BASE       root paths
    TIDAL_HIST_DIR             /Tidal/         (historical tide-only ADCIRC)
    TIDAL_FUTURE_DIR           /Tidal/Future/  (future     tide-only ADCIRC)
    paths_for(gcm, split=None) helper returning all paths for a (gcm, split) pair

PACT paper splits:
    future_period: train 1979-2008 (30y) / val 2009-2014 (6y) / test 2070-2099 (30y, FUTURE)
    past_only    : train 1979-2000 (22y) / val 2001-2007 (7y) / test 2008-2014 (7y, hist)

Each split dict carries `test_source` in {'hist', 'future'} so the loader
knows which h5 to read for the test set.

Pipeline (each script idempotent, skip-if-exists):
    python 10_build_gcm_dataset_future.py     # 9 future raw h5
    python 11_attach_tide_gcm_historical.py        # 9 hist hybrid h5
    python 12_attach_tide_gcm_future.py # 9 future hybrid h5
    python 13_compute_normalization_gcm.py            # 18 norm files
    python train_spectra.py                            # 18 trainings
"""

from pathlib import Path
from spectra import paths


# =============================================================================
# CATALOG
# =============================================================================
BASE_DIR   = paths.OUTPUT_DIR
CMIP6_BASE = paths.ADCIRC_CMIP6_DIR

# Tide-only ADCIRC runs - shared across all GCMs (astronomical, GCM-independent)
TIDAL_HIST_DIR   = paths.ADCIRC_TIDE_DIR
TIDAL_FUTURE_DIR = paths.ADCIRC_TIDE_DIR / 'Future'

GCMS = ['MRI', 'MPI', 'MIROC', 'AWI',
        'CNRM', 'BCC', 'IPSL', 'EC_Earth']

SPLITS = [
    {
        'name'       : 'future_period',
        'train_years': list(range(1979, 2009)),   # 1979-2008 (30) - PACT train
        'val_years'  : list(range(2009, 2015)),   # 2009-2014 (6)  - PACT val
        'test_years' : list(range(2070, 2100)),   # 2070-2099 (30) - PACT test (FUTURE)
        'test_source': 'future',                  # test reads from h5_future_hybrid
    },
    {
        'name'       : 'past_only',
        'train_years': list(range(1979, 2001)),   # 1979-2000 (22)
        'val_years'  : list(range(2001, 2008)),   # 2001-2007 (7)
        'test_years' : list(range(2008, 2015)),   # 2008-2014 (7)
        'test_source': 'hist',                    # test reads from h5_hist_hybrid
    },
]


# =============================================================================
# HELPERS
# =============================================================================
def _find_subdir(parent: Path, *candidates) -> Path:
    """First existing subdir matching any candidate (case-insensitive);
       fallback to parent/candidates[0]."""
    if parent.exists():
        actual = {d.name.lower(): d for d in parent.iterdir() if d.is_dir()}
        for c in candidates:
            if c.lower() in actual:
                return actual[c.lower()]
    return parent / candidates[0]


def get_split(split_name):
    for s in SPLITS:
        if s['name'] == split_name:
            return s
    raise ValueError(f'Unknown split: {split_name!r}')


def paths_for(gcm, split_name=None):
    """
    Return path dict for a (gcm, split) pair.

    Always present:
        h5_path             pact_{gcm}_hist.h5            (existing, non-hybrid)
        h5_hist_hybrid      pact_{gcm}_hist_hybrid.h5     (NEW - hist + tide/surge)
        h5_future           pact_{gcm}_future.h5          (NEW - future raw)
        h5_future_hybrid    pact_{gcm}_future_hybrid.h5   (NEW - future + tide/surge)
        hist_dir            Historical/ or historical/ under CMIP6_BASE/{gcm}/
        future_dir          Future/ or future/ under CMIP6_BASE/{gcm}/
        tidal_hist_dir      TIDAL_HIST_DIR
        tidal_future_dir    TIDAL_FUTURE_DIR

    Present when split_name is given:
        norm_path, run_dir, train_files, test_source
    """
    out = {
        'gcm'             : gcm,
        'h5_path'         : BASE_DIR / f'pact_{gcm}_hist.h5',
        'h5_hist_hybrid'  : BASE_DIR / f'pact_{gcm}_hist_hybrid.h5',
        'h5_future'       : BASE_DIR / f'pact_{gcm}_future.h5',
        'h5_future_hybrid': BASE_DIR / f'pact_{gcm}_future_hybrid.h5',
        'hist_dir'        : _find_subdir(CMIP6_BASE / gcm, 'Historical', 'historical'),
        'future_dir'      : _find_subdir(CMIP6_BASE / gcm, 'Future', 'future'),
        'tidal_hist_dir'  : TIDAL_HIST_DIR,
        'tidal_future_dir': TIDAL_FUTURE_DIR,
    }
    if split_name is not None:
        split   = get_split(split_name)
        run_dir = BASE_DIR / f'spectra_{gcm}_{split_name}'

        out['split_name']  = split_name
        out['train_years'] = split['train_years']
        out['val_years']   = split['val_years']
        out['test_years']  = split['test_years']
        out['test_source'] = split['test_source']
        out['norm_path']   = BASE_DIR / f'norm_{gcm}_{split_name}.npz'
        out['run_dir']     = run_dir

        train_files = [
            run_dir / 'best_model.pt',
            run_dir / 'val_per_gauge.csv',
            run_dir / 'val_per_season.csv',
            run_dir / 'val_preds.npz',
            run_dir / 'epoch_log.csv',
        ]
        if len(split['test_years']) > 0:
            train_files += [
                run_dir / 'test_per_gauge.csv',
                run_dir / 'test_per_season.csv',
                run_dir / 'test_preds.npz',
            ]
        out['train_files'] = train_files
    return out


def folder_complete(required_files):
    """True iff every required path exists and is non-empty."""
    return all(p.exists() and p.stat().st_size > 0 for p in required_files)


if __name__ == '__main__':
    print(f'GCMS   : {GCMS}')
    print(f'SPLITS : {[s["name"] for s in SPLITS]}')
    print(f'Matrix : {len(GCMS) * len(SPLITS)} (gcm, split) combos\n')
    print(f'Tidal hist  : {TIDAL_HIST_DIR}')
    print(f'Tidal future: {TIDAL_FUTURE_DIR}\n')
    for gcm in GCMS:
        for s in SPLITS:
            p = paths_for(gcm, s['name'])
            print(f'  {gcm:>8s} / {s["name"]:<14s}  '
                  f'test_source={p["test_source"]:<6s} '
                  f'run_dir={p["run_dir"].name}')
