"""
datasets_gcm.py
===============
Hybrid SPECTRA dataset. Used by both the NCEP run (default kwargs, hardcoded
H5_PATH/NORM_PATH) and the per-GCM runs (explicit h5_path, norm_path,
years passed in).

Yields per sample:
    forcing        : [5, N_nodes_roi, 5]   (lat, lon, u10, frozen, P_anom)
    m2_phasor      : [2]                    sin, cos of M2 phase at forecast origin
    target_storm   : [12, 49]               storm tide (m)
    target_surge   : [12, 49]               surge = storm_tide - tide_at_gauges
    tide_at_gauges : [12, 49]               tide-only ADCIRC at prediction times
    season         : int

Backward-compatible: spectra.training for NCEP keeps working
unchanged (defaults to H5_PATH, NORM_PATH, SPLIT_YEARS).

Per-GCM usage: pass explicit h5_path, norm_path, years.
"""
import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
from spectra import paths

# =============================================================================
# NCEP DEFAULTS (kept for backward compat with spectra.training)
# =============================================================================
OUTPUT_DIR  = str(paths.OUTPUT_DIR)
H5_PATH     = os.path.join(OUTPUT_DIR, 'pact_dataset_ncep_hybrid.h5')
NORM_PATH   = os.path.join(OUTPUT_DIR, 'normalization_spectra.npz')
STATIC_PATH = os.path.join(OUTPUT_DIR, 'static_features.npz')

TRAIN_YEARS = list(range(1979, 2006))
VAL_YEARS   = list(range(2006, 2011))
TEST_YEARS  = list(range(2011, 2015))


# =============================================================================
# STATIC METADATA HELPERS
# =============================================================================
def load_static_metadata(h5_path=H5_PATH):
    """Load gauge metadata and forcing graph structure."""
    with h5py.File(h5_path, 'r') as f:
        meta = {
            'node_lat'   : f['forcing_node_lat'][:],
            'node_lon'   : f['forcing_node_lon'][:],
            'edge_index' : f['forcing_edge_index'][:],
            'n_nodes_roi': int(f.attrs['n_nodes_roi']),
            'n_lat_roi'  : int(f.attrs['n_lat_roi']),
            'n_lon_roi'  : int(f.attrs['n_lon_roi']),
            'n_snapshots': int(f.attrs['n_snapshots']),
            'forecast_horizon_h': int(f.attrs['forecast_horizon_h']),
        }
        g = f['gauge_metadata']
        meta['gauge'] = {
            'gauge_id'    : g['gauge_id'][:].astype(str),
            'name'        : g['name'][:].astype(str),
            'state'       : g['state'][:].astype(str),
            'lat'         : g['lat'][:],
            'lon'         : g['lon'][:],
            'M2_amplitude': g['M2_amplitude'][:],
            'M2_phase_sin': g['M2_phase_sin'][:],
            'M2_phase_cos': g['M2_phase_cos'][:],
        }
        meta['n_gauges'] = len(meta['gauge']['lat'])
    return meta


def load_static_features(path=STATIC_PATH):
    """Load coastal static graph + per-gauge static features (GCM-independent)."""
    d = np.load(path)
    return {
        'node_lat'         : d['node_lat'],
        'node_lon'         : d['node_lon'],
        'node_depth'       : d['node_depth'],
        'node_coast_dist'  : d['node_coast_dist'],
        'node_shelf50_dist': d['node_shelf50_dist'],
        'node_depth_grad'  : d['node_depth_grad'],
        'edge_index'       : d['edge_index'],
        'gauge_static_idx' : d['gauge_static_idx'],
        'gauge_depth'      : d['gauge_depth'],
        'gauge_shelf50_dist': d['gauge_shelf50_dist'],
        'gauge_depth_grad' : d['gauge_depth_grad'],
    }


# =============================================================================
# DATASET
# =============================================================================
class SpectraHybridDataset(Dataset):
    """
    Hybrid SPECTRA dataset for storm-tide prediction with reattached tide.

    NCEP usage (unchanged):
        SpectraHybridDataset('train', node_lat=..., node_lon=...)

    Per-GCM usage:
        SpectraHybridDataset('train',
                             h5_path=p['h5_hist_hybrid'],
                             norm_path=p['norm_path'],
                             years=split['train_years'],
                             node_lat=..., node_lon=...)

    For PACT future_period test split, pass h5_path=p['h5_future_hybrid']
    and years=[2070..2099]; the caller decides which h5 to read test from.
    """
    SPLIT_YEARS = {'train': TRAIN_YEARS, 'val': VAL_YEARS, 'test': TEST_YEARS}

    def __init__(self, split, h5_path=H5_PATH, norm_path=NORM_PATH,
                 years=None,
                 node_lat=None, node_lon=None, drop_nan_targets=True):
        assert split in self.SPLIT_YEARS
        self.split   = split
        self.h5_path = str(h5_path)
        self._h5     = None

        # Allow per-GCM override of SPLIT_YEARS via `years` kwarg
        years_to_use = years if years is not None else self.SPLIT_YEARS[split]

        with h5py.File(self.h5_path, 'r') as f:
            season = f['season'][:]
            if len(years_to_use) == 0:
                indices = np.array([], dtype=np.int64)
            else:
                split_mask = np.isin(season, years_to_use)
                indices    = np.where(split_mask)[0]

            if drop_nan_targets and len(indices) > 0 and 'target_surge' in f:
                ts = f['target_surge']
                bad = np.zeros(len(indices), dtype=bool)
                CHUNK = 1024
                for i in range(0, len(indices), CHUNK):
                    sl = indices[i:i+CHUNK]
                    bad[i:i+CHUNK] = np.isnan(ts[sl]).any(axis=(1, 2))
                indices = indices[~bad]
                if bad.any():
                    print(f'  [{split}] dropped {bad.sum()} samples with NaN surge target')
            self.indices = indices
            self.seasons = season[self.indices].astype(np.int32)

        d = np.load(str(norm_path))
        self.forcing_mean = d['forcing_mean'].astype(np.float32)
        self.forcing_std  = d['forcing_std'].astype(np.float32)
        self.forcing_std  = np.where(self.forcing_std < 1e-6, 1.0, self.forcing_std)

        if node_lat is None or node_lon is None:
            with h5py.File(self.h5_path, 'r') as f:
                node_lat = f['forcing_node_lat'][:]
                node_lon = f['forcing_node_lon'][:]
        self.node_lat_n = ((node_lat - node_lat.mean()) /
                           (np.ptp(node_lat) / 2 + 1e-6)).astype(np.float32)
        self.node_lon_n = ((node_lon - node_lon.mean()) /
                           (np.ptp(node_lon) / 2 + 1e-6)).astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, 'r')

    def __getitem__(self, i):
        self._ensure_open()
        idx = int(self.indices[i])

        forcing_uvP    = self._h5['forcing'][idx]
        target_storm   = self._h5['target'][idx]
        target_surge   = self._h5['target_surge'][idx]
        tide_at_gauges = self._h5['tide_at_gauges'][idx]
        m2_phasor      = self._h5['m2_phasor'][idx]

        forcing_uvP = (forcing_uvP - self.forcing_mean) / self.forcing_std

        N = forcing_uvP.shape[1]
        latlon   = np.stack([self.node_lat_n, self.node_lon_n], axis=-1)
        latlon_t = np.broadcast_to(latlon[None, :, :], (forcing_uvP.shape[0], N, 2))
        forcing_full = np.concatenate([latlon_t, forcing_uvP], axis=-1).astype(np.float32)

        return {
            'forcing'       : torch.from_numpy(forcing_full),
            'm2_phasor'     : torch.from_numpy(m2_phasor.astype(np.float32)),
            'target_storm'  : torch.from_numpy(target_storm.astype(np.float32)),
            'target_surge'  : torch.from_numpy(target_surge.astype(np.float32)),
            'tide_at_gauges': torch.from_numpy(tide_at_gauges.astype(np.float32)),
            'season'        : int(self.seasons[i]),
        }
