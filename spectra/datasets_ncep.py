"""
datasets_ncep.py
================
Hybrid dataset:
  forcing        [5, N_roi_nodes, 5]   atmospheric forcing graph (unchanged)
  m2_phasor      [2]                   universal M2 sin/cos at forecast origin
  tide_at_gauges [12, 49]              tide-only ADCIRC at prediction times
  target_storm   [12, 49]              storm tide (loss is computed on this)
  target_surge   [12, 49]              surge (residual; model output target)
  season         scalar
"""
import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
OUTPUT_DIR    = str(paths.OUTPUT_DIR)
H5_PATH       = os.path.join(OUTPUT_DIR, 'pact_dataset_ncep_hybrid.h5')
NORM_PATH     = os.path.join(OUTPUT_DIR, 'normalization_spectra.npz')
STATIC_PATH   = os.path.join(OUTPUT_DIR, 'static_features.npz')

TRAIN_YEARS = list(range(1979, 2006))
VAL_YEARS   = list(range(2006, 2011))
TEST_YEARS  = list(range(2011, 2015))


def load_static_metadata(h5_path=H5_PATH):
    """Same as original; includes gauge meta + forcing graph structure."""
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
    """Load coastal static graph + per-gauge static features."""
    d = np.load(path)
    return {
        # Static-graph node features (used by static GNN encoder)
        'node_lat'         : d['node_lat'],
        'node_lon'         : d['node_lon'],
        'node_depth'       : d['node_depth'],
        'node_coast_dist'  : d['node_coast_dist'],
        'node_shelf50_dist': d['node_shelf50_dist'],
        'node_depth_grad'  : d['node_depth_grad'],
        'edge_index'       : d['edge_index'],
        # Per-gauge features (used in station_meta)
        'gauge_static_idx' : d['gauge_static_idx'],
        'gauge_depth'      : d['gauge_depth'],
        'gauge_shelf50_dist': d['gauge_shelf50_dist'],
        'gauge_depth_grad' : d['gauge_depth_grad'],
        # coast_dist intentionally NOT exposed per-gauge (Option A — useless at gauges)
    }


class SpectraHybridDataset(Dataset):
    SPLIT_YEARS = {'train': TRAIN_YEARS, 'val': VAL_YEARS, 'test': TEST_YEARS}

    def __init__(self, split, h5_path=H5_PATH, norm_path=NORM_PATH,
                 node_lat=None, node_lon=None, drop_nan_targets=True):
        assert split in self.SPLIT_YEARS
        self.split   = split
        self.h5_path = h5_path
        self._h5     = None

        with h5py.File(h5_path, 'r') as f:
            season   = f['season'][:]
            split_mask = np.isin(season, self.SPLIT_YEARS[split])
            indices  = np.where(split_mask)[0]
            if drop_nan_targets:
                # Drop samples whose surge target has any NaN (out-of-tide coverage)
                ts = f['target_surge']
                bad = np.zeros(len(indices), dtype=bool)
                # Read in chunks to avoid loading everything at once
                CHUNK = 1024
                for i in range(0, len(indices), CHUNK):
                    sl = indices[i:i+CHUNK]
                    bad[i:i+CHUNK] = np.isnan(ts[sl]).any(axis=(1, 2))
                indices = indices[~bad]
                if bad.any():
                    print(f'  [{split}] dropped {bad.sum()} samples with NaN surge target')
            self.indices = indices
            self.seasons = season[indices].astype(np.int32)

        d = np.load(norm_path)
        self.forcing_mean = d['forcing_mean'].astype(np.float32)
        self.forcing_std  = d['forcing_std'].astype(np.float32)
        self.forcing_std  = np.where(self.forcing_std < 1e-6, 1.0, self.forcing_std)

        if node_lat is None or node_lon is None:
            with h5py.File(h5_path, 'r') as f:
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

        forcing_uvP    = self._h5['forcing'][idx]                       # [5, N, 3]
        target_storm   = self._h5['target'][idx]                        # [12, 49]
        target_surge   = self._h5['target_surge'][idx]                  # [12, 49]
        tide_at_gauges = self._h5['tide_at_gauges'][idx]                # [12, 49]
        m2_phasor      = self._h5['m2_phasor'][idx]                     # [2]

        forcing_uvP = (forcing_uvP - self.forcing_mean) / self.forcing_std
        N = forcing_uvP.shape[1]
        latlon = np.stack([self.node_lat_n, self.node_lon_n], axis=-1)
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
