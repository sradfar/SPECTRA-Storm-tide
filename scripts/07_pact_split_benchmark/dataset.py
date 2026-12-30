"""
dataset.py — standalone data pipeline for the matched SPECTRA runs.

Eagerly loads the H5 once (all 5 snapshots, all 49 gauges, first N_HORIZONS
surge horizons, M2 phasor) and serves per-split index views. Preprocessing
matches the final pipeline: pressure spatial-mean centering (optional),
train-only z-score for [u, v, p'], node lat/lon channels scaled to [-1, 1],
8-D station metadata (lat, lon, M2 amp, M2 sin, M2 cos, log depth, shelf50
dist, depth gradient) z-scored, 6-D static coastal node features with the
sparse static graph from static_features.npz. Samples with any non-finite
forcing or surge target are dropped (this removes the Nov-1-masked origins).
"""
import numpy as np
import h5py
import torch

import config as C


def load_all(log=print):
    with h5py.File(C.H5_PATH, 'r') as f:
        season = f['season'][:].astype(int)
        forcing = f['forcing'][:, :, :, :3].astype(np.float32)  # [N,5,176,3]
        surge = f['target_surge'][:, :C.N_HORIZONS, :].astype(np.float32)
        m2 = f['m2_phasor'][:].astype(np.float32)               # [N,2]
        node_lat = f['forcing_node_lat'][:].astype(np.float64)
        node_lon = f['forcing_node_lon'][:].astype(np.float64)
        forc_edge = f['forcing_edge_index'][:]
        g = f['gauge_metadata']
        gauge = dict(
            gauge_id=g['gauge_id'][:].astype(str),
            name=g['name'][:].astype(str),
            lat=g['lat'][:].astype(np.float64),
            lon=g['lon'][:].astype(np.float64),
            M2_amplitude=g['M2_amplitude'][:].astype(np.float64),
            M2_phase_sin=g['M2_phase_sin'][:].astype(np.float64),
            M2_phase_cos=g['M2_phase_cos'][:].astype(np.float64),
        )
    log(f'  H5: forcing {forcing.shape}, surge {surge.shape}, '
        f'seasons {season.min()}-{season.max()}')

    if C.CENTER_PRESSURE:
        p = forcing[..., 2]
        forcing[..., 2] = p - p.mean(axis=2, keepdims=True)

    masks = {'train': np.isin(season, C.TRAIN_YEARS),
             'val':   np.isin(season, C.VAL_YEARS),
             'test':  np.isin(season, C.TEST_YEARS)}
    finite = (np.isfinite(forcing).all(axis=(1, 2, 3))
              & np.isfinite(surge).all(axis=(1, 2))
              & np.isfinite(m2).all(axis=1))

    tr = masks['train'] & finite
    mu = forcing[tr].mean(axis=(0, 1, 2))
    sd = forcing[tr].std(axis=(0, 1, 2))
    sd[sd < 1e-12] = 1.0
    forcing = (forcing - mu[None, None, None, :]) / sd[None, None, None, :]
    log(f'  forcing train stats: mean={mu}, std={sd}')

    lat_n = ((node_lat - node_lat.mean())
             / (np.ptp(node_lat) / 2 + 1e-12)).astype(np.float32)
    lon_n = ((node_lon - node_lon.mean())
             / (np.ptp(node_lon) / 2 + 1e-12)).astype(np.float32)
    stat_ch = np.stack([lat_n, lon_n], axis=1)            # [176, 2]

    idx = {}
    for name, m in masks.items():
        sel = np.where(m & finite)[0]
        idx[name] = sel
        log(f'  split {name}: {len(sel)} samples '
            f'({m.sum() - len(sel)} dropped non-finite)')

    # per-gauge tail thresholds from train sample-window peaks
    trg = surge[idx['train']]
    peaks = trg.max(axis=1)                               # [n_train, 49]
    tail_thr = np.quantile(peaks, 1.0 - C.TAIL_FRACTION, axis=0)
    log(f'  tail thresholds (m): median {np.median(tail_thr):.3f} '
        f'range [{tail_thr.min():.3f}, {tail_thr.max():.3f}]')

    # optional per-gauge target normalization (train stats)
    if C.TARGET_NORMALIZE:
        t_mu = trg.mean(axis=(0, 1))                      # [49]
        t_sd = trg.std(axis=(0, 1))
        t_sd[t_sd < 1e-8] = 1.0
        log(f'  target normalization: per-gauge z-score '
            f'(sd median {np.median(t_sd):.3f})')
    else:
        t_mu = np.zeros(49, dtype=np.float32)
        t_sd = np.ones(49, dtype=np.float32)

    static = np.load(C.STATIC_PATH)
    s_lat = static['node_lat']; s_lon = static['node_lon']
    s_dep = static['node_depth']; s_cd = static['node_coast_dist']
    s_sh = static['node_shelf50_dist']; s_gr = static['node_depth_grad']
    def _z(a):
        a = np.where(np.isnan(a), np.nanmean(a), a)
        return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)
    s_logd = np.log1p(np.maximum(s_dep, 0))
    static_feat = np.stack([
        ((s_lat - s_lat.mean()) / (np.ptp(s_lat) / 2 + 1e-6)).astype(np.float32),
        ((s_lon - s_lon.mean()) / (np.ptp(s_lon) / 2 + 1e-6)).astype(np.float32),
        ((s_logd - s_logd.mean()) / (s_logd.std() + 1e-6)).astype(np.float32),
        _z(s_cd), _z(s_sh), _z(s_gr)], axis=1)

    lat_g = gauge['lat']; lon_g = gauge['lon']
    m2a = gauge['M2_amplitude']
    logd_g = np.log1p(np.maximum(static['gauge_depth'], 0))
    station_meta = np.stack([
        (lat_g - lat_g.mean()) / (np.ptp(lat_g) / 2 + 1e-6),
        (lon_g - lon_g.mean()) / (np.ptp(lon_g) / 2 + 1e-6),
        np.nan_to_num((m2a - np.nanmean(m2a)) / (np.nanstd(m2a) + 1e-6)),
        np.nan_to_num(gauge['M2_phase_sin']),
        np.nan_to_num(gauge['M2_phase_cos']),
        (logd_g - logd_g.mean()) / (logd_g.std() + 1e-6),
        _z(static['gauge_shelf50_dist']),
        _z(static['gauge_depth_grad']),
    ], axis=1).astype(np.float32)
    # reduced 3-D descriptor [lat, lon, M2 amplitude] when configured
    meta_dims = getattr(C, 'STATION_META_DIMS', 8)
    if meta_dims == 3:
        station_meta = station_meta[:, :3].copy()
    log(f'  station descriptor: {station_meta.shape[1]}-D')

    return dict(forcing=forcing, surge=surge, m2=m2, idx=idx,
                stat_ch=stat_ch, forc_edge=forc_edge,
                static_edge=static['edge_index'],
                static_feat=static_feat, station_meta=station_meta,
                tail_thr=tail_thr.astype(np.float32),
                t_mu=t_mu.astype(np.float32), t_sd=t_sd.astype(np.float32),
                gauge=gauge, n_forc_nodes=forcing.shape[2],
                n_static_nodes=static_feat.shape[0])


def batches(data, split, batch_size, shuffle, seed=None):
    """Yields (forcing_full [b,5,176,5], m2 [b,2], surge_gh [b,49,H])."""
    sel = data['idx'][split]
    order = np.arange(len(sel))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    stat = data['stat_ch']                            # [176, 2]
    for s in range(0, len(sel), batch_size):
        b = sel[order[s:s + batch_size]]
        dyn = data['forcing'][b]                      # [n, 5, 176, 3]
        n, t, nn, _ = dyn.shape
        st = np.broadcast_to(stat[None, None, :, :], (n, t, nn, 2))
        x = np.concatenate([st, dyn], axis=3)
        y = data['surge'][b].transpose(0, 2, 1)       # [n, 49, H]
        yield (torch.from_numpy(np.ascontiguousarray(x)),
               torch.from_numpy(data['m2'][b]),
               torch.from_numpy(np.ascontiguousarray(y)))
