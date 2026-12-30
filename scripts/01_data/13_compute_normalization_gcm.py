"""
13_compute_normalization_gcm.py
===============================
Compute norm stats + per-gauge tail thresholds for every (GCM, split) pair.

UPDATED for hybrid pipeline:
  - Reads pact_{GCM}_hist_hybrid.h5 (NOT pact_{GCM}_hist.h5)
  - Target normalization + tail thresholds are still computed on `target`
    (storm tide), matching the NCEP training contract (loss is on storm tide
    after surge+tide reattachment)
  - Forcing normalization unchanged (forcing field is identical in hybrid h5)

For each GCM and each split:
  - Skip if norm_{GCM}_{split}.npz already exists
  - Else: read hybrid HDF5, mask to that split's train_years, compute
    Welford forcing stats, target stats, per-gauge 95th-percentile peak,
    write atomically.

Stats are always computed on the training subset of the respective split,
which lives in the historical hybrid h5 for both PACT splits.
"""

import os
import sys
import numpy as np
import h5py


from spectra.config import GCMS, SPLITS, paths_for


TAIL_RHO = 0.05
BATCH    = 256


def compute_one(gcm, split):
    p           = paths_for(gcm, split['name'])
    h5_path     = str(p['h5_hist_hybrid'])    # <- UPDATED: hybrid h5
    norm_path   = str(p['norm_path'])
    train_years = split['train_years']

    print(f'\n---- {gcm} / {split["name"]} ----')
    print(f'  HDF5      : {h5_path}')
    print(f'  NormPath  : {norm_path}')
    print(f'  TrainYrs  : {train_years[0]}-{train_years[-1]+1} ({len(train_years)})')

    # SKIP IF ALREADY COMPLETE
    if os.path.exists(norm_path) and os.path.getsize(norm_path) > 0:
        print(f'  SKIP: {norm_path} exists')
        return

    if not os.path.exists(h5_path):
        print(f'  SKIP: hybrid HDF5 not found (run build_pact_dataset_per_gcm_hybrid.py first)')
        return

    with h5py.File(h5_path, 'r') as f:
        season     = f['season'][:]
        train_mask = np.isin(season, train_years)
        n_train    = int(train_mask.sum())
        print(f'  Samples   : total={len(season)}  train={n_train}')

        if n_train == 0:
            print(f'  SKIP: no training samples for split={split["name"]}')
            return

        # Drop training samples with NaN surge target (out-of-tide coverage)
        if 'target_surge' in f:
            ts = f['target_surge']
            train_indices_all = np.where(train_mask)[0]
            bad = np.zeros(len(train_indices_all), dtype=bool)
            CHUNK = 1024
            for i in range(0, len(train_indices_all), CHUNK):
                sl = train_indices_all[i:i+CHUNK]
                bad[i:i+CHUNK] = np.isnan(ts[sl]).any(axis=(1, 2))
            train_indices = train_indices_all[~bad]
            if bad.any():
                print(f'  Dropped {bad.sum()} train samples with NaN surge target')
        else:
            train_indices = np.where(train_mask)[0]
        n_train = len(train_indices)

        forcing = f['forcing']
        N_feat  = forcing.shape[-1]

        # Forcing Welford
        n_acc = 0
        mean  = np.zeros(N_feat, dtype=np.float64)
        M2    = np.zeros(N_feat, dtype=np.float64)
        for start in range(0, n_train, BATCH):
            idx    = train_indices[start:start + BATCH]
            x_flat = forcing[idx].astype(np.float64).reshape(-1, N_feat)
            n_new  = x_flat.shape[0]
            for f_i in range(N_feat):
                vals       = x_flat[:, f_i]
                n_acc_f    = n_acc + n_new
                delta      = vals - mean[f_i]
                mean[f_i] += delta.sum() / n_acc_f
                delta2     = vals - mean[f_i]
                M2[f_i]   += (delta * delta2).sum()
            n_acc += n_new
        std = np.sqrt(M2 / (n_acc - 1))
        print(f'  forcing_mean = {mean}')
        print(f'  forcing_std  = {std}')

        # Target stats + per-gauge peaks (on storm tide = `target`)
        target   = f['target']
        N_gauges = target.shape[-1]

        n_t_acc = 0; mean_t = 0.0; M2_t = 0.0
        gauge_peaks = np.zeros((n_train, N_gauges), dtype=np.float32)
        write_pos = 0

        for start in range(0, n_train, BATCH):
            idx = train_indices[start:start + BATCH]
            y   = target[idx]
            B   = y.shape[0]

            vals      = y.astype(np.float64).reshape(-1)
            n_new     = vals.size
            n_t_acc_n = n_t_acc + n_new
            delta     = vals - mean_t
            mean_t   += delta.sum() / n_t_acc_n
            delta2    = vals - mean_t
            M2_t     += (delta * delta2).sum()
            n_t_acc   = n_t_acc_n

            gauge_peaks[write_pos:write_pos + B] = y.max(axis=1)
            write_pos += B

        std_t  = float(np.sqrt(M2_t / (n_t_acc - 1)))
        mean_t = float(mean_t)
        tail_threshold = np.quantile(gauge_peaks, 1.0 - TAIL_RHO, axis=0).astype(np.float32)
        print(f'  target_mean={mean_t:.4f} m  target_std={std_t:.4f} m')
        print(f'  tail tau: min={tail_threshold.min():.3f} '
              f'median={np.median(tail_threshold):.3f} '
              f'max={tail_threshold.max():.3f}')

    tmp = norm_path + '.tmp'
    np.savez(
        tmp,
        forcing_mean   = mean.astype(np.float32),
        forcing_std    = std.astype(np.float32),
        target_mean    = np.float32(mean_t),
        target_std     = np.float32(std_t),
        tail_threshold = tail_threshold,
        threshold_rho  = np.float32(TAIL_RHO),
        train_seasons  = np.array(train_years, dtype=np.int32),
        gcm            = np.array(gcm),
        split          = np.array(split['name']),
        source_h5      = np.array(h5_path),
    )
    saved_tmp = tmp if tmp.endswith('.npz') else tmp + '.npz'
    os.replace(saved_tmp, norm_path)
    print(f'  Wrote     : {norm_path}')


def main():
    print(f'Computing norms for {len(GCMS)} GCMs x {len(SPLITS)} splits = '
          f'{len(GCMS) * len(SPLITS)} files')
    for gcm in GCMS:
        for split in SPLITS:
            compute_one(gcm, split)
    print('\nAll norms complete.')


if __name__ == '__main__':
    main()
