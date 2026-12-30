"""
08_compute_normalization_ncep.py
================================
One-time preprocessing — computes normalization statistics and gauge-stratified
tail thresholds from the SPECTRA training samples in pact_dataset_ncep.h5.

Outputs
-------
{OUTPUT_DIR}/normalization_spectra.npz with keys:
    forcing_mean    : [3]      per-feature mean (u10, frozen, P_anom)
    forcing_std     : [3]      per-feature std
    target_mean     : scalar   storm tide mean (for output bias init)
    target_std      : scalar   storm tide std
    tail_threshold  : [49]     per-gauge 95th-percentile peak from training
    threshold_rho   : scalar   the rho used (default 0.05)
    train_seasons   : list     seasons used to compute stats

Run on the login node (~30 seconds for ~16k training samples).
"""

import os
import sys
import numpy as np
import h5py
from spectra import paths



# =============================================================================
# CONFIG
# =============================================================================
OUTPUT_DIR  = str(paths.OUTPUT_DIR)
H5_PATH     = os.path.join(OUTPUT_DIR, 'pact_dataset_ncep.h5')
OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'normalization_spectra.npz')

TRAIN_YEARS = list(range(1979, 2006))    # 1979-1980 ... 2005-2006
TAIL_RHO    = 0.05                       # top 5% peak threshold per gauge


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f'Reading: {H5_PATH}')
    with h5py.File(H5_PATH, 'r') as f:
        season       = f['season'][:]
        train_mask   = np.isin(season, TRAIN_YEARS)
        n_total      = len(season)
        n_train      = int(train_mask.sum())
        print(f'  Total samples : {n_total}')
        print(f'  Train samples : {n_train}  (seasons {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)+1})')

        # Forcing: read training samples only, accumulate Welford stats
        # forcing shape: [N, 5, N_nodes, 3]
        forcing = f['forcing']
        N_feat = forcing.shape[-1]
        n_acc  = 0
        mean   = np.zeros(N_feat, dtype=np.float64)
        M2     = np.zeros(N_feat, dtype=np.float64)
        print('Accumulating forcing statistics (Welford, batched) ...')
        BATCH = 256
        train_indices = np.where(train_mask)[0]
        for start in range(0, n_train, BATCH):
            idx       = train_indices[start:start + BATCH]
            x         = forcing[idx].astype(np.float64)        # [B, 5, N, 3]
            x_flat    = x.reshape(-1, N_feat)                  # [B*5*N, 3]
            n_new     = x_flat.shape[0]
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

        # Target: read training samples, compute global mean/std and per-gauge peak
        # target shape: [N, 12_horizons, 49_gauges]
        target = f['target']
        print('Accumulating target statistics + per-gauge peaks ...')

        # Streaming Welford for target (single scalar)
        n_t_acc = 0
        mean_t  = 0.0
        M2_t    = 0.0

        # Per-gauge sample-peaks across all training samples (in memory; small)
        N_gauges = target.shape[-1]
        gauge_peaks = np.zeros((n_train, N_gauges), dtype=np.float32)
        write_pos   = 0

        for start in range(0, n_train, BATCH):
            idx       = train_indices[start:start + BATCH]
            y         = target[idx]                            # [B, 12, 49]
            B         = y.shape[0]

            # Welford update on flattened y
            vals       = y.astype(np.float64).reshape(-1)
            n_new      = vals.size
            n_t_acc_n  = n_t_acc + n_new
            delta      = vals - mean_t
            mean_t    += delta.sum() / n_t_acc_n
            delta2     = vals - mean_t
            M2_t      += (delta * delta2).sum()
            n_t_acc    = n_t_acc_n

            # Per-gauge per-sample peak
            gauge_peaks[write_pos:write_pos + B] = y.max(axis=1)
            write_pos += B

        std_t = float(np.sqrt(M2_t / (n_t_acc - 1)))
        mean_t = float(mean_t)
        print(f'  target_mean  = {mean_t:.4f} m')
        print(f'  target_std   = {std_t:.4f} m')

        # Per-gauge tail threshold = (1-rho) quantile of sample-peaks at that gauge
        tail_threshold = np.quantile(gauge_peaks, 1.0 - TAIL_RHO, axis=0).astype(np.float32)
        print(f'\nPer-gauge tail thresholds (top {int(TAIL_RHO*100)}%):')
        print(f'  min = {tail_threshold.min():.3f} m  '
              f'(low-amplitude gauges)')
        print(f'  max = {tail_threshold.max():.3f} m  '
              f'(high-amplitude gauges)')
        print(f'  median = {np.median(tail_threshold):.3f} m')

        # Optional diagnostic — show smallest and largest 3 gauges by threshold
        gauge_ids   = f['gauge_metadata/gauge_id'][:].astype(str)
        gauge_names = f['gauge_metadata/name'][:].astype(str)
        order = np.argsort(tail_threshold)
        print('\nLowest 3:')
        for j in order[:3]:
            print(f'  {gauge_ids[j]:>10s}  {gauge_names[j][:30]:<30s}  tau = {tail_threshold[j]:.3f} m')
        print('Highest 3:')
        for j in order[-3:]:
            print(f'  {gauge_ids[j]:>10s}  {gauge_names[j][:30]:<30s}  tau = {tail_threshold[j]:.3f} m')

    # Save
    np.savez(
        OUTPUT_PATH,
        forcing_mean   = mean.astype(np.float32),
        forcing_std    = std.astype(np.float32),
        target_mean    = np.float32(mean_t),
        target_std     = np.float32(std_t),
        tail_threshold = tail_threshold,
        threshold_rho  = np.float32(TAIL_RHO),
        train_seasons  = np.array(TRAIN_YEARS, dtype=np.int32),
    )
    print(f'\nSaved: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
