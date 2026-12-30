"""
01_spatial_coherence_ncep.py
============================
Test whether SPECTRA-Hybrid's ensemble reproduces the cross-gauge dependence
structure of the ADCIRC target. This is the diagnostic required to defensibly
use "spatially coherent" as a claim in the paper.

TESTS:

(A) Pairwise correlation reproduction
    For each pair (i, j) of gauges, compute:
      obs_corr_ij     = Pearson corr of ADCIRC surge across all (n, h)
      pred_corr_ij[k] = Pearson corr of predicted surge from sample k
      pred_corr_mean  = mean over saved samples
      pred_corr_med   = median-based (from P_median)
    Report per-pair (obs_corr, pred_corr_mean, pred_corr_median) and
    aggregate statistics.

(B) Joint exceedance reproduction (harder test)
    For each pair (i, j), fix a threshold q (e.g., 95th percentile of ADCIRC
    surge at each gauge separately), then compute:
      obs_joint_prob = P(O_i > q_i AND O_j > q_j)
      pred_joint_prob_per_sample[k] = P(P_k[i] > q_i AND P_k[j] > q_j)
      pred_joint_prob_mean = mean over samples
    If predictions are independent per-gauge noise, joint prob approaches the
    product of marginal probs. If predictions are jointly coherent, joint prob
    matches ADCIRC.

(C) Per-sample correlation vs median correlation
    If SPECTRA is truly joint, individual sample correlations should
    approximate obs correlation. If SPECTRA only adds independent noise,
    per-sample correlations will be systematically lower than the median-based
    correlation.

INPUT: {run_dir}/{val,test}_preds.npz  (P_samples written by the training scripts)
OUTPUT:
  {run_dir}/{val,test}_spatial_coherence.csv   (per-pair results)
  {run_dir}/{val,test}_spatial_coherence_summary.json  (aggregate)
"""
import os
import sys
import csv
import json
import numpy as np
from pathlib import Path
from spectra import paths



# =============================================================================
# CONFIG
# =============================================================================
RUN_MODE = 'explicit_dirs'   # 'gcm_runs' or 'explicit_dirs'

GCMS_TO_EVAL   = ['MPI', 'AWI', 'MRI', 'BCC', 'MIROC', 'CNRM', 'IPSL']
SPLITS_TO_EVAL = ['future_period', 'past_only']

EXPLICIT_RUN_DIRS = [
    (paths.OUTPUT_DIR / 'spectra_ncep'),
]

EXCEEDANCE_QUANTILE = 0.95   # for joint exceedance test


# =============================================================================
# CORE COMPUTATIONS
# =============================================================================
def pearson_corr_1d(a, b):
    """Pearson correlation between two 1D arrays, NaN-safe."""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    x = a[mask]; y = b[mask]
    x = x - x.mean(); y = y - y.mean()
    denom = np.sqrt((x*x).sum() * (y*y).sum())
    if denom < 1e-12:
        return np.nan
    return float((x*y).sum() / denom)


def compute_pairwise_correlations(surge_ng):
    """
    surge_ng : [N*H, G]  — flattened surge series
    Returns G×G correlation matrix.
    """
    x = surge_ng.astype(np.float64)
    x = x - np.nanmean(x, axis=0, keepdims=True)
    std = np.sqrt(np.nansum(x*x, axis=0))
    denom = np.outer(std, std)
    denom[denom < 1e-12] = np.nan
    cov = x.T @ x
    return cov / denom


def compute_joint_exceedance(surge_ng, thr):
    """
    surge_ng : [N*H, G]   thr : [G]
    Returns G×G joint exceedance probability matrix.
    """
    exc = (surge_ng > thr[None, :]).astype(np.float64)   # [N*H, G]
    n = exc.shape[0]
    joint = exc.T @ exc / n
    return joint


# =============================================================================
# TEST PER RUN
# =============================================================================
def run_test_on_file(preds_samples_path, out_csv, out_json):
    print(f'\n=== {preds_samples_path} ===')
    d = np.load(preds_samples_path)
    P_samples = d['P_samples']    # [K, N, G, H]
    O         = d['O']            # [N, G, H]
    T         = d['T']            # [N, G, H]

    K, N, G, H = P_samples.shape
    print(f'  Shape : K={K} N={N} G={G} H={H}')

    # ── Compute surge (storm-tide − tide) for observation and each sample
    O_srg = O - T                                      # [N, G, H]
    P_srg = P_samples - T[None, :, :, :]               # [K, N, G, H]
    P_med_srg = np.median(P_srg, axis=0)               # [N, G, H]

    # Flatten (N, H) → axis 0, keep G on axis 1
    O_flat        = O_srg.transpose(0, 2, 1).reshape(-1, G)         # [N*H, G]
    P_med_flat    = P_med_srg.transpose(0, 2, 1).reshape(-1, G)     # [N*H, G]
    P_samps_flat  = P_srg.transpose(0, 1, 3, 2).reshape(K, -1, G)   # [K, N*H, G]

    # ── (A) Pairwise correlation
    print('  Computing correlations...')
    obs_corr = compute_pairwise_correlations(O_flat)
    med_corr = compute_pairwise_correlations(P_med_flat)
    per_sample_corrs = np.stack([
        compute_pairwise_correlations(P_samps_flat[k]) for k in range(K)
    ], axis=0)                                # [K, G, G]
    mean_sample_corr = np.nanmean(per_sample_corrs, axis=0)

    # ── (B) Joint exceedance
    print('  Computing joint exceedances...')
    thr = np.nanquantile(O_flat, EXCEEDANCE_QUANTILE, axis=0)     # [G]
    obs_joint = compute_joint_exceedance(O_flat, thr)
    med_joint = compute_joint_exceedance(P_med_flat, thr)
    per_sample_joint = np.stack([
        compute_joint_exceedance(P_samps_flat[k], thr) for k in range(K)
    ], axis=0)
    mean_sample_joint = np.nanmean(per_sample_joint, axis=0)

    # Marginal exceedance probabilities (should be ≈ 1 - EXCEEDANCE_QUANTILE)
    obs_marg = np.diag(obs_joint)
    independent_joint = np.outer(obs_marg, obs_marg)

    # ── Per-pair rows for CSV
    rows = []
    for i in range(G):
        for j in range(i+1, G):
            rows.append(dict(
                i=i, j=j,
                obs_corr        = float(obs_corr[i, j]),
                pred_corr_median= float(med_corr[i, j]),
                pred_corr_samp_mean = float(mean_sample_corr[i, j]),
                obs_joint_prob  = float(obs_joint[i, j]),
                pred_joint_median = float(med_joint[i, j]),
                pred_joint_samp_mean = float(mean_sample_joint[i, j]),
                indep_joint_prob = float(independent_joint[i, j]),
            ))

    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'  Wrote {out_csv.name} ({len(rows)} pairs)')

    # ── Aggregate summary
    off = np.triu_indices(G, k=1)
    def _agg(arr_offdiag_pairs):
        v = arr_offdiag_pairs[np.isfinite(arr_offdiag_pairs)]
        if v.size == 0: return dict(mean=None, median=None, std=None)
        return dict(mean=float(v.mean()), median=float(np.median(v)), std=float(v.std()))

    corr_err_med_pairs = (med_corr - obs_corr)[off]
    corr_err_sam_pairs = (mean_sample_corr - obs_corr)[off]
    joint_err_med_pairs = (med_joint - obs_joint)[off]
    joint_err_sam_pairs = (mean_sample_joint - obs_joint)[off]

    # How well does per-sample joint reproduce observed dependence
    # (vs. what pure independence would predict)?
    obs_dep_pairs   = (obs_joint - independent_joint)[off]      # observed dependence
    med_dep_pairs   = (med_joint - independent_joint)[off]
    sam_dep_pairs   = (mean_sample_joint - independent_joint)[off]

    summary = dict(
        n_pairs = int(len(off[0])),
        exceedance_quantile = EXCEEDANCE_QUANTILE,
        correlation = dict(
            obs_mean               = float(np.nanmean(obs_corr[off])),
            pred_median_mean       = float(np.nanmean(med_corr[off])),
            pred_samp_mean_mean    = float(np.nanmean(mean_sample_corr[off])),
            median_err  = _agg(corr_err_med_pairs),
            sample_err  = _agg(corr_err_sam_pairs),
            median_rmse = float(np.sqrt(np.nanmean(corr_err_med_pairs**2))),
            sample_rmse = float(np.sqrt(np.nanmean(corr_err_sam_pairs**2))),
        ),
        joint_exceedance = dict(
            obs_mean               = float(np.nanmean(obs_joint[off])),
            pred_median_mean       = float(np.nanmean(med_joint[off])),
            pred_samp_mean_mean    = float(np.nanmean(mean_sample_joint[off])),
            median_err  = _agg(joint_err_med_pairs),
            sample_err  = _agg(joint_err_sam_pairs),
            median_rmse = float(np.sqrt(np.nanmean(joint_err_med_pairs**2))),
            sample_rmse = float(np.sqrt(np.nanmean(joint_err_sam_pairs**2))),
        ),
        dependence = dict(
            # Excess above independence — positive means gauges co-exceed more
            # than independent chance would predict.
            obs_mean                = float(np.nanmean(obs_dep_pairs)),
            pred_median_mean        = float(np.nanmean(med_dep_pairs)),
            pred_samp_mean_mean     = float(np.nanmean(sam_dep_pairs)),
        ),
    )

    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'  Wrote {out_json.name}')

    # Console readout
    print(f'\n  --- Correlation reproduction ---')
    print(f'  obs mean corr      : {summary["correlation"]["obs_mean"]:.3f}')
    print(f'  median-based       : {summary["correlation"]["pred_median_mean"]:.3f}  '
          f'(RMSE err {summary["correlation"]["median_rmse"]:.3f})')
    print(f'  per-sample mean    : {summary["correlation"]["pred_samp_mean_mean"]:.3f}  '
          f'(RMSE err {summary["correlation"]["sample_rmse"]:.3f})')
    print(f'\n  --- Joint exceedance (top {int((1-EXCEEDANCE_QUANTILE)*100)}%) ---')
    print(f'  obs mean joint prob: {summary["joint_exceedance"]["obs_mean"]:.4f}')
    print(f'  median-based       : {summary["joint_exceedance"]["pred_median_mean"]:.4f}')
    print(f'  per-sample mean    : {summary["joint_exceedance"]["pred_samp_mean_mean"]:.4f}')
    print(f'\n  --- Dependence (excess above independence) ---')
    print(f'  obs mean           : {summary["dependence"]["obs_mean"]:.4f}')
    print(f'  median-based       : {summary["dependence"]["pred_median_mean"]:.4f}')
    print(f'  per-sample mean    : {summary["dependence"]["pred_samp_mean_mean"]:.4f}')


def process_run_dir(run_dir):
    print(f'\n########## {run_dir} ##########')
    if not run_dir.exists():
        print(f'  SKIP: run_dir missing'); return
    for split_tag in ('val', 'test'):
        samples_path = run_dir / f'{split_tag}_preds.npz'
        if not samples_path.exists():
            print(f'  SKIP {split_tag}: {samples_path.name} missing '
                  f'(train the run first)')
            continue
        out_csv  = run_dir / f'{split_tag}_spatial_coherence.csv'
        out_json = run_dir / f'{split_tag}_spatial_coherence_summary.json'
        try:
            run_test_on_file(samples_path, out_csv, out_json)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f'  ERROR: {type(e).__name__}: {e}')


def main():
    print(f'Spatial coherence test — mode={RUN_MODE}')
    if RUN_MODE == 'gcm_runs':
        from spectra.config import paths_for
        for gcm in GCMS_TO_EVAL:
            for split_name in SPLITS_TO_EVAL:
                try:
                    p = paths_for(gcm, split_name)
                    process_run_dir(p['run_dir'])
                except Exception as e:
                    import traceback; traceback.print_exc()
                    print(f'  ERROR on {gcm}/{split_name}: {type(e).__name__}: {e}')
    elif RUN_MODE == 'explicit_dirs':
        for rd in EXPLICIT_RUN_DIRS:
            process_run_dir(rd)
    else:
        raise ValueError(f'RUN_MODE must be "gcm_runs" or "explicit_dirs"')
    print('\nAll done.')


if __name__ == '__main__':
    main()
