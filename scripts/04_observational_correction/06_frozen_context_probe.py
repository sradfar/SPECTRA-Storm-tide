"""
06_frozen_context_probe.py
==========================

Frozen-context observation-informed correction of SPECTRA (selected configuration).

This script does NO hyperparameter search.

Validation-selected fixed configuration
---------------------------------------
    PCA dimension = 64
    ridge alpha   = 1000
    peak weight   = 40
    shrinkage     = 1.0
    correction cap= uncapped
    gauge mask    = all gauges

Workflow
--------
1. Load the existing residual dataset.
2. Reconstruct the exact existing matched clean SPECTRA baseline.
3. Load the frozen SPECTRA context caches.
4. Fit PCA on ALL residual TRAIN data (2006-2010).
5. Fit one weighted-ridge observational probe per gauge on ALL 2006-2010.
6. Predict the EVAL split (2011-2014) once with the fixed configuration.
7. Add the uncapped deterministic context correction to:
       a) the clean deterministic SPECTRA prediction;
       b) every member of the exact existing matched probabilistic ensemble.
8. Report deterministic and probabilistic results.
9. Save:
       - final probe model;
       - summary metrics;
       - per-gauge metrics;
       - global correction diagnostics;
       - per-gauge correction diagnostics;
       - largest absolute correction cases.

Important
---------
This script does not tune on EVAL/test results.
It does not overwrite the existing frozen-context outputs.

Required scripts in the same directory
--------------------------------------
    frozen_context.py
    output_mapping.py

Run
---
python frozen_context_probe.py
"""

from __future__ import print_function

import csv
import math

import numpy as np

import spectra.correction.frozen_context as fctx


# =============================================================================
# FIXED VALIDATION-SELECTED CONFIGURATION
# =============================================================================

PCA_DIM = 64
RIDGE_ALPHA = 1000.0
PEAK_WEIGHT = 40.0
SHRINKAGE = 1.0
CORRECTION_CAP_M = np.inf

TOP_N_LARGEST_CORRECTIONS = 100


# =============================================================================
# PATHS
# =============================================================================

RESIDUAL_DIR = fctx.RESIDUAL_DIR

DATASET_PATH = fctx.DATASET_PATH
CTX_TRAIN_PATH = fctx.CTX_TRAIN_PATH
CTX_EVAL_PATH = fctx.CTX_EVAL_PATH
CTX_META_PATH = fctx.CTX_META_PATH

OUT_MODEL = (
    RESIDUAL_DIR
    / "frozen_context_probe_model.npz"
)

OUT_SUMMARY = (
    RESIDUAL_DIR
    / "frozen_context_probe_summary.csv"
)

OUT_PER_GAUGE = (
    RESIDUAL_DIR
    / "frozen_context_probe_per_gauge.csv"
)

OUT_CORRECTION_GLOBAL = (
    RESIDUAL_DIR
    / "frozen_context_probe_correction_diagnostics.csv"
)

OUT_CORRECTION_PER_GAUGE = (
    RESIDUAL_DIR
    / "frozen_context_probe_correction_per_gauge.csv"
)

OUT_LARGEST_CORRECTIONS = (
    RESIDUAL_DIR
    / "frozen_context_probe_largest_corrections.csv"
)


# =============================================================================
# IO
# =============================================================================

def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            out = {}

            for key in fieldnames:
                value = row.get(
                    key,
                    "",
                )

                if isinstance(value, (float, np.floating)):
                    value = float(value)

                    if np.isinf(value):
                        out[key] = "uncapped"
                    elif np.isnan(value):
                        out[key] = ""
                    else:
                        out[key] = "{:.8f}".format(
                            value
                        )
                else:
                    out[key] = value

            writer.writerow(
                out
            )

    print(
        "[save] {}".format(
            path
        )
    )


# =============================================================================
# CONTEXT CACHE
# =============================================================================

def load_context_caches(ds):
    required = [
        CTX_TRAIN_PATH,
        CTX_EVAL_PATH,
        CTX_META_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    ctx_train = np.load(
        CTX_TRAIN_PATH,
        mmap_mode="r",
    )

    ctx_eval = np.load(
        CTX_EVAL_PATH,
        mmap_mode="r",
    )

    expected_train_shape = (
        ds["train_eta_adcirc"].shape
        + (64,)
    )

    expected_eval_shape = (
        ds["eval_eta_adcirc"].shape
        + (64,)
    )

    if ctx_train.shape != expected_train_shape:
        raise ValueError(
            "TRAIN context shape {} != expected {}".format(
                ctx_train.shape,
                expected_train_shape,
            )
        )

    if ctx_eval.shape != expected_eval_shape:
        raise ValueError(
            "EVAL context shape {} != expected {}".format(
                ctx_eval.shape,
                expected_eval_shape,
            )
        )

    meta = np.load(
        CTX_META_PATH,
        allow_pickle=True,
    )

    fctx.alignment_report(
        meta["train_O"],
        ds["train_eta_adcirc"],
        "cached TRAIN ADCIRC",
    )

    fctx.alignment_report(
        meta["train_T"],
        ds["train_tide"],
        "cached TRAIN tide",
    )

    fctx.alignment_report(
        meta["eval_O"],
        ds["eval_eta_adcirc"],
        "cached EVAL ADCIRC",
    )

    fctx.alignment_report(
        meta["eval_T"],
        ds["eval_tide"],
        "cached EVAL tide",
    )

    return (
        ctx_train,
        ctx_eval,
    )


# =============================================================================
# CORRECTION DIAGNOSTICS
# =============================================================================

def correction_stats(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if values.size == 0:
        return {
            "n": 0,
            "mean_abs_correction_m": float("nan"),
            "median_abs_correction_m": float("nan"),
            "p90_abs_correction_m": float("nan"),
            "p95_abs_correction_m": float("nan"),
            "p99_abs_correction_m": float("nan"),
            "max_abs_correction_m": float("nan"),
            "mean_signed_correction_m": float("nan"),
            "p01_signed_correction_m": float("nan"),
            "p99_signed_correction_m": float("nan"),
        }

    abs_values = np.abs(
        values
    )

    return {
        "n": int(
            values.size
        ),
        "mean_abs_correction_m": float(
            np.mean(
                abs_values
            )
        ),
        "median_abs_correction_m": float(
            np.median(
                abs_values
            )
        ),
        "p90_abs_correction_m": float(
            np.percentile(
                abs_values,
                90.0,
            )
        ),
        "p95_abs_correction_m": float(
            np.percentile(
                abs_values,
                95.0,
            )
        ),
        "p99_abs_correction_m": float(
            np.percentile(
                abs_values,
                99.0,
            )
        ),
        "max_abs_correction_m": float(
            np.max(
                abs_values
            )
        ),
        "mean_signed_correction_m": float(
            np.mean(
                values
            )
        ),
        "p01_signed_correction_m": float(
            np.percentile(
                values,
                1.0,
            )
        ),
        "p99_signed_correction_m": float(
            np.percentile(
                values,
                99.0,
            )
        ),
    }


def build_global_correction_diagnostics(
    correction_eval,
    ds,
):
    valid = ds[
        "eval_valid_mask"
    ]

    values = correction_eval[
        valid
    ]

    stats = correction_stats(
        values
    )

    row = {
        "split": "eval_2011_2014",
        "cap": "uncapped",
    }

    row.update(
        stats
    )

    return row


def build_per_gauge_correction_diagnostics(
    correction_eval,
    ds,
    gauge_ids,
    gauge_names,
):
    rows = []

    n_gauges = len(
        gauge_ids
    )

    for g in range(
        n_gauges
    ):

        valid = ds[
            "eval_valid_mask"
        ][
            :,
            g,
            :,
        ]

        values = correction_eval[
            :,
            g,
            :,
        ][
            valid
        ]

        stats = correction_stats(
            values
        )

        row = {
            "gauge_index": int(
                g
            ),
            "gauge_id": str(
                gauge_ids[
                    g
                ]
            ),
            "name": str(
                gauge_names[
                    g
                ]
            ),
        }

        row.update(
            stats
        )

        rows.append(
            row
        )

    return rows


def build_largest_correction_rows(
    correction_eval,
    clean_eval,
    refined_eval,
    ds,
    gauge_ids,
    gauge_names,
    top_n,
):
    valid = ds[
        "eval_valid_mask"
    ]

    valid_indices = np.argwhere(
        valid
    )

    corrections = correction_eval[
        valid
    ].astype(
        np.float64
    )

    abs_corrections = np.abs(
        corrections
    )

    order = np.argsort(
        abs_corrections
    )[
        ::-1
    ]

    n_keep = min(
        int(
            top_n
        ),
        int(
            order.size
        ),
    )

    horizon_offsets_h = ds[
        "horizon_offsets_h"
    ]

    rows = []

    for rank in range(
        n_keep
    ):

        j = int(
            order[
                rank
            ]
        )

        sample_i = int(
            valid_indices[
                j,
                0
            ]
        )

        g = int(
            valid_indices[
                j,
                1
            ]
        )

        h = int(
            valid_indices[
                j,
                2
            ]
        )

        correction = float(
            correction_eval[
                sample_i,
                g,
                h
            ]
        )

        base = float(
            clean_eval[
                sample_i,
                g,
                h
            ]
        )

        final = float(
            refined_eval[
                sample_i,
                g,
                h
            ]
        )

        obs = float(
            ds[
                "eval_obs_wl_msl"
            ][
                sample_i,
                g,
                h
            ]
        )

        adcirc = float(
            ds[
                "eval_eta_adcirc"
            ][
                sample_i,
                g,
                h
            ]
        )

        base_error = (
            base - obs
        )

        final_error = (
            final - obs
        )

        row = {
            "rank": int(
                rank + 1
            ),
            "sample_index": sample_i,
            "gauge_index": g,
            "gauge_id": str(
                gauge_ids[
                    g
                ]
            ),
            "name": str(
                gauge_names[
                    g
                ]
            ),
            "horizon_index": h,
            "horizon_offset_h": int(
                horizon_offsets_h[
                    h
                ]
            ),
            "month": int(
                ds[
                    "eval_month"
                ][
                    sample_i,
                    g,
                    h
                ]
            ),
            "correction_m": correction,
            "abs_correction_m": abs(
                correction
            ),
            "spectra_clean_m": base,
            "spectra_final_m": final,
            "obs_msl_m": obs,
            "adcirc_m": adcirc,
            "base_error_m": base_error,
            "final_error_m": final_error,
            "abs_error_improvement_m": (
                abs(
                    base_error
                )
                - abs(
                    final_error
                )
            ),
        }

        rows.append(
            row
        )

    return rows


# =============================================================================
# FINAL FIT
# =============================================================================

def fit_final_probe(
    ctx_train,
    ctx_eval,
    ds,
    clean_train,
):
    all_train_idx = np.arange(
        ds[
            "train_valid_mask"
        ].shape[
            0
        ],
        dtype=np.int64,
    )

    all_eval_idx = np.arange(
        ds[
            "eval_valid_mask"
        ].shape[
            0
        ],
        dtype=np.int64,
    )

    print(
        "\n[PCA] fitting on all residual TRAIN 2006-2010 ..."
    )

    (
        pca_mean,
        pca_components,
        explained,
    ) = fctx.fit_pca(
        ctx_train,
        ds[
            "train_valid_mask"
        ],
        all_train_idx,
        max_rows=fctx.PCA_MAX_ROWS,
        seed=fctx.SEED + 1,
    )

    print(
        "\n[probe] fitting all 49 gauges on all residual TRAIN 2006-2010 ..."
    )

    raw_eval, probe_state = fctx.fit_predict_all_gauges(
        ctx_train,
        ctx_eval,
        ds,
        "train",
        "eval",
        all_train_idx,
        all_eval_idx,
        clean_train,
        pca_mean,
        pca_components,
        PCA_DIM,
        RIDGE_ALPHA,
        PEAK_WEIGHT,
    )

    state = {
        "pca_mean": pca_mean,
        "pca_components": pca_components,
        "explained": explained,
        "coef": probe_state[
            "coef"
        ],
        "ctx_mean": probe_state[
            "ctx_mean"
        ],
        "ctx_std": probe_state[
            "ctx_std"
        ],
    }

    return (
        raw_eval,
        state,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    fctx.set_seed(
        fctx.SEED
    )

    print(
        "[device] {}".format(
            fctx.DEVICE
        )
    )

    print(
        "[rule] fixed validation-selected configuration; no hyperparameter search"
    )

    print(
        "[config] PCA=64 alpha=1000 peak_weight=40 shrink=1.0 cap=uncapped all-gauges"
    )

    required = [
        DATASET_PATH,
        fctx.MODEL_CKPT,
        fctx.omap.MEAN_CKPT,
        fctx.omap.SIGMA_CKPT,
        fctx.omap.TAU_PATH,
        fctx.omap.TEST_SAMPLES_PATH,
        CTX_TRAIN_PATH,
        CTX_EVAL_PATH,
        CTX_META_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    ds = np.load(
        DATASET_PATH,
        allow_pickle=True,
    )

    gauge_ids = ds[
        "gauge_ids"
    ]

    gauge_names = ds[
        "gauge_names"
    ]

    n_gauges = len(
        gauge_ids
    )

    print(
        "\n[residual dataset]"
    )

    print(
        "  TRAIN = {}".format(
            ds[
                "train_eta_spectra"
            ].shape
        )
    )

    print(
        "  EVAL  = {}".format(
            ds[
                "eval_eta_spectra"
            ].shape
        )
    )

    # -------------------------------------------------------------------------
    # Exact existing matched clean baseline
    # -------------------------------------------------------------------------
    print(
        "\n[matched baseline] reconstructing exact existing SPECTRA ..."
    )

    clean_train, _ = fctx.omap.predict_existing_matched_spectra(
        ds,
        "train",
        gauge_ids,
    )

    clean_eval, delta_sigma_eval = fctx.omap.predict_existing_matched_spectra(
        ds,
        "eval",
        gauge_ids,
    )

    # -------------------------------------------------------------------------
    # Frozen contexts
    # -------------------------------------------------------------------------
    print(
        "\n[frozen context cache]"
    )

    ctx_train, ctx_eval = load_context_caches(
        ds
    )

    print(
        "  TRAIN context = {}".format(
            ctx_train.shape
        )
    )

    print(
        "  EVAL  context = {}".format(
            ctx_eval.shape
        )
    )

    # -------------------------------------------------------------------------
    # Fit fixed final probe on all 2006-2010 and predict 2011-2014
    # -------------------------------------------------------------------------
    raw_eval, final_state = fit_final_probe(
        ctx_train,
        ctx_eval,
        ds,
        clean_train,
    )

    refined_eval, correction_eval = fctx.apply_raw_correction(
        clean_eval,
        raw_eval,
        SHRINKAGE,
        CORRECTION_CAP_M,
        gauge_mask=None,
    )

    all_eval_idx = np.arange(
        clean_eval.shape[
            0
        ],
        dtype=np.int64,
    )

    # -------------------------------------------------------------------------
    # Deterministic results
    # -------------------------------------------------------------------------
    base_point_score = fctx.score_cube(
        clean_eval,
        ds,
        "eval",
        all_eval_idx,
        n_gauges,
    )

    refined_point_score = fctx.score_cube(
        refined_eval,
        ds,
        "eval",
        all_eval_idx,
        n_gauges,
    )

    print(
        "\n=== FINAL POINT RESULTS ==="
    )

    print(
        "{:<46s} {:>8s} {:>10s} {:>11s}".format(
            "model",
            "RMSE",
            "peak_RMSE",
            "Willmott_d",
        )
    )

    print(
        "{:<46s} {:>8.4f} {:>10.4f} {:>11.4f}".format(
            "spectra_det_clean",
            base_point_score[
                "rmse"
            ],
            base_point_score[
                "peak_rmse"
            ],
            base_point_score[
                "willmott_d"
            ],
        )
    )

    print(
        "{:<46s} {:>8.4f} {:>10.4f} {:>11.4f}".format(
            "frozen_context_probe",
            refined_point_score[
                "rmse"
            ],
            refined_point_score[
                "peak_rmse"
            ],
            refined_point_score[
                "willmott_d"
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Probabilistic ensemble
    # -------------------------------------------------------------------------
    test_samples = np.load(
        fctx.omap.TEST_SAMPLES_PATH,
        allow_pickle=True,
    )[
        "P_samples"
    ].astype(
        np.float32
    )

    base_ensemble = fctx.omap.reconstruct_matched_spectra_ensemble(
        test_samples,
        ds,
        clean_eval,
        delta_sigma_eval,
    )

    valid_flat = ds[
        "eval_valid_mask"
    ].reshape(
        -1
    )

    correction_valid = correction_eval.reshape(
        -1
    )[
        valid_flat
    ].astype(
        np.float64
    )

    refined_ensemble = (
        base_ensemble
        + correction_valid[
            None,
            :,
        ]
    )

    obs_matched = ds[
        "eval_obs_wl_msl"
    ].reshape(
        -1
    )[
        valid_flat
    ].astype(
        np.float64
    )

    g_matched = ds[
        "eval_gauge_idx"
    ].reshape(
        -1
    )[
        valid_flat
    ].astype(
        np.int64
    )

    base_point_matched = clean_eval.reshape(
        -1
    )[
        valid_flat
    ].astype(
        np.float64
    )

    refined_point_matched = refined_eval.reshape(
        -1
    )[
        valid_flat
    ].astype(
        np.float64
    )

    base_rows = fctx.omap.per_gauge_full_metrics(
        base_point_matched,
        base_ensemble,
        obs_matched,
        g_matched,
        n_gauges,
    )

    refined_rows = fctx.omap.per_gauge_full_metrics(
        refined_point_matched,
        refined_ensemble,
        obs_matched,
        g_matched,
        n_gauges,
    )

    base_summary = {
        "predictor": "spectra_twostage_prob_baseline",
        "rmse": fctx.omap.mean_metric(
            base_rows,
            "rmse",
        ),
        "peak_rmse": fctx.omap.mean_metric(
            base_rows,
            "peak_rmse",
        ),
        "willmott_d": fctx.omap.mean_metric(
            base_rows,
            "willmott_d",
        ),
        "crps": fctx.omap.mean_metric(
            base_rows,
            "crps",
        ),
        "cov50": fctx.omap.mean_metric(
            base_rows,
            "cov50",
        ),
        "cov90": fctx.omap.mean_metric(
            base_rows,
            "cov90",
        ),
        "sharp50": fctx.omap.mean_metric(
            base_rows,
            "sharp50",
        ),
        "sharp90": fctx.omap.mean_metric(
            base_rows,
            "sharp90",
        ),
        "pit_mean": fctx.omap.mean_metric(
            base_rows,
            "pit_mean",
        ),
        "pit_var": fctx.omap.mean_metric(
            base_rows,
            "pit_var",
        ),
    }

    refined_summary = {
        "predictor": "frozen_context_probe_ensemble",
        "rmse": fctx.omap.mean_metric(
            refined_rows,
            "rmse",
        ),
        "peak_rmse": fctx.omap.mean_metric(
            refined_rows,
            "peak_rmse",
        ),
        "willmott_d": fctx.omap.mean_metric(
            refined_rows,
            "willmott_d",
        ),
        "crps": fctx.omap.mean_metric(
            refined_rows,
            "crps",
        ),
        "cov50": fctx.omap.mean_metric(
            refined_rows,
            "cov50",
        ),
        "cov90": fctx.omap.mean_metric(
            refined_rows,
            "cov90",
        ),
        "sharp50": fctx.omap.mean_metric(
            refined_rows,
            "sharp50",
        ),
        "sharp90": fctx.omap.mean_metric(
            refined_rows,
            "sharp90",
        ),
        "pit_mean": fctx.omap.mean_metric(
            refined_rows,
            "pit_mean",
        ),
        "pit_var": fctx.omap.mean_metric(
            refined_rows,
            "pit_var",
        ),
    }

    fctx.omap.assert_baseline_matches_matched(
        base_summary
    )

    print(
        "\n=== FINAL PROBABILISTIC RESULTS ==="
    )

    print(
        "{:<50s} {:>8s} {:>10s} {:>8s} {:>7s} {:>8s}".format(
            "predictor",
            "RMSE",
            "peak_RMSE",
            "CRPS",
            "cov90",
            "pit_var",
        )
    )

    for summary in [
        base_summary,
        refined_summary,
    ]:

        print(
            "{:<50s} {:>8.4f} {:>10.4f} {:>8.4f} {:>7.3f} {:>8.4f}".format(
                summary[
                    "predictor"
                ],
                summary[
                    "rmse"
                ],
                summary[
                    "peak_rmse"
                ],
                summary[
                    "crps"
                ],
                summary[
                    "cov90"
                ],
                summary[
                    "pit_var"
                ],
            )
        )

    # -------------------------------------------------------------------------
    # ADCIRC benchmark
    # -------------------------------------------------------------------------
    adcirc_target = fctx.omap.read_matched_row(
        "adcirc_twostage_prob_ensemble"
    )

    if adcirc_target is not None:

        print(
            "\n=== ADCIRC PROBABILISTIC BENCHMARK ==="
        )

        print(
            "peak_RMSE={:.4f}  RMSE={:.4f}  CRPS={:.4f}".format(
                adcirc_target[
                    "peak_rmse"
                ],
                adcirc_target[
                    "rmse"
                ],
                adcirc_target[
                    "crps"
                ],
            )
        )

        peak_gap = (
            refined_summary[
                "peak_rmse"
            ]
            - adcirc_target[
                "peak_rmse"
            ]
        )

        rmse_gap = (
            refined_summary[
                "rmse"
            ]
            - adcirc_target[
                "rmse"
            ]
        )

        crps_gap = (
            refined_summary[
                "crps"
            ]
            - adcirc_target[
                "crps"
            ]
        )

        if peak_gap < 0:
            print(
                "SUCCESS: final SPECTRA beats ADCIRC by {:.4f} m in mean peak RMSE.".format(
                    -peak_gap
                )
            )
        else:
            print(
                "Final SPECTRA is {:.4f} m above ADCIRC in mean peak RMSE.".format(
                    peak_gap
                )
            )

        if rmse_gap < 0:
            print(
                "SUCCESS: final SPECTRA beats ADCIRC by {:.4f} m in mean RMSE.".format(
                    -rmse_gap
                )
            )
        else:
            print(
                "Final SPECTRA is {:.4f} m above ADCIRC in mean RMSE.".format(
                    rmse_gap
                )
            )

        if crps_gap < 0:
            print(
                "SUCCESS: final SPECTRA beats ADCIRC by {:.4f} m in mean CRPS.".format(
                    -crps_gap
                )
            )
        else:
            print(
                "Final SPECTRA is {:.4f} m above ADCIRC in mean CRPS.".format(
                    crps_gap
                )
            )

    # -------------------------------------------------------------------------
    # Correction diagnostics
    # -------------------------------------------------------------------------
    global_corr = build_global_correction_diagnostics(
        correction_eval,
        ds,
    )

    print(
        "\n=== FINAL TEST CORRECTION DIAGNOSTICS ==="
    )

    print(
        "mean |correction|   = {:.6f} m".format(
            global_corr[
                "mean_abs_correction_m"
            ]
        )
    )

    print(
        "median |correction| = {:.6f} m".format(
            global_corr[
                "median_abs_correction_m"
            ]
        )
    )

    print(
        "p90 |correction|    = {:.6f} m".format(
            global_corr[
                "p90_abs_correction_m"
            ]
        )
    )

    print(
        "p95 |correction|    = {:.6f} m".format(
            global_corr[
                "p95_abs_correction_m"
            ]
        )
    )

    print(
        "p99 |correction|    = {:.6f} m".format(
            global_corr[
                "p99_abs_correction_m"
            ]
        )
    )

    print(
        "max |correction|    = {:.6f} m".format(
            global_corr[
                "max_abs_correction_m"
            ]
        )
    )

    print(
        "mean signed corr.   = {:.6f} m".format(
            global_corr[
                "mean_signed_correction_m"
            ]
        )
    )

    print(
        "p01 signed corr.    = {:.6f} m".format(
            global_corr[
                "p01_signed_correction_m"
            ]
        )
    )

    print(
        "p99 signed corr.    = {:.6f} m".format(
            global_corr[
                "p99_signed_correction_m"
            ]
        )
    )

    per_gauge_corr = build_per_gauge_correction_diagnostics(
        correction_eval,
        ds,
        gauge_ids,
        gauge_names,
    )

    largest_rows = build_largest_correction_rows(
        correction_eval,
        clean_eval,
        refined_eval,
        ds,
        gauge_ids,
        gauge_names,
        TOP_N_LARGEST_CORRECTIONS,
    )

    # -------------------------------------------------------------------------
    # Save final model
    # -------------------------------------------------------------------------
    np.savez_compressed(
        OUT_MODEL,
        pca_mean=final_state[
            "pca_mean"
        ],
        pca_components=final_state[
            "pca_components"
        ],
        pca_explained=final_state[
            "explained"
        ],
        coef=final_state[
            "coef"
        ],
        ctx_mean=final_state[
            "ctx_mean"
        ],
        ctx_std=final_state[
            "ctx_std"
        ],
        gauge_mask=np.ones(
            n_gauges,
            dtype=np.uint8,
        ),
        pca_dim=np.array(
            [
                PCA_DIM
            ],
            dtype=np.int16,
        ),
        alpha=np.array(
            [
                RIDGE_ALPHA
            ],
            dtype=np.float32,
        ),
        peak_weight=np.array(
            [
                PEAK_WEIGHT
            ],
            dtype=np.float32,
        ),
        shrink=np.array(
            [
                SHRINKAGE
            ],
            dtype=np.float32,
        ),
        cap_m=np.array(
            [
                CORRECTION_CAP_M
            ],
            dtype=np.float32,
        ),
        cap_label=np.array(
            [
                "uncapped"
            ],
            dtype=str,
        ),
        gauge_ids=np.array(
            [
                str(
                    x
                )
                for x in gauge_ids
            ],
            dtype=str,
        ),
    )

    print(
        "[save] {}".format(
            OUT_MODEL
        )
    )

    # -------------------------------------------------------------------------
    # Save per-gauge probabilistic metrics
    # -------------------------------------------------------------------------
    per_gauge_rows = []

    for predictor, rows in [
        (
            "spectra_twostage_prob_baseline",
            base_rows,
        ),
        (
            "frozen_context_probe_ensemble",
            refined_rows,
        ),
    ]:

        for g, metrics in enumerate(
            rows
        ):

            row = {
                "gauge_index": int(
                    g
                ),
                "gauge_id": str(
                    gauge_ids[
                        g
                    ]
                ),
                "name": str(
                    gauge_names[
                        g
                    ]
                ),
                "predictor": predictor,
            }

            row.update(
                metrics
            )

            per_gauge_rows.append(
                row
            )

    per_gauge_fields = [
        "gauge_index",
        "gauge_id",
        "name",
        "predictor",
        "rmse",
        "peak_rmse",
        "willmott_d",
        "crps",
        "cov50",
        "cov90",
        "sharp50",
        "sharp90",
        "pit_mean",
        "pit_var",
        "n_valid_elems",
    ]

    write_csv(
        OUT_PER_GAUGE,
        per_gauge_rows,
        per_gauge_fields,
    )

    # -------------------------------------------------------------------------
    # Save global correction diagnostics
    # -------------------------------------------------------------------------
    correction_global_fields = [
        "split",
        "cap",
        "n",
        "mean_abs_correction_m",
        "median_abs_correction_m",
        "p90_abs_correction_m",
        "p95_abs_correction_m",
        "p99_abs_correction_m",
        "max_abs_correction_m",
        "mean_signed_correction_m",
        "p01_signed_correction_m",
        "p99_signed_correction_m",
    ]

    write_csv(
        OUT_CORRECTION_GLOBAL,
        [
            global_corr
        ],
        correction_global_fields,
    )

    # -------------------------------------------------------------------------
    # Save per-gauge correction diagnostics
    # -------------------------------------------------------------------------
    correction_per_gauge_fields = [
        "gauge_index",
        "gauge_id",
        "name",
        "n",
        "mean_abs_correction_m",
        "median_abs_correction_m",
        "p90_abs_correction_m",
        "p95_abs_correction_m",
        "p99_abs_correction_m",
        "max_abs_correction_m",
        "mean_signed_correction_m",
        "p01_signed_correction_m",
        "p99_signed_correction_m",
    ]

    write_csv(
        OUT_CORRECTION_PER_GAUGE,
        per_gauge_corr,
        correction_per_gauge_fields,
    )

    # -------------------------------------------------------------------------
    # Save largest correction cases
    # -------------------------------------------------------------------------
    largest_fields = [
        "rank",
        "sample_index",
        "gauge_index",
        "gauge_id",
        "name",
        "horizon_index",
        "horizon_offset_h",
        "month",
        "correction_m",
        "abs_correction_m",
        "spectra_clean_m",
        "spectra_final_m",
        "obs_msl_m",
        "adcirc_m",
        "base_error_m",
        "final_error_m",
        "abs_error_improvement_m",
    ]

    write_csv(
        OUT_LARGEST_CORRECTIONS,
        largest_rows,
        largest_fields,
    )

    # -------------------------------------------------------------------------
    # Save summary
    # -------------------------------------------------------------------------
    summary_rows = [
        {
            **base_summary,
            "pca_dim": "",
            "alpha": "",
            "peak_weight": "",
            "shrink": "",
            "cap": "",
            "mask_mode": "",
            "n_enabled_gauges": "",
            "mean_abs_correction_m": "",
            "median_abs_correction_m": "",
            "p90_abs_correction_m": "",
            "p95_abs_correction_m": "",
            "p99_abs_correction_m": "",
            "max_abs_correction_m": "",
            "mean_signed_correction_m": "",
        },
        {
            **refined_summary,
            "pca_dim": PCA_DIM,
            "alpha": RIDGE_ALPHA,
            "peak_weight": PEAK_WEIGHT,
            "shrink": SHRINKAGE,
            "cap": "uncapped",
            "mask_mode": "all-gauges",
            "n_enabled_gauges": n_gauges,
            "mean_abs_correction_m": global_corr[
                "mean_abs_correction_m"
            ],
            "median_abs_correction_m": global_corr[
                "median_abs_correction_m"
            ],
            "p90_abs_correction_m": global_corr[
                "p90_abs_correction_m"
            ],
            "p95_abs_correction_m": global_corr[
                "p95_abs_correction_m"
            ],
            "p99_abs_correction_m": global_corr[
                "p99_abs_correction_m"
            ],
            "max_abs_correction_m": global_corr[
                "max_abs_correction_m"
            ],
            "mean_signed_correction_m": global_corr[
                "mean_signed_correction_m"
            ],
        },
    ]

    summary_fields = [
        "predictor",
        "rmse",
        "peak_rmse",
        "willmott_d",
        "crps",
        "cov50",
        "cov90",
        "sharp50",
        "sharp90",
        "pit_mean",
        "pit_var",
        "pca_dim",
        "alpha",
        "peak_weight",
        "shrink",
        "cap",
        "mask_mode",
        "n_enabled_gauges",
        "mean_abs_correction_m",
        "median_abs_correction_m",
        "p90_abs_correction_m",
        "p95_abs_correction_m",
        "p99_abs_correction_m",
        "max_abs_correction_m",
        "mean_signed_correction_m",
    ]

    write_csv(
        OUT_SUMMARY,
        summary_rows,
        summary_fields,
    )

    print(
        "\n=== SAVED FINAL OUTPUTS ==="
    )

    for path in [
        OUT_MODEL,
        OUT_SUMMARY,
        OUT_PER_GAUGE,
        OUT_CORRECTION_GLOBAL,
        OUT_CORRECTION_PER_GAUGE,
        OUT_LARGEST_CORRECTIONS,
    ]:

        print(
            "  {}".format(
                path
            )
        )


if __name__ == "__main__":
    main()
