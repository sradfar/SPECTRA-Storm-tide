"""
08_correction_limit_sensitivity.py
==================================

Validation-only sensitivity of the frozen-context correction to its correction limit (Table D2).

This script fixes the already-selected values:

    PCA dimension = 64
    ridge alpha   = 1000
    peak weight   = 40
    shrinkage     = 1.0
    gauge mask    = all gauges

and evaluates only the correction cap:

    0.20, 0.25, 0.30, 0.40, 0.50 m, and uncapped

Leakage rule
------------
This script NEVER loads or evaluates the 2011-2014 final-test labels.

It uses only residual TRAIN data (2006-2010), split exactly as in frozen-context:

    first 85% -> probe fitting
    last 15%  -> validation-only cap analysis

This script does NOT overwrite the final frozen-context model.

Required scripts in same directory
----------------------------------
    frozen_context.py
    output_mapping.py

Required existing files
-----------------------
    residual dataset used by frozen-context
    residual/frozen_context_cache_train.npy
    residual/frozen_context_cache_meta.npz
    existing matched mean/sigma/tau files used by the frozen-context probe and output mapping

Outputs
-------
    residual/correction_limit_sensitivity.csv
    residual/correction_limit_sensitivity_summary.csv

Run
---
python correction_limit_sensitivity.py
"""

from __future__ import print_function

import csv
import math

import numpy as np

import spectra.correction.frozen_context as fctx


# =============================================================================
# PATHS
# =============================================================================

RESIDUAL_DIR = fctx.RESIDUAL_DIR

DATASET_PATH = fctx.DATASET_PATH
CTX_TRAIN_PATH = fctx.CTX_TRAIN_PATH
CTX_META_PATH = fctx.CTX_META_PATH

OUT_GRID = (
    RESIDUAL_DIR
    / "correction_limit_sensitivity.csv"
)

OUT_SUMMARY = (
    RESIDUAL_DIR
    / "correction_limit_sensitivity_summary.csv"
)


# =============================================================================
# FIXED FINAL VALIDATION SETTINGS
# =============================================================================

PCA_DIM = 64
RIDGE_ALPHA = 1000.0
PEAK_WEIGHT = 40.0
SHRINKAGE = 1.0

INTERNAL_VAL_FRAC = 0.15

CORRECTION_CAPS_M = [
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    np.inf,
]


# =============================================================================
# HELPERS
# =============================================================================

def cap_label(cap_m):
    if np.isinf(cap_m):
        return "uncapped"

    return "{:.3f}".format(
        float(cap_m)
    )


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
                    if np.isinf(value):
                        out[key] = "uncapped"
                    elif np.isnan(value):
                        out[key] = ""
                    else:
                        out[key] = "{:.8f}".format(
                            float(value)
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


def load_train_context_cache(ds):
    if not CTX_TRAIN_PATH.exists():
        raise FileNotFoundError(
            "Missing TRAIN context cache: {}".format(
                CTX_TRAIN_PATH
            )
        )

    if not CTX_META_PATH.exists():
        raise FileNotFoundError(
            "Missing context metadata: {}".format(
                CTX_META_PATH
            )
        )

    ctx_train = np.load(
        CTX_TRAIN_PATH,
        mmap_mode="r",
    )

    expected_shape = (
        ds["train_eta_adcirc"].shape
        + (64,)
    )

    if ctx_train.shape != expected_shape:
        raise ValueError(
            "TRAIN context cache shape {} != expected {}".format(
                ctx_train.shape,
                expected_shape,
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

    return ctx_train


def get_split(ds):
    n_train = ds[
        "train_valid_mask"
    ].shape[
        0
    ]

    n_val = max(
        1,
        int(
            round(
                INTERNAL_VAL_FRAC
                * n_train
            )
        ),
    )

    n_fit = (
        n_train - n_val
    )

    fit_idx = np.arange(
        0,
        n_fit,
        dtype=np.int64,
    )

    val_idx = np.arange(
        n_fit,
        n_train,
        dtype=np.int64,
    )

    return (
        fit_idx,
        val_idx,
    )


def correction_diagnostics(correction_cube, valid_mask):
    values = np.asarray(
        correction_cube[
            valid_mask
        ],
        dtype=np.float64,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if values.size == 0:
        raise ValueError(
            "No finite valid correction values found"
        )

    abs_values = np.abs(
        values
    )

    return {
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
        "n_valid_corrections": int(
            values.size
        ),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    fctx.set_seed(
        fctx.SEED
    )

    print(
        "[rule] VALIDATION ONLY: 2011-2014 final-test labels are not loaded or evaluated"
    )

    required = [
        DATASET_PATH,
        CTX_TRAIN_PATH,
        CTX_META_PATH,
        fctx.omap.MEAN_CKPT,
        fctx.omap.SIGMA_CKPT,
        fctx.omap.TAU_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    # -------------------------------------------------------------------------
    # Load residual TRAIN only.
    # -------------------------------------------------------------------------
    ds = np.load(
        DATASET_PATH,
        allow_pickle=True,
    )

    gauge_ids = ds[
        "gauge_ids"
    ]

    n_gauges = len(
        gauge_ids
    )

    print(
        "\n[residual TRAIN]"
    )

    print(
        "  shape = {}".format(
            ds[
                "train_eta_spectra"
            ].shape
        )
    )

    # -------------------------------------------------------------------------
    # Reconstruct only TRAIN clean SPECTRA baseline.
    # -------------------------------------------------------------------------
    print(
        "\n[matched baseline] reconstructing TRAIN clean SPECTRA only ..."
    )

    clean_train, _ = fctx.omap.predict_existing_matched_spectra(
        ds,
        "train",
        gauge_ids,
    )

    # -------------------------------------------------------------------------
    # Load only TRAIN frozen context.
    # -------------------------------------------------------------------------
    print(
        "\n[frozen context cache]"
    )

    ctx_train = load_train_context_cache(
        ds
    )

    print(
        "  TRAIN context = {}".format(
            ctx_train.shape
        )
    )

    # -------------------------------------------------------------------------
    # Exact original frozen-context split.
    # -------------------------------------------------------------------------
    fit_idx, val_idx = get_split(
        ds
    )

    print(
        "\n[exact original frozen-context split]"
    )

    print(
        "  probe fit samples  = {:,}".format(
            len(
                fit_idx
            )
        )
    )

    print(
        "  validation samples = {:,}".format(
            len(
                val_idx
            )
        )
    )

    baseline_val = fctx.score_cube(
        clean_train[
            val_idx
        ],
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    print(
        "\n[validation baseline]"
    )

    print(
        "  RMSE      = {:.6f}".format(
            baseline_val[
                "rmse"
            ]
        )
    )

    print(
        "  peak_RMSE = {:.6f}".format(
            baseline_val[
                "peak_rmse"
            ]
        )
    )

    # -------------------------------------------------------------------------
    # Fit PCA exactly once on fit split.
    # -------------------------------------------------------------------------
    pca_mean, pca_components, explained = fctx.fit_pca(
        ctx_train,
        ds[
            "train_valid_mask"
        ],
        fit_idx,
        max_rows=fctx.PCA_MAX_ROWS,
        seed=fctx.SEED,
    )

    print(
        "\n[fixed choices]"
    )

    print(
        "  PCA dimension = {}".format(
            PCA_DIM
        )
    )

    print(
        "  ridge alpha   = {:.1f}".format(
            RIDGE_ALPHA
        )
    )

    print(
        "  peak weight   = {:.1f}".format(
            PEAK_WEIGHT
        )
    )

    print(
        "  shrinkage     = {:.2f}".format(
            SHRINKAGE
        )
    )

    print(
        "  gauge mask    = all gauges"
    )

    # -------------------------------------------------------------------------
    # Fit the probe only once because alpha and peak weight are fixed.
    # -------------------------------------------------------------------------
    print(
        "\n[fitting fixed probe once]"
    )

    raw_val, _ = fctx.fit_predict_all_gauges(
        ctx_train,
        ctx_train,
        ds,
        "train",
        "train",
        fit_idx,
        val_idx,
        clean_train,
        pca_mean,
        pca_components,
        PCA_DIM,
        RIDGE_ALPHA,
        PEAK_WEIGHT,
    )

    # -------------------------------------------------------------------------
    # Evaluate cap response curve.
    # -------------------------------------------------------------------------
    rows = []

    valid_val = ds[
        "train_valid_mask"
    ][
        val_idx
    ]

    print(
        "\n=== VALIDATION-ONLY CAP RESPONSE CURVE ==="
    )

    print(
        "{:>10s} {:>10s} {:>11s} {:>9s} {:>9s} {:>9s} {:>9s} {:>9s}".format(
            "cap",
            "RMSE",
            "peak_RMSE",
            "cap_hit",
            "mean|d|",
            "p95|d|",
            "p99|d|",
            "max|d|",
        )
    )

    for cap_m in CORRECTION_CAPS_M:

        pred_val, corr_val = fctx.apply_raw_correction(
            clean_train[
                val_idx
            ],
            raw_val,
            SHRINKAGE,
            cap_m,
            gauge_mask=None,
        )

        score = fctx.score_cube(
            pred_val,
            ds,
            "train",
            val_idx,
            n_gauges,
        )

        diag = correction_diagnostics(
            corr_val,
            valid_val,
        )

        if np.isinf(
            cap_m
        ):
            cap_hit_fraction = 0.0
        else:
            corr_valid = np.asarray(
                corr_val[
                    valid_val
                ],
                dtype=np.float64,
            )

            corr_valid = corr_valid[
                np.isfinite(
                    corr_valid
                )
            ]

            cap_hit_fraction = float(
                np.mean(
                    np.abs(
                        corr_valid
                    )
                    >= (
                        float(
                            cap_m
                        )
                        - 1e-8
                    )
                )
            )

        row = {
            "cap_label": cap_label(
                cap_m
            ),
            "cap_m": float(
                cap_m
            ),
            "pca_dim": int(
                PCA_DIM
            ),
            "ridge_alpha": float(
                RIDGE_ALPHA
            ),
            "peak_weight": float(
                PEAK_WEIGHT
            ),
            "shrinkage": float(
                SHRINKAGE
            ),
            "gauge_mask": "all-gauges",
            "val_rmse": float(
                score[
                    "rmse"
                ]
            ),
            "val_peak_rmse": float(
                score[
                    "peak_rmse"
                ]
            ),
            "baseline_rmse": float(
                baseline_val[
                    "rmse"
                ]
            ),
            "baseline_peak_rmse": float(
                baseline_val[
                    "peak_rmse"
                ]
            ),
            "rmse_improvement_m": float(
                baseline_val[
                    "rmse"
                ]
                - score[
                    "rmse"
                ]
            ),
            "peak_improvement_m": float(
                baseline_val[
                    "peak_rmse"
                ]
                - score[
                    "peak_rmse"
                ]
            ),
            "cap_hit_fraction": float(
                cap_hit_fraction
            ),
        }

        row.update(
            diag
        )

        rows.append(
            row
        )

        print(
            "{:>10s} {:>10.6f} {:>11.6f} {:>8.2f}% {:>9.4f} {:>9.4f} {:>9.4f} {:>9.4f}".format(
                row[
                    "cap_label"
                ],
                row[
                    "val_rmse"
                ],
                row[
                    "val_peak_rmse"
                ],
                100.0
                * row[
                    "cap_hit_fraction"
                ],
                row[
                    "mean_abs_correction_m"
                ],
                row[
                    "p95_abs_correction_m"
                ],
                row[
                    "p99_abs_correction_m"
                ],
                row[
                    "max_abs_correction_m"
                ],
            )
        )

    # -------------------------------------------------------------------------
    # Select best only by validation peak RMSE, with RMSE as tie-breaker.
    # -------------------------------------------------------------------------
    best = min(
        rows,
        key=lambda row: (
            row[
                "val_peak_rmse"
            ],
            row[
                "val_rmse"
            ],
        ),
    )

    for rank, row in enumerate(
        sorted(
            rows,
            key=lambda item: (
                item[
                    "val_peak_rmse"
                ],
                item[
                    "val_rmse"
                ],
            ),
        ),
        start=1,
    ):
        row[
            "validation_rank"
        ] = rank

    print(
        "\n=== SELECTED VALIDATION CONFIGURATION ==="
    )

    print(
        "cap                = {}".format(
            best[
                "cap_label"
            ]
        )
    )

    print(
        "validation RMSE    = {:.6f}".format(
            best[
                "val_rmse"
            ]
        )
    )

    print(
        "validation peak RMSE = {:.6f}".format(
            best[
                "val_peak_rmse"
            ]
        )
    )

    print(
        "RMSE improvement   = {:.6f} m".format(
            best[
                "rmse_improvement_m"
            ]
        )
    )

    print(
        "peak improvement   = {:.6f} m".format(
            best[
                "peak_improvement_m"
            ]
        )
    )

    print(
        "\n[SELECTED CORRECTION DIAGNOSTICS]"
    )

    print(
        "mean |correction|   = {:.6f} m".format(
            best[
                "mean_abs_correction_m"
            ]
        )
    )

    print(
        "median |correction| = {:.6f} m".format(
            best[
                "median_abs_correction_m"
            ]
        )
    )

    print(
        "p90 |correction|    = {:.6f} m".format(
            best[
                "p90_abs_correction_m"
            ]
        )
    )

    print(
        "p95 |correction|    = {:.6f} m".format(
            best[
                "p95_abs_correction_m"
            ]
        )
    )

    print(
        "p99 |correction|    = {:.6f} m".format(
            best[
                "p99_abs_correction_m"
            ]
        )
    )

    print(
        "max |correction|    = {:.6f} m".format(
            best[
                "max_abs_correction_m"
            ]
        )
    )

    print(
        "mean signed corr.   = {:.6f} m".format(
            best[
                "mean_signed_correction_m"
            ]
        )
    )

    print(
        "p01 signed corr.    = {:.6f} m".format(
            best[
                "p01_signed_correction_m"
            ]
        )
    )

    print(
        "p99 signed corr.    = {:.6f} m".format(
            best[
                "p99_signed_correction_m"
            ]
        )
    )

    # -------------------------------------------------------------------------
    # Save detailed response curve.
    # -------------------------------------------------------------------------
    grid_fields = [
        "validation_rank",
        "cap_label",
        "cap_m",
        "pca_dim",
        "ridge_alpha",
        "peak_weight",
        "shrinkage",
        "gauge_mask",
        "val_rmse",
        "val_peak_rmse",
        "baseline_rmse",
        "baseline_peak_rmse",
        "rmse_improvement_m",
        "peak_improvement_m",
        "cap_hit_fraction",
        "mean_abs_correction_m",
        "median_abs_correction_m",
        "p90_abs_correction_m",
        "p95_abs_correction_m",
        "p99_abs_correction_m",
        "max_abs_correction_m",
        "mean_signed_correction_m",
        "p01_signed_correction_m",
        "p99_signed_correction_m",
        "n_valid_corrections",
    ]

    write_csv(
        OUT_GRID,
        rows,
        grid_fields,
    )

    # -------------------------------------------------------------------------
    # Save selected configuration and diagnostics.
    # -------------------------------------------------------------------------
    summary_row = {
        "analysis": "validation-only cap response diagnostics",
        "fit_period": "2006-2010 first 85%",
        "validation_period": "2006-2010 last 15%",
        "final_test_used": "NO",
        "pca_dim_fixed": int(
            PCA_DIM
        ),
        "ridge_alpha_fixed": float(
            RIDGE_ALPHA
        ),
        "peak_weight_fixed": float(
            PEAK_WEIGHT
        ),
        "shrinkage_fixed": float(
            SHRINKAGE
        ),
        "gauge_mask_fixed": "all-gauges",
        "selected_cap_label": best[
            "cap_label"
        ],
        "selected_cap_m": best[
            "cap_m"
        ],
        "val_rmse": best[
            "val_rmse"
        ],
        "val_peak_rmse": best[
            "val_peak_rmse"
        ],
        "baseline_rmse": best[
            "baseline_rmse"
        ],
        "baseline_peak_rmse": best[
            "baseline_peak_rmse"
        ],
        "rmse_improvement_m": best[
            "rmse_improvement_m"
        ],
        "peak_improvement_m": best[
            "peak_improvement_m"
        ],
        "cap_hit_fraction": best[
            "cap_hit_fraction"
        ],
        "mean_abs_correction_m": best[
            "mean_abs_correction_m"
        ],
        "median_abs_correction_m": best[
            "median_abs_correction_m"
        ],
        "p90_abs_correction_m": best[
            "p90_abs_correction_m"
        ],
        "p95_abs_correction_m": best[
            "p95_abs_correction_m"
        ],
        "p99_abs_correction_m": best[
            "p99_abs_correction_m"
        ],
        "max_abs_correction_m": best[
            "max_abs_correction_m"
        ],
        "mean_signed_correction_m": best[
            "mean_signed_correction_m"
        ],
        "p01_signed_correction_m": best[
            "p01_signed_correction_m"
        ],
        "p99_signed_correction_m": best[
            "p99_signed_correction_m"
        ],
        "n_valid_corrections": best[
            "n_valid_corrections"
        ],
    }

    write_csv(
        OUT_SUMMARY,
        [
            summary_row
        ],
        list(
            summary_row.keys()
        ),
    )

    print(
        "\nIMPORTANT: No 2011-2014 final-test labels were loaded or evaluated."
    )

    print(
        "This script does not overwrite the final frozen-context model."
    )


if __name__ == "__main__":
    main()
