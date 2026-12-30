"""
Validation-only boundary sensitivity analysis for frozen-context SPECTRA fctx.

Expanded variables:
  alpha       = [300, 1000, 3000, 10000]
  peak weight = [5, 10, 15, 20]
  cap [m]     = [0.075, 0.10, 0.125, 0.15]

Fixed from frozen-context:
  PCA dimension = 64
  shrinkage     = 1.0
  gauge mask    = all gauges

Only the original 2006-2010 fit/internal-validation split is used.
The 2011-2014 final test labels are never loaded or evaluated.
"""


from __future__ import print_function

import csv
import math
from pathlib import Path

import numpy as np

import spectra.correction.frozen_context as fctx


RESIDUAL_DIR = fctx.RESIDUAL_DIR
DATASET_PATH = fctx.DATASET_PATH
CTX_TRAIN_PATH = fctx.CTX_TRAIN_PATH
CTX_META_PATH = fctx.CTX_META_PATH

OUT_GRID = RESIDUAL_DIR / "hyperparameter_boundary_sensitivity.csv"
OUT_SUMMARY = RESIDUAL_DIR / "hyperparameter_boundary_sensitivity_summary.csv"

PCA_DIM = 64
SHRINKAGE = 1.0
INTERNAL_VAL_FRAC = 0.15
MAX_ALLOWED_RMSE_DEGRADATION_M = 0.002

RIDGE_ALPHAS = [1000.0]
PEAK_WEIGHTS = [40.0]
CORRECTION_CAPS_M = [0.20,0.25,0.30,0.40,0.50,np.inf,]


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            out = {}

            for key in fieldnames:
                value = row.get(key, "")

                if isinstance(value, float):
                    if math.isfinite(value):
                        out[key] = "{:.8f}".format(value)
                    else:
                        out[key] = ""
                else:
                    out[key] = value

            writer.writerow(out)

    print("[save] {}".format(path))


def load_train_context_cache(ds):
    if not CTX_TRAIN_PATH.exists():
        raise FileNotFoundError(
            "Missing TRAIN context cache: {}".format(CTX_TRAIN_PATH)
        )

    if not CTX_META_PATH.exists():
        raise FileNotFoundError(
            "Missing context metadata: {}".format(CTX_META_PATH)
        )

    ctx_train = np.load(
        CTX_TRAIN_PATH,
        mmap_mode="r",
    )

    expected_shape = ds["train_eta_adcirc"].shape + (64,)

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
    n_train = ds["train_valid_mask"].shape[0]

    n_val = max(
        1,
        int(
            round(
                INTERNAL_VAL_FRAC * n_train
            )
        ),
    )

    n_fit = n_train - n_val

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

    return fit_idx, val_idx


def candidate_key(row):
    return (
        row["val_peak_rmse"],
        row["val_rmse"],
    )


def main():
    fctx.set_seed(fctx.SEED)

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
            raise FileNotFoundError(path)

    ds = np.load(
        DATASET_PATH,
        allow_pickle=True,
    )

    gauge_ids = ds["gauge_ids"]
    n_gauges = len(gauge_ids)

    print("\n[residual TRAIN]")
    print(
        "  shape = {}".format(
            ds["train_eta_spectra"].shape
        )
    )

    print(
        "\n[matched baseline] reconstructing TRAIN clean SPECTRA only ..."
    )

    clean_train, _ = fctx.omap.predict_existing_matched_spectra(
        ds,
        "train",
        gauge_ids,
    )

    print("\n[frozen context cache]")

    ctx_train = load_train_context_cache(ds)

    print(
        "  TRAIN context = {}".format(
            ctx_train.shape
        )
    )

    fit_idx, val_idx = get_split(ds)

    print("\n[exact original frozen-context split]")

    print(
        "  probe fit samples  = {:,}".format(
            len(fit_idx)
        )
    )

    print(
        "  validation samples = {:,}".format(
            len(val_idx)
        )
    )

    baseline_val = fctx.score_cube(
        clean_train[val_idx],
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    print("\n[validation baseline]")

    print(
        "  RMSE      = {:.6f}".format(
            baseline_val["rmse"]
        )
    )

    print(
        "  peak_RMSE = {:.6f}".format(
            baseline_val["peak_rmse"]
        )
    )

    pca_mean, pca_components, explained = fctx.fit_pca(
        ctx_train,
        ds["train_valid_mask"],
        fit_idx,
        max_rows=fctx.PCA_MAX_ROWS,
        seed=fctx.SEED,
    )

    print("\n[fixed choices]")

    print(
        "  PCA dimension = {}".format(
            PCA_DIM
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

    rows = []
    best = None

    total_probe_fits = (
        len(RIDGE_ALPHAS)
        * len(PEAK_WEIGHTS)
    )

    fit_counter = 0

    print("\n[expanded boundary sensitivity]")

    for peak_weight in PEAK_WEIGHTS:

        for alpha in RIDGE_ALPHAS:

            fit_counter += 1

            print(
                "  probe fit {}/{}: peak_weight={:.1f}, alpha={:.1f}".format(
                    fit_counter,
                    total_probe_fits,
                    peak_weight,
                    alpha,
                )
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
                alpha,
                peak_weight,
            )

            for cap_m in CORRECTION_CAPS_M:

                pred_val, corr_val = fctx.apply_raw_correction(
                    clean_train[val_idx],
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

                valid_val = ds["train_valid_mask"][val_idx]
                corr_valid = corr_val[valid_val]

                cap_hit_fraction = float(
                    np.mean(
                        np.abs(corr_valid)
                        >= (
                            cap_m - 1e-8
                        )
                    )
                )

                eligible = (
                    score["rmse"]
                    <= (
                        baseline_val["rmse"]
                        + MAX_ALLOWED_RMSE_DEGRADATION_M
                    )
                )

                row = {
                    "pca_dim": int(PCA_DIM),
                    "shrinkage": float(SHRINKAGE),
                    "gauge_mask": "all-gauges",
                    "alpha": float(alpha),
                    "peak_weight": float(peak_weight),
                    "cap_m": float(cap_m),
                    "val_rmse": float(score["rmse"]),
                    "val_peak_rmse": float(score["peak_rmse"]),
                    "baseline_rmse": float(baseline_val["rmse"]),
                    "baseline_peak_rmse": float(
                        baseline_val["peak_rmse"]
                    ),
                    "rmse_improvement_m": float(
                        baseline_val["rmse"]
                        - score["rmse"]
                    ),
                    "peak_improvement_m": float(
                        baseline_val["peak_rmse"]
                        - score["peak_rmse"]
                    ),
                    "cap_hit_fraction": cap_hit_fraction,
                    "eligible": int(eligible),
                }

                rows.append(row)

                if eligible:
                    if (
                        best is None
                        or candidate_key(row)
                        < candidate_key(best)
                    ):
                        best = dict(row)

    if best is None:
        raise RuntimeError(
            "No eligible boundary-sensitivity configuration found"
        )

    rows_sorted = sorted(
        rows,
        key=lambda row: (
            0 if row["eligible"] else 1,
            row["val_peak_rmse"],
            row["val_rmse"],
        ),
    )

    for rank, row in enumerate(
        rows_sorted,
        start=1,
    ):
        row["validation_rank"] = rank

    alpha_at_boundary = (
        best["alpha"] == max(RIDGE_ALPHAS)
        or best["alpha"] == min(RIDGE_ALPHAS)
    )

    weight_at_boundary = (
        best["peak_weight"] == max(PEAK_WEIGHTS)
        or best["peak_weight"] == min(PEAK_WEIGHTS)
    )

    cap_at_boundary = (
        best["cap_m"] == max(CORRECTION_CAPS_M)
        or best["cap_m"] == min(CORRECTION_CAPS_M)
    )

    print(
        "\n=== VALIDATION-ONLY BOUNDARY SENSITIVITY RESULT ==="
    )

    print(
        "best alpha          = {:.1f}".format(
            best["alpha"]
        )
    )

    print(
        "best peak weight    = {:.1f}".format(
            best["peak_weight"]
        )
    )

    print(
        "best correction cap = {:.3f} m".format(
            best["cap_m"]
        )
    )

    print(
        "validation RMSE      = {:.6f}".format(
            best["val_rmse"]
        )
    )

    print(
        "validation peak RMSE = {:.6f}".format(
            best["val_peak_rmse"]
        )
    )

    print(
        "peak improvement     = {:.6f} m".format(
            best["peak_improvement_m"]
        )
    )

    print(
        "cap-hit fraction     = {:.2f}%".format(
            100.0 * best["cap_hit_fraction"]
        )
    )

    print("\n[boundary status]")

    print(
        "  alpha at tested boundary       = {}".format(
            alpha_at_boundary
        )
    )

    print(
        "  peak weight at tested boundary = {}".format(
            weight_at_boundary
        )
    )

    print(
        "  cap at tested boundary         = {}".format(
            cap_at_boundary
        )
    )

    print("\n[top 10 validation configurations]")

    print(
        "{:>4s} {:>9s} {:>9s} {:>8s} {:>11s} {:>10s} {:>8s}".format(
            "rank",
            "alpha",
            "peak_w",
            "cap_m",
            "peak_RMSE",
            "RMSE",
            "cap_hit",
        )
    )

    for row in rows_sorted[:10]:
        print(
            "{:>4d} {:>9.1f} {:>9.1f} {:>8.3f} {:>11.6f} {:>10.6f} {:>7.2f}%".format(
                int(row["validation_rank"]),
                row["alpha"],
                row["peak_weight"],
                row["cap_m"],
                row["val_peak_rmse"],
                row["val_rmse"],
                100.0 * row["cap_hit_fraction"],
            )
        )

    grid_fields = [
        "validation_rank",
        "pca_dim",
        "shrinkage",
        "gauge_mask",
        "alpha",
        "peak_weight",
        "cap_m",
        "val_rmse",
        "val_peak_rmse",
        "baseline_rmse",
        "baseline_peak_rmse",
        "rmse_improvement_m",
        "peak_improvement_m",
        "cap_hit_fraction",
        "eligible",
    ]

    write_csv(
        OUT_GRID,
        rows_sorted,
        grid_fields,
    )

    summary_row = {
        "analysis": "validation-only boundary sensitivity",
        "fit_period": "2006-2010 first 85%",
        "validation_period": "2006-2010 last 15%",
        "final_test_used": "NO",
        "pca_dim_fixed": int(PCA_DIM),
        "shrinkage_fixed": float(SHRINKAGE),
        "gauge_mask_fixed": "all-gauges",
        "best_alpha": best["alpha"],
        "best_peak_weight": best["peak_weight"],
        "best_cap_m": best["cap_m"],
        "val_rmse": best["val_rmse"],
        "val_peak_rmse": best["val_peak_rmse"],
        "baseline_rmse": best["baseline_rmse"],
        "baseline_peak_rmse": best["baseline_peak_rmse"],
        "rmse_improvement_m": best["rmse_improvement_m"],
        "peak_improvement_m": best["peak_improvement_m"],
        "cap_hit_fraction": best["cap_hit_fraction"],
        "alpha_at_boundary": int(alpha_at_boundary),
        "peak_weight_at_boundary": int(weight_at_boundary),
        "cap_at_boundary": int(cap_at_boundary),
    }

    write_csv(
        OUT_SUMMARY,
        [summary_row],
        list(summary_row.keys()),
    )

    print(
        "\nIMPORTANT: No 2011-2014 final-test labels were loaded or evaluated."
    )

    print(
        "This script does not overwrite the final frozen-context model."
    )


if __name__ == "__main__":
    main()
