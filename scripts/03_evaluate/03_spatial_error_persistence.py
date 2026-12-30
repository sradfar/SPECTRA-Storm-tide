#!/usr/bin/env python3
"""
Spatial-error diagnostics for SPECTRA runs.

This version does NOT trust spectra.config paths. It scans the full outputs
tree for folders containing both required metric files and matches them by
GCM + split name.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from spectra import paths

DL_ROOT = paths.OUTPUT_DIR

GCMS = ["MPI", "AWI", "MRI", "BCC", "MIROC", "CNRM", "IPSL"]
SPLITS = ["future_period", "past_only"]

# Reference (non-GCM) configuration included in the cross-config
# pairwise diagnostic: the final NCEP run.
REF_LABEL = "ncep"
REF_DIR   = DL_ROOT / "spectra_ncep"

RMSE_FILE = "test_per_gauge.csv"
PEAK_FILE = "test_peak_metrics_pact_table3.csv"

OUTPUT_DIR = Path("./spatial_error_diagnostics")
OUTPUT_DIR.mkdir(exist_ok=True)


def scan_complete_metric_dirs():
    found = []
    for rmse_path in DL_ROOT.rglob(RMSE_FILE):
        d = rmse_path.parent
        peak_path = d / PEAK_FILE
        if peak_path.exists():
            newest = max(rmse_path.stat().st_mtime, peak_path.stat().st_mtime)
            found.append((newest, d))
    return found


def choose_metric_dir(all_dirs, gcm, split):
    gcm_key = gcm.lower()
    split_key = split.lower()

    matches = [
        (mtime, d)
        for mtime, d in all_dirs
        if gcm_key in str(d).lower() and split_key in str(d).lower()
    ]

    if not matches:
        return None

    matches.sort(key=lambda x: x[0], reverse=True)
    return matches[0][1]


def load_metrics(label, metric_dir):
    rmse = pd.read_csv(metric_dir / RMSE_FILE)
    peak = pd.read_csv(metric_dir / PEAK_FILE)

    rmse["gauge_id"] = rmse["gauge_id"].astype(str)
    peak["gauge_id"] = peak["gauge_id"].astype(str)
    peak["top_pct"] = pd.to_numeric(peak["top_pct"], errors="coerce")

    rmse = rmse[["gauge_id", "rmse"]].rename(columns={"rmse": "all_rmse"})

    peak = peak[
        (peak["target"].astype(str) == "storm_tide")
        & np.isclose(peak["top_pct"], 5.0, equal_nan=False)
    ][["gauge_id", "peak_rmse"]]

    out = rmse.merge(peak, on="gauge_id", how="inner")
    out["configuration"] = label
    return out


def safe_spearman(x, y):
    pair = pd.concat(
        [pd.Series(x, name="x"), pd.Series(y, name="y")],
        axis=1
    ).dropna()

    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, np.nan, len(pair)

    rho, p = spearmanr(pair["x"], pair["y"])
    return float(rho), float(p), len(pair)


def pairwise_configurations(all_data):
    cols = [
        "configuration_1", "configuration_2",
        "n_common_gauges", "spearman_rho", "p_value"
    ]

    pivot = all_data.pivot(
        index="gauge_id",
        columns="configuration",
        values="all_rmse"
    )

    rows = []
    for c1, c2 in combinations(pivot.columns, 2):
        rho, p, n = safe_spearman(pivot[c1], pivot[c2])
        rows.append({
            "configuration_1": c1,
            "configuration_2": c2,
            "n_common_gauges": n,
            "spearman_rho": rho,
            "p_value": p,
        })

    return pd.DataFrame(rows, columns=cols)


def alltime_vs_peak(all_data):
    rows = []
    for label, g in all_data.groupby("configuration", sort=False):
        g = g.set_index("gauge_id")
        rho, p, n = safe_spearman(g["all_rmse"], g["peak_rmse"])
        rows.append({
            "configuration": label,
            "n_gauges": n,
            "spearman_rho": rho,
            "p_value": p,
        })
    return pd.DataFrame(rows)


def past_future(all_data, metric):
    rows = []

    for gcm in GCMS:
        past = all_data.loc[
            all_data["configuration"] == f"{gcm}_past_only",
            ["gauge_id", metric]
        ].set_index("gauge_id")[metric]

        future = all_data.loc[
            all_data["configuration"] == f"{gcm}_future_period",
            ["gauge_id", metric]
        ].set_index("gauge_id")[metric]

        rho, p, n = safe_spearman(past, future)

        rows.append({
            "gcm": gcm,
            "metric": metric,
            "n_common_gauges": n,
            "spearman_rho": rho,
            "p_value": p,
        })

    return pd.DataFrame(rows)


def summarize(values, label):
    values = pd.Series(values).dropna()
    return {
        "diagnostic": label,
        "n": len(values),
        "median_rho": values.median() if len(values) else np.nan,
        "mean_rho": values.mean() if len(values) else np.nan,
        "min_rho": values.min() if len(values) else np.nan,
        "max_rho": values.max() if len(values) else np.nan,
    }


def main():
    print(f"Scanning all metric folders under:\n{DL_ROOT}\n")
    all_dirs = scan_complete_metric_dirs()
    print(f"Found {len(all_dirs)} folders containing both metric files.\n")

    frames = []

    for gcm in GCMS:
        for split in SPLITS:
            label = f"{gcm}_{split}"
            metric_dir = choose_metric_dir(all_dirs, gcm, split)

            if metric_dir is None:
                print(f"SKIP {label}: no matching complete metric folder")
                continue

            print(f"LOAD {label}")
            print(f"     {metric_dir}")

            df = load_metrics(label, metric_dir)
            frames.append(df)

    if (REF_DIR / RMSE_FILE).exists() and (REF_DIR / PEAK_FILE).exists():
        print(f"LOAD {REF_LABEL}")
        print(f"     {REF_DIR}")
        frames.append(load_metrics(REF_LABEL, REF_DIR))
    else:
        print(f"NOTE: reference run {REF_DIR} has no metric files; "
              f"skipping {REF_LABEL} (per-GCM past/future rho unaffected)")

    if not frames:
        raise RuntimeError("No metric data found.")

    all_data = pd.concat(frames, ignore_index=True)

    pairwise = pairwise_configurations(all_data)
    all_vs_peak = alltime_vs_peak(all_data)
    past_future_all = past_future(all_data, "all_rmse")
    past_future_peak = past_future(all_data, "peak_rmse")

    summary = pd.DataFrame([
        summarize(
            pairwise["spearman_rho"],
            "pairwise_alltime_rmse_across_configurations"
        ),
        summarize(
            all_vs_peak["spearman_rho"],
            "alltime_vs_top5_rmse_within_configuration"
        ),
        summarize(
            past_future_all["spearman_rho"],
            "past_vs_future_alltime_rmse"
        ),
        summarize(
            past_future_peak["spearman_rho"],
            "past_vs_future_top5_rmse"
        ),
    ])

    pairwise.to_csv(OUTPUT_DIR / "01_pairwise_spatial_consistency.csv", index=False)
    all_vs_peak.to_csv(OUTPUT_DIR / "02_alltime_vs_top5_by_configuration.csv", index=False)
    past_future_all.to_csv(OUTPUT_DIR / "03_past_vs_future_alltime.csv", index=False)
    past_future_peak.to_csv(OUTPUT_DIR / "04_past_vs_future_top5.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

    print("\n" + "=" * 80)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("=" * 80)
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
