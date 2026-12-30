#!/usr/bin/env python3
"""
Upper-tail-conditioned forcing diagnostics for SPECTRA CMIP6 experiments.

Purpose
-------
This diagnostic directly addresses the question:

    Are future upper-tail storm-tide cases associated with stronger or
    structurally different atmospheric forcing histories?

It reads the same preprocessed SPECTRA HDF5 forcing tensors used by the model:

    forcing: shape (n_samples, 5, n_forcing_nodes, 3)
    target : shape (n_samples, 12, n_gauges)
    season : shape (n_samples,)

The default forcing-feature order is assumed to be:

    forcing[..., 0] = u10
    forcing[..., 1] = frozen
    forcing[..., 2] = pressure anomaly p'

For each GCM, split, and gauge, the script:

1. Selects the paper evaluation period:
      historical/past: 2008--2014
      future        : 2070--2099

2. Defines gauge-specific upper-tail cases from ADCIRC/SPECTRA target storm tide:
      default: top 5% of max storm tide across the 12-step target trajectory

3. For those upper-tail samples only, summarizes the forcing-history intensity:
      max wind speed
      wind-stress proxy U^2
      pressure deficit = -min(p')
      graph-edge pressure-gradient proxy, if graph metadata exist

4. Compares future vs historical upper-tail forcing at each gauge.

5. Merges these forcing changes with existing per-gauge SPECTRA error metrics:
      test_per_gauge.csv
      test_peak_metrics_pact_table3.csv

6. Reports whether changes in upper-tail forcing explain changes in upper-tail RMSE.

Main outputs
------------
Written to ./upper_tail_conditioned_forcing_diagnostics/

00_loaded_error_metrics.csv
01_error_change_by_gauge.csv
02_upper_tail_forcing_by_gauge_split.csv
03_upper_tail_forcing_future_minus_past_by_gauge.csv
04_upper_tail_forcing_error_merged_by_gauge.csv
05_within_gcm_gauge_correlations.csv
06_past_future_tail_forcing_spatial_correlations.csv
07_future_tail_exceedance_above_past_tail_forcing_thresholds.csv
08_gcm_mean_upper_tail_forcing_error_summary.csv
09_across_gcm_correlations.csv

Run
---
python 04_tail_forcing_diagnostics.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from spectra import paths


# =============================================================================
# USER SETTINGS
# =============================================================================

ROOT = paths.WORK_DIR
DL_ROOT = paths.OUTPUT_DIR

GCMS = ["MPI", "AWI", "MRI", "BCC", "MIROC", "CNRM", "IPSL"]

# HDF5 files directly used by SPECTRA. If these are missing, the script falls
# back to outputs/new_runs.
H5_MAP = {
    gcm: {
        "past": DL_ROOT / f"pact_{gcm}_hist_hybrid.h5",
        "future": DL_ROOT / f"pact_{gcm}_future_hybrid.h5",
    }
    for gcm in GCMS
}

PAST_YEARS = np.arange(2008, 2015)
FUTURE_YEARS = np.arange(2070, 2100)

# Existing SPECTRA evaluation metric files.
RMSE_FILE = "test_per_gauge.csv"
PEAK_FILE = "test_peak_metrics_pact_table3.csv"

OUTPUT_DIR = Path("./upper_tail_conditioned_forcing_diagnostics")
OUTPUT_DIR.mkdir(exist_ok=True)

# HDF5 processing chunk size. Increase if memory allows.
CHUNK_SIZE = 512

# Feature order in forcing[..., feature].
U_INDEX = 0
V_INDEX = 1
P_INDEX = 2

# Upper-tail definition.
TOP_PCT = 5.0

# Selection mode:
#   "max_horizon"     : use max target storm tide over the 12-step trajectory.
#   "flat_any_horizon": threshold all target values across horizons, then select
#                       samples where any horizon exceeds the threshold.
#
# max_horizon is recommended because this is a sample-level forcing-history
# diagnostic and avoids repeated counting of the same forcing history.
TAIL_SELECTION_MODE = "max_horizon"

# Save per-gauge tail sample values for key metrics. This can become large.
SAVE_TAIL_SAMPLE_VALUES = False

# Compute graph-edge pressure-gradient proxy if forcing_edge_index and node
# coordinates are available in the HDF5 files.
COMPUTE_EDGE_PRESSURE_GRADIENT = True

# Key forcing metrics used for compact summaries and exceedance diagnostics.
KEY_FORCE_METRICS = [
    "wind_max",
    "wind2_max",
    "pressure_deficit_max",
    "pgrad_edge_max",
]


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def safe_spearman(x, y) -> Tuple[float, float, int]:
    pair = pd.concat(
        [pd.Series(x, name="x"), pd.Series(y, name="y")],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return np.nan, np.nan, int(len(pair))

    rho, p = spearmanr(pair["x"], pair["y"])
    return float(rho), float(p), int(len(pair))


def q(x, prob: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.quantile(x, prob))


def summarize_array(x, prefix: str) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_q50": np.nan,
            f"{prefix}_q90": np.nan,
            f"{prefix}_q95": np.nan,
            f"{prefix}_q99": np.nan,
            f"{prefix}_max": np.nan,
        }

    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_q50": float(np.quantile(x, 0.50)),
        f"{prefix}_q90": float(np.quantile(x, 0.90)),
        f"{prefix}_q95": float(np.quantile(x, 0.95)),
        f"{prefix}_q99": float(np.quantile(x, 0.99)),
        f"{prefix}_max": float(np.max(x)),
    }


def contiguous_blocks(indices: np.ndarray) -> Iterable[Tuple[int, int]]:
    """Yield [start, end) contiguous blocks from a sorted integer index array."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return

    start = int(indices[0])
    prev = int(indices[0])

    for val in indices[1:]:
        val = int(val)
        if val == prev + 1:
            prev = val
            continue
        yield start, prev + 1
        start = val
        prev = val

    yield start, prev + 1


def split_block(start: int, end: int, chunk_size: int) -> Iterable[Tuple[int, int]]:
    for s in range(start, end, chunk_size):
        yield s, min(s + chunk_size, end)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)
    lat2 = np.deg2rad(lat2)
    lon2 = np.deg2rad(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return 6371.0 * c


def decode_bytes_array(x: np.ndarray) -> List[str]:
    out = []
    for v in x:
        if isinstance(v, bytes):
            out.append(v.decode("utf-8", errors="ignore"))
        else:
            out.append(str(v))
    return out


def resolve_h5_path(gcm: str, split: str) -> Path:
    p = H5_MAP[gcm][split]
    if p.exists():
        return p

    if split == "past":
        alt = DL_ROOT / "new_runs" / f"pact_{gcm}_hist_hybrid.h5"
    else:
        alt = DL_ROOT / "new_runs" / f"pact_{gcm}_future_hybrid.h5"

    if alt.exists():
        return alt

    raise FileNotFoundError(f"Cannot find HDF5 for {gcm} {split}: tried {p} and {alt}")


def metric_split_label(split: str) -> str:
    return "past_only" if split == "past" else "future_period"


# =============================================================================
# LOAD EXISTING ERROR METRICS
# =============================================================================

def scan_complete_metric_dirs() -> List[Tuple[float, Path]]:
    found = []
    for rmse_path in DL_ROOT.rglob(RMSE_FILE):
        d = rmse_path.parent
        peak_path = d / PEAK_FILE
        if peak_path.exists():
            newest = max(rmse_path.stat().st_mtime, peak_path.stat().st_mtime)
            found.append((newest, d))
    return found


def choose_metric_dir(all_dirs: List[Tuple[float, Path]], gcm: str, split_name: str) -> Optional[Path]:
    gcm_key = gcm.lower()
    split_key = split_name.lower()

    matches = [
        (mtime, d)
        for mtime, d in all_dirs
        if gcm_key in str(d).lower() and split_key in str(d).lower()
    ]
    if not matches:
        return None

    matches.sort(key=lambda x: x[0], reverse=True)
    return matches[0][1]


def load_metrics(label: str, metric_dir: Path) -> pd.DataFrame:
    rmse = pd.read_csv(metric_dir / RMSE_FILE)
    peak = pd.read_csv(metric_dir / PEAK_FILE)

    rmse["gauge_id"] = rmse["gauge_id"].astype(str)
    peak["gauge_id"] = peak["gauge_id"].astype(str)
    peak["top_pct"] = pd.to_numeric(peak["top_pct"], errors="coerce")

    rmse = rmse[["gauge_id", "rmse"]].rename(columns={"rmse": "all_rmse"})

    peak = peak[
        (peak["target"].astype(str) == "storm_tide")
        & np.isclose(peak["top_pct"], TOP_PCT, equal_nan=False)
    ][["gauge_id", "peak_rmse"]]

    out = rmse.merge(peak, on="gauge_id", how="inner")
    out["configuration"] = label
    return out


def load_all_error_data() -> pd.DataFrame:
    print(f"Scanning SPECTRA metric folders under:\n{DL_ROOT}\n")
    all_dirs = scan_complete_metric_dirs()
    print(f"Found {len(all_dirs)} folders containing both metric files.\n")

    frames = []
    for gcm in GCMS:
        for split_name in ["past_only", "future_period"]:
            label = f"{gcm}_{split_name}"
            metric_dir = choose_metric_dir(all_dirs, gcm, split_name)
            if metric_dir is None:
                print(f"SKIP metrics {label}: no matching complete metric folder")
                continue

            print(f"LOAD metrics {label}")
            print(f"     {metric_dir}")
            frames.append(load_metrics(label, metric_dir))

    if not frames:
        raise RuntimeError("No SPECTRA metric data found.")

    all_data = pd.concat(frames, ignore_index=True)
    all_data.to_csv(OUTPUT_DIR / "00_loaded_error_metrics.csv", index=False)
    return all_data


def error_change_by_gauge(all_error_data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for gcm in GCMS:
        past = all_error_data[
            all_error_data["configuration"] == f"{gcm}_past_only"
        ].set_index("gauge_id")
        future = all_error_data[
            all_error_data["configuration"] == f"{gcm}_future_period"
        ].set_index("gauge_id")

        common = past.index.intersection(future.index)
        if len(common) == 0:
            continue

        for gauge_id in common:
            row = {
                "gcm": gcm,
                "gauge_id": gauge_id,
                "past_all_rmse": float(past.loc[gauge_id, "all_rmse"]),
                "future_all_rmse": float(future.loc[gauge_id, "all_rmse"]),
                "past_peak_rmse": float(past.loc[gauge_id, "peak_rmse"]),
                "future_peak_rmse": float(future.loc[gauge_id, "peak_rmse"]),
            }
            row["delta_all_rmse"] = row["future_all_rmse"] - row["past_all_rmse"]
            row["delta_peak_rmse"] = row["future_peak_rmse"] - row["past_peak_rmse"]
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "01_error_change_by_gauge.csv", index=False)
    return out


# =============================================================================
# HDF5 FORCING AND TARGET PROCESSING
# =============================================================================

def get_edge_geometry(h: h5py.File) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    required = ["forcing_edge_index", "forcing_node_lat", "forcing_node_lon"]
    if not all(k in h for k in required):
        return None

    edge_index = h["forcing_edge_index"][:]
    if edge_index.shape[0] != 2:
        return None

    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)
    lat = h["forcing_node_lat"][:].astype(float)
    lon = h["forcing_node_lon"][:].astype(float)

    dist_km = haversine_km(lat[src], lon[src], lat[dst], lon[dst])
    dist_km = np.maximum(dist_km, 1.0e-6)
    return src, dst, dist_km.astype(np.float32)


def get_gauge_ids(h: h5py.File) -> List[str]:
    if "gauge_metadata/gauge_id" in h:
        return decode_bytes_array(h["gauge_metadata/gauge_id"][:])
    n_g = h["target"].shape[2]
    return [str(i) for i in range(n_g)]


def compute_chunk_forcing_metrics(
    F: np.ndarray,
    edge_geom: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """
    Compute sample-level forcing-history metrics.

    F shape: (n, 5, n_nodes, 3)
    Output arrays have length n.
    """
    u = F[..., U_INDEX].astype(np.float32)
    v = F[..., V_INDEX].astype(np.float32)
    p = F[..., P_INDEX].astype(np.float32)

    wind = np.sqrt(u * u + v * v)
    wind2 = wind * wind

    n = F.shape[0]
    wind_flat = wind.reshape(n, -1)
    wind2_flat = wind2.reshape(n, -1)
    p_flat = p.reshape(n, -1)

    # p is assumed to be p'. Positive pressure_deficit means stronger low anomaly.
    pdef_flat = -p_flat

    out = {
        "wind_max": np.max(wind_flat, axis=1),
        "wind_p95": np.quantile(wind_flat, 0.95, axis=1),
        "wind_p99": np.quantile(wind_flat, 0.99, axis=1),
        "wind_mean": np.mean(wind_flat, axis=1),

        "wind2_max": np.max(wind2_flat, axis=1),
        "wind2_p95": np.quantile(wind2_flat, 0.95, axis=1),
        "wind2_p99": np.quantile(wind2_flat, 0.99, axis=1),
        "wind2_mean": np.mean(wind2_flat, axis=1),

        "pprime_min": np.min(p_flat, axis=1),
        "pprime_p05": np.quantile(p_flat, 0.05, axis=1),
        "pressure_deficit_max": np.max(pdef_flat, axis=1),
        "pressure_deficit_p95": np.quantile(pdef_flat, 0.95, axis=1),
        "pressure_deficit_p99": np.quantile(pdef_flat, 0.99, axis=1),
        "pressure_deficit_mean": np.mean(pdef_flat, axis=1),
    }

    if COMPUTE_EDGE_PRESSURE_GRADIENT and edge_geom is not None:
        src, dst, dist_km = edge_geom
        p_edge_diff = np.abs(p[:, :, src] - p[:, :, dst]) / dist_km[None, None, :]
        pgrad_flat = p_edge_diff.reshape(n, -1)
        out.update({
            "pgrad_edge_max": np.max(pgrad_flat, axis=1),
            "pgrad_edge_p95": np.quantile(pgrad_flat, 0.95, axis=1),
            "pgrad_edge_p99": np.quantile(pgrad_flat, 0.99, axis=1),
            "pgrad_edge_mean": np.mean(pgrad_flat, axis=1),
        })

    return out


def compute_selected_sample_forcing_metrics(
    h: h5py.File,
    idx: np.ndarray,
    edge_geom: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    forcing = h["forcing"]
    season = h["season"]

    frames = []
    for block_start, block_end in contiguous_blocks(idx):
        for start, end in split_block(block_start, block_end, CHUNK_SIZE):
            F = forcing[start:end]
            metrics = compute_chunk_forcing_metrics(F, edge_geom)
            df = pd.DataFrame(metrics)
            df.insert(0, "sample_index", np.arange(start, end, dtype=np.int64))
            df.insert(1, "season", season[start:end].astype(int))
            frames.append(df)

    return pd.concat(frames, ignore_index=True)


def read_selected_targets(h: h5py.File, idx: np.ndarray) -> np.ndarray:
    target = h["target"]
    frames = []
    for block_start, block_end in contiguous_blocks(idx):
        for start, end in split_block(block_start, block_end, CHUNK_SIZE):
            frames.append(target[start:end].astype(np.float32))
    return np.concatenate(frames, axis=0)


def target_scalar_for_gauge(target_sel: np.ndarray, gauge_index: int) -> np.ndarray:
    """
    Convert target trajectory to one scalar per sample for upper-tail selection.
    """
    y = target_sel[:, :, gauge_index]

    if TAIL_SELECTION_MODE == "max_horizon":
        return np.nanmax(y, axis=1)

    if TAIL_SELECTION_MODE == "flat_any_horizon":
        # Return a sample-level score. The actual threshold is computed from all
        # horizon values in select_tail_mask_for_gauge().
        return np.nanmax(y, axis=1)

    raise ValueError(f"Unknown TAIL_SELECTION_MODE: {TAIL_SELECTION_MODE}")


def select_tail_mask_for_gauge(target_sel: np.ndarray, gauge_index: int) -> Tuple[np.ndarray, float, float]:
    """
    Return sample-level top-tail mask, threshold, and mean selected target value.
    """
    y = target_sel[:, :, gauge_index]

    if TAIL_SELECTION_MODE == "max_horizon":
        score = np.nanmax(y, axis=1)
        threshold = q(score, 1.0 - TOP_PCT / 100.0)
        mask = score >= threshold
        selected_mean = float(np.nanmean(score[mask])) if np.any(mask) else np.nan
        return mask, threshold, selected_mean

    if TAIL_SELECTION_MODE == "flat_any_horizon":
        threshold = q(y.reshape(-1), 1.0 - TOP_PCT / 100.0)
        mask = np.nanmax(y >= threshold, axis=1).astype(bool)
        score = np.nanmax(y, axis=1)
        selected_mean = float(np.nanmean(score[mask])) if np.any(mask) else np.nan
        return mask, threshold, selected_mean

    raise ValueError(f"Unknown TAIL_SELECTION_MODE: {TAIL_SELECTION_MODE}")


def process_gcm_split(gcm: str, split: str, years: np.ndarray):
    h5_path = resolve_h5_path(gcm, split)
    print(f"\nOPEN {gcm} {split}: {h5_path}")

    with h5py.File(h5_path, "r") as h:
        for key in ["forcing", "target", "season"]:
            if key not in h:
                raise KeyError(f"{h5_path} does not contain required dataset '{key}'")

        season = h["season"][:]
        idx = np.where(np.isin(season, years))[0].astype(np.int64)
        if idx.size == 0:
            raise RuntimeError(f"No samples found for {gcm} {split} years {years[0]}-{years[-1]}")

        print(f"     forcing shape: {h['forcing'].shape}")
        print(f"     target shape : {h['target'].shape}")
        print(f"     selected samples: {idx.size}, years {years[0]}-{years[-1]}")

        gauge_ids = get_gauge_ids(h)
        edge_geom = get_edge_geometry(h)
        if edge_geom is None:
            print("     edge pressure-gradient proxy: skipped")
        else:
            print(f"     edge pressure-gradient proxy: {len(edge_geom[0])} edges")

        forcing_df = compute_selected_sample_forcing_metrics(h, idx, edge_geom)
        target_sel = read_selected_targets(h, idx)

    metric_cols = [
        c for c in forcing_df.columns
        if c not in {"sample_index", "season"}
        and np.issubdtype(forcing_df[c].dtype, np.number)
    ]

    rows = []
    tail_value_rows = []

    for gj, gauge_id in enumerate(gauge_ids):
        mask, threshold, tail_target_mean = select_tail_mask_for_gauge(target_sel, gj)
        if not np.any(mask):
            continue

        gtail = forcing_df.loc[mask, metric_cols]

        row = {
            "gcm": gcm,
            "split": split,
            "gauge_index": gj,
            "gauge_id": gauge_id,
            "n_samples": int(len(forcing_df)),
            "n_tail_samples": int(mask.sum()),
            "tail_pct_actual": 100.0 * float(mask.mean()),
            "target_tail_threshold": float(threshold),
            "target_tail_mean": float(tail_target_mean),
            "h5_path": str(h5_path),
        }

        for col in metric_cols:
            row.update(summarize_array(gtail[col].values, col))

        rows.append(row)

        if SAVE_TAIL_SAMPLE_VALUES:
            tmp = forcing_df.loc[mask, ["sample_index", "season"] + [m for m in KEY_FORCE_METRICS if m in forcing_df.columns]].copy()
            tmp.insert(0, "gcm", gcm)
            tmp.insert(1, "split", split)
            tmp.insert(2, "gauge_id", gauge_id)
            tmp.insert(3, "gauge_index", gj)
            tail_value_rows.append(tmp)

    summary = pd.DataFrame(rows)
    tail_values = pd.concat(tail_value_rows, ignore_index=True) if tail_value_rows else None

    del forcing_df, target_sel
    return summary, tail_values


# =============================================================================
# FUTURE-PAST FORCING CHANGES AND EXCEEDANCE
# =============================================================================

def upper_tail_forcing_future_minus_past(summary: pd.DataFrame) -> pd.DataFrame:
    meta_cols = {
        "gcm", "split", "gauge_index", "gauge_id", "n_samples", "n_tail_samples",
        "tail_pct_actual", "h5_path",
    }
    value_cols = [
        c for c in summary.columns
        if c not in meta_cols and np.issubdtype(summary[c].dtype, np.number)
    ]

    rows = []
    for gcm in GCMS:
        past = summary[(summary["gcm"] == gcm) & (summary["split"] == "past")].set_index("gauge_id")
        future = summary[(summary["gcm"] == gcm) & (summary["split"] == "future")].set_index("gauge_id")
        common = past.index.intersection(future.index)
        if len(common) == 0:
            continue

        for gauge_id in common:
            p = past.loc[gauge_id]
            f = future.loc[gauge_id]
            row = {
                "gcm": gcm,
                "gauge_id": gauge_id,
                "gauge_index": int(p["gauge_index"]),
                "past_n_samples": int(p["n_samples"]),
                "future_n_samples": int(f["n_samples"]),
                "past_n_tail_samples": int(p["n_tail_samples"]),
                "future_n_tail_samples": int(f["n_tail_samples"]),
            }
            for col in value_cols:
                pval = float(p[col])
                fval = float(f[col])
                row[f"past_{col}"] = pval
                row[f"future_{col}"] = fval
                row[f"delta_{col}"] = fval - pval
                row[f"pct_delta_{col}"] = 100.0 * (fval - pval) / abs(pval) if np.isfinite(pval) and abs(pval) > 0 else np.nan
            rows.append(row)

    return pd.DataFrame(rows)


def future_exceedance_from_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate exceedance from gauge-level summary values.

    This does not use the full tail-sample distributions. It asks whether future
    summary quantiles/max values are above historical tail-forcing q95/q99 values.
    For exact sample-level exceedance, set SAVE_TAIL_SAMPLE_VALUES=True and extend
    this function to use the saved tail-sample CSV.
    """
    rows = []
    metrics = [m for m in KEY_FORCE_METRICS if f"{m}_q95" in summary.columns]

    for gcm in GCMS:
        past = summary[(summary["gcm"] == gcm) & (summary["split"] == "past")].set_index("gauge_id")
        future = summary[(summary["gcm"] == gcm) & (summary["split"] == "future")].set_index("gauge_id")
        common = past.index.intersection(future.index)
        for gauge_id in common:
            row = {"gcm": gcm, "gauge_id": gauge_id}
            for m in metrics:
                row[f"{m}_hist_tail_q95"] = float(past.loc[gauge_id, f"{m}_q95"])
                row[f"{m}_hist_tail_q99"] = float(past.loc[gauge_id, f"{m}_q99"])
                row[f"{m}_future_tail_q95_gt_hist_tail_q95"] = int(future.loc[gauge_id, f"{m}_q95"] > past.loc[gauge_id, f"{m}_q95"])
                row[f"{m}_future_tail_q99_gt_hist_tail_q99"] = int(future.loc[gauge_id, f"{m}_q99"] > past.loc[gauge_id, f"{m}_q99"])
                row[f"{m}_future_tail_max_gt_hist_tail_q99"] = int(future.loc[gauge_id, f"{m}_max"] > past.loc[gauge_id, f"{m}_q99"])
            rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# CORRELATION DIAGNOSTICS
# =============================================================================

def forcing_error_merged_by_gauge(forcing_delta: pd.DataFrame, error_delta: pd.DataFrame) -> pd.DataFrame:
    merged = forcing_delta.merge(error_delta, on=["gcm", "gauge_id"], how="left")
    merged.to_csv(OUTPUT_DIR / "04_upper_tail_forcing_error_merged_by_gauge.csv", index=False)
    return merged


def within_gcm_gauge_correlations(merged: pd.DataFrame) -> pd.DataFrame:
    """
    For each GCM, correlate gauge-level future-minus-past upper-tail forcing
    changes with gauge-level future-minus-past upper-tail RMSE changes.
    """
    forcing_delta_cols = [
        c for c in merged.columns
        if c.startswith("delta_")
        and c not in {"delta_all_rmse", "delta_peak_rmse"}
        and any(key in c for key in ["wind", "pressure", "pgrad", "target_tail"])
    ]

    error_cols = ["delta_peak_rmse", "future_peak_rmse", "past_peak_rmse", "delta_all_rmse"]

    rows = []
    for gcm, g in merged.groupby("gcm", sort=False):
        for fcol in forcing_delta_cols:
            for ecol in error_cols:
                if ecol not in g.columns:
                    continue
                rho, p, n = safe_spearman(g[fcol], g[ecol])
                rows.append({
                    "gcm": gcm,
                    "forcing_change_metric": fcol,
                    "error_metric": ecol,
                    "n_gauges": n,
                    "spearman_rho": rho,
                    "p_value": p,
                })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["priority"] = 0
        out.loc[out["error_metric"].str.contains("peak"), "priority"] += 1
        for pat in ["delta_wind2_max_q99", "delta_wind_max_q99", "delta_pressure_deficit_max_q99", "delta_pgrad_edge_max_q99", "delta_target_tail_mean"]:
            out.loc[out["forcing_change_metric"].str.contains(pat, regex=False), "priority"] += 1
        out = out.sort_values(["priority", "gcm", "error_metric", "spearman_rho"], ascending=[False, True, True, False]).drop(columns="priority")

    out.to_csv(OUTPUT_DIR / "05_within_gcm_gauge_correlations.csv", index=False)
    return out


def past_future_tail_forcing_spatial_correlations(summary: pd.DataFrame) -> pd.DataFrame:
    """
    For each GCM, measure whether gauge-level upper-tail forcing diagnostics have
    similar spatial rank structure in historical and future periods.
    """
    candidate_cols = [
        c for c in summary.columns
        if np.issubdtype(summary[c].dtype, np.number)
        and any(key in c for key in ["wind", "pressure", "pgrad", "target_tail"])
        and not c.startswith("n_")
    ]

    rows = []
    for gcm in GCMS:
        past = summary[(summary["gcm"] == gcm) & (summary["split"] == "past")].set_index("gauge_id")
        future = summary[(summary["gcm"] == gcm) & (summary["split"] == "future")].set_index("gauge_id")
        common = past.index.intersection(future.index)
        if len(common) == 0:
            continue

        past = past.loc[common]
        future = future.loc[common]

        for col in candidate_cols:
            rho, p, n = safe_spearman(past[col], future[col])
            rows.append({
                "gcm": gcm,
                "tail_forcing_metric": col,
                "n_gauges": n,
                "past_future_spearman_rho": rho,
                "p_value": p,
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["priority"] = 0
        for pat in ["wind2_max_q99", "wind_max_q99", "pressure_deficit_max_q99", "pgrad_edge_max_q99", "target_tail_mean"]:
            out.loc[out["tail_forcing_metric"].str.contains(pat, regex=False), "priority"] += 1
        out = out.sort_values(["priority", "gcm", "past_future_spearman_rho"], ascending=[False, True, False]).drop(columns="priority")

    out.to_csv(OUTPUT_DIR / "06_past_future_tail_forcing_spatial_correlations.csv", index=False)
    return out


def gcm_mean_summary_and_correlations(merged: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate gauge-level forcing and error changes to one row per GCM, then
    compute across-GCM correlations. With n=7, these are exploratory.
    """
    numeric_cols = [c for c in merged.columns if np.issubdtype(merged[c].dtype, np.number)]

    rows = []
    for gcm, g in merged.groupby("gcm", sort=False):
        row = {"gcm": gcm, "n_gauges": int(g["gauge_id"].nunique())}
        for col in numeric_cols:
            if col in {"gauge_index", "past_n_samples", "future_n_samples"}:
                continue
            row[f"mean_{col}"] = float(np.nanmean(g[col].values))
            row[f"median_{col}"] = float(np.nanmedian(g[col].values))

        # Error spatial persistence for this GCM.
        rho_peak, p_peak, n_peak = safe_spearman(g["past_peak_rmse"], g["future_peak_rmse"])
        rho_all, p_all, n_all = safe_spearman(g["past_all_rmse"], g["future_all_rmse"])
        row["past_future_peak_rmse_spearman"] = rho_peak
        row["past_future_peak_rmse_p"] = p_peak
        row["past_future_all_rmse_spearman"] = rho_all
        row["past_future_all_rmse_p"] = p_all
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "08_gcm_mean_upper_tail_forcing_error_summary.csv", index=False)

    forcing_cols = [
        c for c in summary.columns
        if (c.startswith("mean_delta_") or c.startswith("median_delta_") or c.startswith("mean_pct_delta_") or c.startswith("median_pct_delta_"))
        and c not in {"mean_delta_all_rmse", "mean_delta_peak_rmse", "median_delta_all_rmse", "median_delta_peak_rmse"}
        and any(key in c for key in ["wind", "pressure", "pgrad", "target_tail"])
    ]
    error_cols = [
        "mean_delta_peak_rmse",
        "median_delta_peak_rmse",
        "past_future_peak_rmse_spearman",
        "mean_delta_all_rmse",
        "past_future_all_rmse_spearman",
    ]

    corr_rows = []
    for fcol in forcing_cols:
        for ecol in error_cols:
            if ecol not in summary.columns:
                continue
            rho, p, n = safe_spearman(summary[fcol], summary[ecol])
            corr_rows.append({
                "forcing_change_metric": fcol,
                "error_metric": ecol,
                "n_gcms": n,
                "spearman_rho": rho,
                "p_value": p,
            })

    corr = pd.DataFrame(corr_rows)
    if not corr.empty:
        corr["priority"] = 0
        corr.loc[corr["error_metric"].str.contains("peak"), "priority"] += 1
        for pat in ["wind2_max_q99", "wind_max_q99", "pressure_deficit_max_q99", "pgrad_edge_max_q99", "target_tail_mean"]:
            corr.loc[corr["forcing_change_metric"].str.contains(pat, regex=False), "priority"] += 1
        corr = corr.sort_values(["priority", "error_metric", "spearman_rho"], ascending=[False, True, False]).drop(columns="priority")

    corr.to_csv(OUTPUT_DIR / "09_across_gcm_correlations.csv", index=False)
    return summary, corr


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("\n" + "=" * 96)
    print("SPECTRA upper-tail-conditioned forcing diagnostic")
    print("=" * 96)
    print(f"TAIL_SELECTION_MODE = {TAIL_SELECTION_MODE}")
    print(f"TOP_PCT             = {TOP_PCT}\n")

    # Existing SPECTRA error metrics.
    all_error = load_all_error_data()
    err_delta = error_change_by_gauge(all_error)

    # Upper-tail-conditioned forcing summaries.
    summaries = []
    tail_value_frames = []

    for gcm in GCMS:
        for split, years in [("past", PAST_YEARS), ("future", FUTURE_YEARS)]:
            summary, tail_values = process_gcm_split(gcm, split, years)
            summaries.append(summary)
            if tail_values is not None:
                tail_value_frames.append(tail_values)

            out_one = OUTPUT_DIR / f"upper_tail_forcing_{gcm}_{split}.csv"
            summary.to_csv(out_one, index=False)
            print(f"     saved: {out_one}")

    forcing_summary = pd.concat(summaries, ignore_index=True)
    forcing_summary.to_csv(OUTPUT_DIR / "02_upper_tail_forcing_by_gauge_split.csv", index=False)

    if tail_value_frames:
        tail_values_all = pd.concat(tail_value_frames, ignore_index=True)
        tail_values_all.to_csv(OUTPUT_DIR / "tail_sample_values_key_metrics.csv", index=False)

    forcing_delta = upper_tail_forcing_future_minus_past(forcing_summary)
    forcing_delta.to_csv(OUTPUT_DIR / "03_upper_tail_forcing_future_minus_past_by_gauge.csv", index=False)

    exceed = future_exceedance_from_summary(forcing_summary)
    exceed.to_csv(OUTPUT_DIR / "07_future_tail_exceedance_above_past_tail_forcing_thresholds.csv", index=False)

    merged = forcing_error_merged_by_gauge(forcing_delta, err_delta)
    within = within_gcm_gauge_correlations(merged)
    spatial = past_future_tail_forcing_spatial_correlations(forcing_summary)
    gcm_summary, across = gcm_mean_summary_and_correlations(merged)

    # Compact console summaries.
    key_cols = [
        "gcm", "gauge_id",
        "delta_target_tail_mean", "pct_delta_target_tail_mean",
        "delta_wind_max_q99", "pct_delta_wind_max_q99",
        "delta_wind2_max_q99", "pct_delta_wind2_max_q99",
        "delta_pressure_deficit_max_q99", "pct_delta_pressure_deficit_max_q99",
        "delta_pgrad_edge_max_q99", "pct_delta_pgrad_edge_max_q99",
        "delta_peak_rmse",
    ]
    key_cols = [c for c in key_cols if c in merged.columns]

    print("\n" + "=" * 96)
    print("MERGED GAUGE-LEVEL DIAGNOSTIC: first rows")
    print("=" * 96)
    print(merged[key_cols].head(20).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 96)
    print("GCM-MEAN UPPER-TAIL FORCING / ERROR SUMMARY")
    print("=" * 96)
    show_cols = [
        "gcm", "n_gauges",
        "mean_delta_target_tail_mean",
        "mean_pct_delta_wind_max_q99",
        "mean_pct_delta_wind2_max_q99",
        "mean_pct_delta_pressure_deficit_max_q99",
        "mean_pct_delta_pgrad_edge_max_q99",
        "mean_delta_peak_rmse",
        "past_future_peak_rmse_spearman",
    ]
    show_cols = [c for c in show_cols if c in gcm_summary.columns]
    print(gcm_summary[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 96)
    print("WITHIN-GCM GAUGE CORRELATIONS: prioritized first 40")
    print("=" * 96)
    if within.empty:
        print("No within-GCM correlations computed.")
    else:
        print(within.head(40).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 96)
    print("PAST-FUTURE SPATIAL CORRELATION OF UPPER-TAIL FORCING METRICS: prioritized first 40")
    print("=" * 96)
    if spatial.empty:
        print("No spatial correlations computed.")
    else:
        print(spatial.head(40).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 96)
    print("ACROSS-GCM CORRELATIONS: exploratory because n=7")
    print("=" * 96)
    if across.empty:
        print("No across-GCM correlations computed.")
    else:
        print(across.head(40).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 96)
    print(f"Saved outputs to: {OUTPUT_DIR.resolve()}")
    print("=" * 96)


if __name__ == "__main__":
    main()
