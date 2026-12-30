"""
07_compare_corrections.py
=========================

Comparison of the observation-informed corrections (Table 5, Figure 6).

IMPORTANT
---------
This script does NOT retrain any model and does NOT re-open final-test labels for
model selection. It only assembles already-frozen leakage-free results from:

    matched_correction_summary.csv
    matched_correction_per_gauge.csv

and the final frozen-context SPECTRA results from:

    frozen_context_probe_summary.csv
    frozen_context_probe_per_gauge.csv

Why this comparison exists
--------------------------
The old matched table became confusing after SPECTRA's final probabilistic workflow
changed. In particular:

1) ADCIRC itself is deterministic.
   The probabilistic ADCIRC row is explicitly named:

       ADCIRC + probabilistic discrepancy model

2) The old SPECTRA two-stage probabilistic discrepancy model is retained as a
   pre-final ablation baseline.

3) The final frozen SPECTRA row is:

       SPECTRA + frozen-context probe + probabilistic uncertainty

4) Deterministic and probabilistic comparisons are printed in separate tables
   so CRPS/coverage/PIT are not mixed with deterministic-only rows.

Clean deterministic table
-------------------------
A1  ADCIRC
A2  SPECTRA
A3  ADCIRC + discrepancy mean
A4  SPECTRA + discrepancy mean
A5  SPECTRA + frozen-context probe (final point prediction)

Clean probabilistic table
-------------------------
B1  ADCIRC + probabilistic discrepancy model
B2  SPECTRA + two-stage probabilistic discrepancy (pre-final)
B3  SPECTRA + frozen-context probe + probabilistic uncertainty (final)

Sanity checks
-------------
Before writing anything, this script verifies that:

1) all required rows exist;
2) the frozen baseline exactly reproduces the matched SPECTRA probabilistic baseline
   within tolerance;
3) matched and frozen per-gauge files contain the same 49 gauges;
4) the per-gauge frozen baseline reproduces the matched SPECTRA probabilistic baseline.

Outputs
-------
residual/correction_comparison_deterministic.csv
residual/correction_comparison_probabilistic.csv
residual/correction_comparison_summary.csv
residual/correction_comparison_per_gauge.csv
residual/correction_comparison_table.tex

Run
---
python correction_comparison.py
"""

from __future__ import print_function

import csv
import math
from pathlib import Path
from spectra import paths


# =============================================================================
# PATHS
# =============================================================================

DL_DIR = paths.OUTPUT_DIR

RESIDUAL_DIR = DL_DIR / "observation_correction"

MATCHED_SUMMARY = RESIDUAL_DIR / "matched_correction_summary.csv"
MATCHED_PER_GAUGE = RESIDUAL_DIR / "matched_correction_per_gauge.csv"

FROZEN_SUMMARY = RESIDUAL_DIR / "frozen_context_probe_summary.csv"
FROZEN_PER_GAUGE = RESIDUAL_DIR / "frozen_context_probe_per_gauge.csv"

OUT_DET = RESIDUAL_DIR / "correction_comparison_deterministic.csv"
OUT_PROB = RESIDUAL_DIR / "correction_comparison_probabilistic.csv"
OUT_SUMMARY = RESIDUAL_DIR / "correction_comparison_summary.csv"
OUT_PER_GAUGE = RESIDUAL_DIR / "correction_comparison_per_gauge.csv"
OUT_TEX = RESIDUAL_DIR / "correction_comparison_table.tex"

SANITY_TOL = 1e-4

METRICS = [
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
]

PER_GAUGE_METRICS = METRICS + [
    "n_valid_elems",
]


# =============================================================================
# CANONICAL ROW DEFINITIONS
# =============================================================================

DETERMINISTIC_ROWS = [
    {
        "order": 1,
        "method_id": "adcirc_raw",
        "label": "ADCIRC",
        "source": "matched",
        "source_predictor": "adcirc_raw",
        "stage": "raw",
    },
    {
        "order": 2,
        "method_id": "spectra_raw",
        "label": "SPECTRA",
        "source": "matched",
        "source_predictor": "spectra_raw",
        "stage": "raw",
    },
    {
        "order": 3,
        "method_id": "adcirc_discrepancy_mean",
        "label": "ADCIRC + discrepancy mean",
        "source": "matched",
        "source_predictor": "adcirc_det_clean",
        "stage": "observation-corrected",
    },
    {
        "order": 4,
        "method_id": "spectra_discrepancy_mean",
        "label": "SPECTRA + discrepancy mean",
        "source": "matched",
        "source_predictor": "spectra_det_clean",
        "stage": "observation-corrected",
    },
    {
        "order": 5,
        "method_id": "spectra_frozen_context_final_point",
        "label": "SPECTRA + frozen-context probe",
        "source": "frozen",
        "source_predictor": "frozen_context_probe_ensemble",
        "stage": "final",
    },
]


PROBABILISTIC_ROWS = [
    {
        "order": 1,
        "method_id": "adcirc_probabilistic_discrepancy",
        "label": "ADCIRC + probabilistic discrepancy model",
        "source": "matched",
        "source_predictor": "adcirc_twostage_prob_ensemble",
        "stage": "probabilistic benchmark",
    },
    {
        "order": 2,
        "method_id": "spectra_twostage_prob_pre_frozen",
        "label": "SPECTRA + two-stage probabilistic discrepancy",
        "source": "matched",
        "source_predictor": "spectra_twostage_prob_ensemble",
        "stage": "pre-final",
    },
    {
        "order": 3,
        "method_id": "spectra_frozen_context_final_prob",
        "label": "SPECTRA + frozen-context probe + probabilistic uncertainty",
        "source": "frozen",
        "source_predictor": "frozen_context_probe_ensemble",
        "stage": "final",
    },
]


# =============================================================================
# IO HELPERS
# =============================================================================

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value):
    if value is None:
        return float("nan")

    text = str(value).strip()

    if text == "":
        return float("nan")

    try:
        return float(text)
    except ValueError:
        return float("nan")


def isfinite(value):
    return isinstance(value, (float, int)) and math.isfinite(float(value))


def numeric_row(row):
    out = dict(row)

    for key in METRICS:
        out[key] = to_float(
            row.get(
                key,
                "",
            )
        )

    if "n_valid_elems" in row:
        out["n_valid_elems"] = to_float(
            row.get(
                "n_valid_elems",
                "",
            )
        )

    return out


def index_by_predictor(rows, source_name):
    out = {}

    for row in rows:
        predictor = row.get(
            "predictor",
            "",
        ).strip()

        if predictor == "":
            continue

        if predictor in out:
            raise ValueError(
                "{} contains duplicate summary predictor: {}".format(
                    source_name,
                    predictor,
                )
            )

        out[predictor] = numeric_row(
            row
        )

    return out


def group_per_gauge(rows, source_name):
    """
    Returns:
        by_predictor[predictor][gauge_id] = numeric row
    """
    out = {}

    for row in rows:
        predictor = row.get(
            "predictor",
            "",
        ).strip()

        gauge_id = str(
            row.get(
                "gauge_id",
                "",
            )
        ).strip()

        if predictor == "":
            raise ValueError(
                "{} contains row with blank predictor".format(
                    source_name
                )
            )

        if gauge_id == "":
            raise ValueError(
                "{} contains row with blank gauge_id".format(
                    source_name
                )
            )

        out.setdefault(
            predictor,
            {},
        )

        if gauge_id in out[predictor]:
            raise ValueError(
                "{} duplicate predictor/gauge pair: {} / {}".format(
                    source_name,
                    predictor,
                    gauge_id,
                )
            )

        out[predictor][gauge_id] = numeric_row(
            row
        )

    return out


def require_predictors(index, required, source_name):
    missing = [
        name
        for name in required
        if name not in index
    ]

    if missing:
        raise KeyError(
            "{} is missing required predictors: {}".format(
                source_name,
                missing,
            )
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

                if isinstance(value, float):
                    if math.isfinite(value):
                        out[key] = "{:.6f}".format(
                            value
                        )
                    else:
                        out[key] = ""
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
# SANITY CHECKS
# =============================================================================

def compare_metric_rows(
    row_a,
    row_b,
    metrics,
    label,
    tol=SANITY_TOL,
):
    print(
        "[sanity] {}".format(
            label
        )
    )

    max_diff = 0.0

    for key in metrics:
        a = row_a.get(
            key,
            float("nan"),
        )

        b = row_b.get(
            key,
            float("nan"),
        )

        if not (
            isfinite(a)
            and isfinite(b)
        ):
            continue

        diff = abs(
            float(a) - float(b)
        )

        max_diff = max(
            max_diff,
            diff,
        )

        print(
            "  {:<11s} matched={:.6f}  frozen-baseline={:.6f}  diff={:.2e}".format(
                key,
                float(a),
                float(b),
                diff,
            )
        )

    if max_diff > tol:
        raise ValueError(
            "{} failed: maximum difference {:.3e} > tolerance {:.3e}".format(
                label,
                max_diff,
                tol,
            )
        )


def run_summary_sanity(matched_summary_idx, frozen_summary_idx):
    require_predictors(
        matched_summary_idx,
        [
            "spectra_twostage_prob_ensemble",
        ],
        "matched summary",
    )

    require_predictors(
        frozen_summary_idx,
        [
            "spectra_twostage_prob_baseline",
            "frozen_context_probe_ensemble",
        ],
        "frozen summary",
    )

    compare_metric_rows(
        matched_summary_idx[
            "spectra_twostage_prob_ensemble"
        ],
        frozen_summary_idx[
            "spectra_twostage_prob_baseline"
        ],
        [
            "rmse",
            "peak_rmse",
            "willmott_d",
            "crps",
            "cov90",
            "pit_var",
        ],
        "frozen summary baseline reproduces matched SPECTRA probabilistic baseline",
    )


def run_per_gauge_sanity(matched_pg, frozen_pg):
    require_predictors(
        matched_pg,
        [
            "spectra_twostage_prob_ensemble",
        ],
        "matched per-gauge",
    )

    require_predictors(
        frozen_pg,
        [
            "spectra_twostage_prob_baseline",
            "frozen_context_probe_ensemble",
        ],
        "frozen per-gauge",
    )

    matched_gauges = set(
        matched_pg[
            "spectra_twostage_prob_ensemble"
        ].keys()
    )

    frozen_gauges = set(
        frozen_pg[
            "spectra_twostage_prob_baseline"
        ].keys()
    )

    if matched_gauges != frozen_gauges:
        only_matched = sorted(
            matched_gauges - frozen_gauges
        )

        only_frozen = sorted(
            frozen_gauges - matched_gauges
        )

        raise ValueError(
            "Gauge mismatch between matched and frozen. only_matched={}, only_frozen={}".format(
                only_matched[:10],
                only_frozen[:10],
            )
        )

    if len(matched_gauges) != 49:
        raise ValueError(
            "Expected 49 gauges, found {}".format(
                len(matched_gauges)
            )
        )

    max_diff = 0.0
    worst = None

    metrics = [
        "rmse",
        "peak_rmse",
        "willmott_d",
        "crps",
        "cov90",
        "pit_var",
    ]

    for gauge_id in sorted(
        matched_gauges
    ):
        a = matched_pg[
            "spectra_twostage_prob_ensemble"
        ][
            gauge_id
        ]

        b = frozen_pg[
            "spectra_twostage_prob_baseline"
        ][
            gauge_id
        ]

        for key in metrics:
            va = a.get(
                key,
                float("nan"),
            )

            vb = b.get(
                key,
                float("nan"),
            )

            if not (
                isfinite(va)
                and isfinite(vb)
            ):
                continue

            diff = abs(
                float(va) - float(vb)
            )

            if diff > max_diff:
                max_diff = diff
                worst = (
                    gauge_id,
                    key,
                    va,
                    vb,
                )

    print(
        "[sanity] per-gauge frozen baseline reproduces matched: max diff={:.2e}".format(
            max_diff
        )
    )

    if max_diff > SANITY_TOL:
        raise ValueError(
            "Per-gauge baseline mismatch. worst={}".format(
                worst
            )
        )


# =============================================================================
# TABLE ASSEMBLY
# =============================================================================

def source_summary_row(spec, matched_idx, frozen_idx):
    source_idx = (
        matched_idx
        if spec["source"] == "matched"
        else frozen_idx
    )

    predictor = spec[
        "source_predictor"
    ]

    if predictor not in source_idx:
        raise KeyError(
            "{} summary is missing predictor {}".format(
                spec["source"],
                predictor,
            )
        )

    source_row = source_idx[
        predictor
    ]

    out = {
        "table": "",
        "order": spec[
            "order"
        ],
        "method_id": spec[
            "method_id"
        ],
        "label": spec[
            "label"
        ],
        "stage": spec[
            "stage"
        ],
        "source": spec[
            "source"
        ],
        "source_predictor": predictor,
    }

    for key in METRICS:
        out[key] = source_row.get(
            key,
            float("nan"),
        )

    return out


def build_summary_tables(matched_idx, frozen_idx):
    deterministic = []

    for spec in DETERMINISTIC_ROWS:
        row = source_summary_row(
            spec,
            matched_idx,
            frozen_idx,
        )

        row["table"] = "deterministic"

        deterministic.append(
            row
        )

    probabilistic = []

    for spec in PROBABILISTIC_ROWS:
        row = source_summary_row(
            spec,
            matched_idx,
            frozen_idx,
        )

        row["table"] = "probabilistic"

        probabilistic.append(
            row
        )

    return deterministic, probabilistic


def build_per_gauge_table(matched_pg, frozen_pg):
    """
    Canonical non-duplicate per-gauge rows:
      4 deterministic stages + final deterministic
      2 probabilistic baselines + final probabilistic
    """
    specs = []

    for spec in DETERMINISTIC_ROWS:
        item = dict(
            spec
        )

        item["table"] = "deterministic"

        specs.append(
            item
        )

    for spec in PROBABILISTIC_ROWS:
        item = dict(
            spec
        )

        item["table"] = "probabilistic"

        specs.append(
            item
        )

    rows = []

    for spec in specs:
        source_pg = (
            matched_pg
            if spec["source"] == "matched"
            else frozen_pg
        )

        predictor = spec[
            "source_predictor"
        ]

        if predictor not in source_pg:
            raise KeyError(
                "{} per-gauge is missing predictor {}".format(
                    spec["source"],
                    predictor,
                )
            )

        gauge_rows = source_pg[
            predictor
        ]

        for gauge_id in sorted(
            gauge_rows.keys()
        ):
            src = gauge_rows[
                gauge_id
            ]

            out = {
                "table": spec[
                    "table"
                ],
                "order": spec[
                    "order"
                ],
                "method_id": spec[
                    "method_id"
                ],
                "label": spec[
                    "label"
                ],
                "stage": spec[
                    "stage"
                ],
                "source": spec[
                    "source"
                ],
                "source_predictor": predictor,
                "gauge_id": gauge_id,
                "name": src.get(
                    "name",
                    "",
                ),
            }

            for key in PER_GAUGE_METRICS:
                out[key] = src.get(
                    key,
                    float("nan"),
                )

            rows.append(
                out
            )

    return rows


# =============================================================================
# CONSOLE TABLES
# =============================================================================

def fmt(value, width, decimals=4):
    if isfinite(
        value
    ):
        return (
            "{:"
            + ">"
            + str(width)
            + "."
            + str(decimals)
            + "f}"
        ).format(
            float(value)
        )

    return "{:>{}s}".format(
        "--",
        width,
    )


def print_deterministic_table(rows):
    print(
        "\n=== FINAL LEAKAGE-FREE DETERMINISTIC COMPARISON ==="
    )

    print(
        "Mean over 49 gauges; fixed NCEP evaluation years 2011-2014"
    )

    print(
        "{:<58s} {:>8s} {:>10s} {:>11s}".format(
            "Method",
            "RMSE",
            "Peak RMSE",
            "Willmott d",
        )
    )

    for row in rows:
        print(
            "{:<58s} {} {} {}".format(
                row[
                    "label"
                ],
                fmt(
                    row[
                        "rmse"
                    ],
                    8,
                ),
                fmt(
                    row[
                        "peak_rmse"
                    ],
                    10,
                ),
                fmt(
                    row[
                        "willmott_d"
                    ],
                    11,
                ),
            )
        )


def print_probabilistic_table(rows):
    print(
        "\n=== FINAL LEAKAGE-FREE PROBABILISTIC COMPARISON ==="
    )

    print(
        "Mean over 49 gauges; fixed NCEP evaluation years 2011-2014"
    )

    print(
        "{:<66s} {:>8s} {:>10s} {:>8s} {:>7s} {:>8s}".format(
            "Method",
            "RMSE",
            "Peak RMSE",
            "CRPS",
            "Cov100",
            "PIT var",
        )
    )

    for row in rows:
        print(
            "{:<66s} {} {} {} {} {}".format(
                row[
                    "label"
                ],
                fmt(
                    row[
                        "rmse"
                    ],
                    8,
                ),
                fmt(
                    row[
                        "peak_rmse"
                    ],
                    10,
                ),
                fmt(
                    row[
                        "crps"
                    ],
                    8,
                ),
                fmt(
                    row[
                        "cov90"
                    ],
                    7,
                    3,
                ),
                fmt(
                    row[
                        "pit_var"
                    ],
                    8,
                ),
            )
        )


def print_improvements(det_rows, prob_rows):
    det_by_id = {
        row[
            "method_id"
        ]: row
        for row in det_rows
    }

    prob_by_id = {
        row[
            "method_id"
        ]: row
        for row in prob_rows
    }

    final_det = det_by_id[
        "spectra_frozen_context_final_point"
    ]

    raw_adc = det_by_id[
        "adcirc_raw"
    ]

    corrected_adc = det_by_id[
        "adcirc_discrepancy_mean"
    ]

    final_prob = prob_by_id[
        "spectra_frozen_context_final_prob"
    ]

    adc_prob = prob_by_id[
        "adcirc_probabilistic_discrepancy"
    ]

    print(
        "\n=== HEADLINE IMPROVEMENTS ==="
    )

    print(
        "Final SPECTRA vs raw ADCIRC:"
    )

    print(
        "  RMSE improvement      = {:.4f} m ({:.1f}%)".format(
            raw_adc[
                "rmse"
            ]
            - final_det[
                "rmse"
            ],
            100.0
            * (
                raw_adc[
                    "rmse"
                ]
                - final_det[
                    "rmse"
                ]
            )
            / raw_adc[
                "rmse"
            ],
        )
    )

    print(
        "  Peak RMSE improvement = {:.4f} m ({:.1f}%)".format(
            raw_adc[
                "peak_rmse"
            ]
            - final_det[
                "peak_rmse"
            ],
            100.0
            * (
                raw_adc[
                    "peak_rmse"
                ]
                - final_det[
                    "peak_rmse"
                ]
            )
            / raw_adc[
                "peak_rmse"
            ],
        )
    )

    print(
        "Final SPECTRA vs corrected ADCIRC:"
    )

    print(
        "  RMSE improvement      = {:.4f} m ({:.1f}%)".format(
            corrected_adc[
                "rmse"
            ]
            - final_det[
                "rmse"
            ],
            100.0
            * (
                corrected_adc[
                    "rmse"
                ]
                - final_det[
                    "rmse"
                ]
            )
            / corrected_adc[
                "rmse"
            ],
        )
    )

    print(
        "  Peak RMSE improvement = {:.4f} m ({:.1f}%)".format(
            corrected_adc[
                "peak_rmse"
            ]
            - final_det[
                "peak_rmse"
            ],
            100.0
            * (
                corrected_adc[
                    "peak_rmse"
                ]
                - final_det[
                    "peak_rmse"
                ]
            )
            / corrected_adc[
                "peak_rmse"
            ],
        )
    )

    print(
        "Final SPECTRA probabilistic vs ADCIRC + probabilistic discrepancy:"
    )

    print(
        "  CRPS improvement      = {:.4f} m ({:.1f}%)".format(
            adc_prob[
                "crps"
            ]
            - final_prob[
                "crps"
            ],
            100.0
            * (
                adc_prob[
                    "crps"
                ]
                - final_prob[
                    "crps"
                ]
            )
            / adc_prob[
                "crps"
            ],
        )
    )

    print(
        "  Peak RMSE improvement = {:.4f} m ({:.1f}%)".format(
            adc_prob[
                "peak_rmse"
            ]
            - final_prob[
                "peak_rmse"
            ],
            100.0
            * (
                adc_prob[
                    "peak_rmse"
                ]
                - final_prob[
                    "peak_rmse"
                ]
            )
            / adc_prob[
                "peak_rmse"
            ],
        )
    )


# =============================================================================
# LATEX TABLE
# =============================================================================

def tex_escape(text):
    return (
        str(text)
        .replace(
            "\\",
            "\\textbackslash{}",
        )
        .replace(
            "&",
            "\\&",
        )
        .replace(
            "%",
            "\\%",
        )
        .replace(
            "_",
            "\\_",
        )
    )


def tex_metric(value, decimals=3):
    if isfinite(
        value
    ):
        return (
            "{:."
            + str(decimals)
            + "f}"
        ).format(
            float(value)
        )

    return "--"


def write_latex_table(path, det_rows, prob_rows):
    lines = []

    lines.append(
        "% Auto-generated by correction_comparison.py"
    )

    lines.append(
        "\\begin{table*}[t]"
    )

    lines.append(
        "\\centering"
    )

    lines.append(
        "\\caption{Leakage-free comparison against NOAA observations over the fixed NCEP evaluation years (2011--2014). "
        "Values are means over 49 gauges. The ADCIRC probabilistic row denotes ADCIRC combined with a learned "
        "probabilistic discrepancy model; ADCIRC itself remains deterministic.}"
    )

    lines.append(
        "\\label{tab:noaa_correction_comparison}"
    )

    lines.append(
        "\\small"
    )

    lines.append(
        "\\setlength{\\tabcolsep}{5pt}"
    )

    lines.append(
        "\\begin{tabular}{lcccccc}"
    )

    lines.append(
        "\\toprule"
    )

    lines.append(
        "Method & RMSE [m] & Peak RMSE [m] & $d$ & CRPS [m] & $C_{90}$ & PIT var. \\\\"
    )

    lines.append(
        "\\midrule"
    )

    lines.append(
        "\\multicolumn{7}{l}{\\textit{Deterministic comparison}} \\\\"
    )

    for row in det_rows:
        label = tex_escape(
            row[
                "label"
            ]
        )

        lines.append(
            "{} & {} & {} & {} & -- & -- & -- \\\\".format(
                label,
                tex_metric(
                    row[
                        "rmse"
                    ]
                ),
                tex_metric(
                    row[
                        "peak_rmse"
                    ]
                ),
                tex_metric(
                    row[
                        "willmott_d"
                    ]
                ),
            )
        )

    lines.append(
        "\\midrule"
    )

    lines.append(
        "\\multicolumn{7}{l}{\\textit{Probabilistic comparison}} \\\\"
    )

    for row in prob_rows:
        label = tex_escape(
            row[
                "label"
            ]
        )

        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                label,
                tex_metric(
                    row[
                        "rmse"
                    ]
                ),
                tex_metric(
                    row[
                        "peak_rmse"
                    ]
                ),
                tex_metric(
                    row[
                        "willmott_d"
                    ]
                ),
                tex_metric(
                    row[
                        "crps"
                    ]
                ),
                tex_metric(
                    row[
                        "cov90"
                    ]
                ),
                tex_metric(
                    row[
                        "pit_var"
                    ],
                    decimals=4,
                ),
            )
        )

    lines.append(
        "\\bottomrule"
    )

    lines.append(
        "\\end{tabular}"
    )

    lines.append(
        "\\end{table*}"
    )

    path.write_text(
        "\n".join(
            lines
        )
        + "\n"
    )

    print(
        "[save] {}".format(
            path
        )
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    required = [
        MATCHED_SUMMARY,
        MATCHED_PER_GAUGE,
        FROZEN_SUMMARY,
        FROZEN_PER_GAUGE,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    print(
        "[load] {}".format(
            MATCHED_SUMMARY
        )
    )

    print(
        "[load] {}".format(
            FROZEN_SUMMARY
        )
    )

    matched_summary_rows = read_csv(
        MATCHED_SUMMARY
    )

    frozen_summary_rows = read_csv(
        FROZEN_SUMMARY
    )

    matched_per_gauge_rows = read_csv(
        MATCHED_PER_GAUGE
    )

    frozen_per_gauge_rows = read_csv(
        FROZEN_PER_GAUGE
    )

    matched_summary_idx = index_by_predictor(
        matched_summary_rows,
        "matched summary",
    )

    frozen_summary_idx = index_by_predictor(
        frozen_summary_rows,
        "frozen summary",
    )

    matched_pg = group_per_gauge(
        matched_per_gauge_rows,
        "matched per-gauge",
    )

    frozen_pg = group_per_gauge(
        frozen_per_gauge_rows,
        "frozen per-gauge",
    )

    # -------------------------------------------------------------------------
    # Required source rows
    # -------------------------------------------------------------------------
    require_predictors(
        matched_summary_idx,
        [
            "adcirc_raw",
            "spectra_raw",
            "adcirc_det_clean",
            "spectra_det_clean",
            "adcirc_twostage_prob_ensemble",
            "spectra_twostage_prob_ensemble",
        ],
        "matched summary",
    )

    require_predictors(
        frozen_summary_idx,
        [
            "spectra_twostage_prob_baseline",
            "frozen_context_probe_ensemble",
        ],
        "frozen summary",
    )

    # -------------------------------------------------------------------------
    # Apples-to-apples checks
    # -------------------------------------------------------------------------
    run_summary_sanity(
        matched_summary_idx,
        frozen_summary_idx,
    )

    run_per_gauge_sanity(
        matched_pg,
        frozen_pg,
    )

    # -------------------------------------------------------------------------
    # Build clean final tables
    # -------------------------------------------------------------------------
    deterministic, probabilistic = build_summary_tables(
        matched_summary_idx,
        frozen_summary_idx,
    )

    combined = (
        deterministic
        + probabilistic
    )

    per_gauge = build_per_gauge_table(
        matched_pg,
        frozen_pg,
    )

    summary_fields = [
        "table",
        "order",
        "method_id",
        "label",
        "stage",
        "source",
        "source_predictor",
    ] + METRICS

    per_gauge_fields = [
        "table",
        "order",
        "method_id",
        "label",
        "stage",
        "source",
        "source_predictor",
        "gauge_id",
        "name",
    ] + PER_GAUGE_METRICS

    write_csv(
        OUT_DET,
        deterministic,
        summary_fields,
    )

    write_csv(
        OUT_PROB,
        probabilistic,
        summary_fields,
    )

    write_csv(
        OUT_SUMMARY,
        combined,
        summary_fields,
    )

    write_csv(
        OUT_PER_GAUGE,
        per_gauge,
        per_gauge_fields,
    )

    write_latex_table(
        OUT_TEX,
        deterministic,
        probabilistic,
    )

    # -------------------------------------------------------------------------
    # Console report
    # -------------------------------------------------------------------------
    print_deterministic_table(
        deterministic
    )

    print_probabilistic_table(
        probabilistic
    )

    print_improvements(
        deterministic,
        probabilistic,
    )

    print(
        "\nInterpretation:"
    )

    print(
        "  - ADCIRC rows are never labeled as probabilistic ADCIRC."
    )

    print(
        "  - The ADCIRC probabilistic row explicitly means ADCIRC plus a learned probabilistic discrepancy model."
    )

    print(
        "  - The old SPECTRA two-stage probabilistic row is retained only as the pre-final ablation baseline."
    )

    print(
        "  - The final SPECTRA probabilistic row comes from the fixed frozen frozen-context workflow."
    )


if __name__ == "__main__":
    main()
