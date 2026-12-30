"""
output_mapping.py
=================

Purpose
-------
Try to close the small remaining peak-RMSE gap between:

    leakage-free SPECTRA + discrepancy : ~0.2497 m
    leakage-free ADCIRC + discrepancy  : ~0.2428 m

using ONLY information unique to the already-existing frozen SPECTRA ensemble.

No SPECTRA retraining.
No SPECTRA fine-tuning.
No new ADCIRC runs.
No forcing perturbations.
No full SPECTRA inference.
No heuristic sample matching.

ALIGNMENT NOTE
--------------
The residual dataset was built as:

    residual TRAIN = NCEP SPECTRA VAL predictions (2006-2010)
    residual EVAL  = NCEP SPECTRA TEST predictions (2011-2014)

build_observation_dataset.py already used:

    final/val_preds.npz
    final/test_preds.npz

to compute sigma_spectra.

Therefore the exact SPECTRA members needed here already exist and are already in
the same DataLoader order as the residual dataset. This script directly loads:

    val_preds.npz  -> residual TRAIN
    test_preds.npz -> residual EVAL

and verifies their full ADCIRC target and tide cubes against
observation_dataset_ncep.npz before doing anything else.

No 20,032-sample TRAIN+VAL inference is performed.

Method
------
1. Reconstruct the existing leakage-free matched SPECTRA point prediction:

       y0 = eta_spectra + frozen discrepancy mean

2. Extract SPECTRA-only member-geometry descriptors from the saved K=16 members:
   - member quantiles relative to the original SPECTRA point prediction
   - upper/lower tail widths and asymmetry
   - skewness and kurtosis
   - trajectory-peak magnitude distribution
   - member peak-timing distribution
   - probability each horizon is the member peak
   - member temporal-slope distribution

3. Fit a small peak-gated ridge refiner on ONLY the final 15% internal
   validation block of residual TRAIN.

4. Select feature set / gate / regularization / peak weight / shrinkage / cap
   by 3-fold blocked CV inside that internal block.

5. Fit once on the whole internal block.

6. Touch 2011-2014 final EVAL only once.

The correction model has:
    - no ADCIRC value
    - no atmospheric forcing
    - no NOAA observation at inference
    - no generic tide/month/static features

Its learned correction is driven only by frozen SPECTRA ensemble geometry.
The existing corrected SPECTRA level y0 is used only to activate a smooth
high-water gate.

Outputs
-------
residual/spectra_output_mapping_cv.csv
residual/spectra_output_mapping_per_gauge.csv
residual/spectra_output_mapping_summary.csv
residual/spectra_output_mapping_model.npz

Run
---
python output_mapping.py
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from spectra import paths


# =============================================================================
# PATHS
# =============================================================================

DL_DIR = paths.OUTPUT_DIR

RESIDUAL_DIR = DL_DIR / "observation_correction"
DATASET_PATH = RESIDUAL_DIR / "observation_dataset_ncep.npz"
STATIC_FEATS_PATH = RESIDUAL_DIR / "gauge_static_feats.npz"

NCEP_RUN_DIR = DL_DIR / "spectra_ncep"

VAL_SAMPLES_PATH = NCEP_RUN_DIR / "val_preds.npz"
TEST_SAMPLES_PATH = NCEP_RUN_DIR / "test_preds.npz"

MEAN_CKPT = RESIDUAL_DIR / "spectra_det_clean_mean.pt"
SIGMA_CKPT = RESIDUAL_DIR / "spectra_twostage_sigma.pt"
TAU_PATH = RESIDUAL_DIR / "spectra_twostage_tau.npy"

MATCHED_SUMMARY_PATH = RESIDUAL_DIR / "matched_correction_summary.csv"

OUT_CV = RESIDUAL_DIR / "spectra_output_mapping_cv.csv"
OUT_PER_GAUGE = RESIDUAL_DIR / "spectra_output_mapping_per_gauge.csv"
OUT_SUMMARY = RESIDUAL_DIR / "spectra_output_mapping_summary.csv"
OUT_MODEL = RESIDUAL_DIR / "spectra_output_mapping_model.npz"


# =============================================================================
# DATA/SPLIT CONTRACT
# =============================================================================

RESIDUAL_TRAIN_YEARS = list(range(2006, 2011))
FINAL_EVAL_YEARS = list(range(2011, 2015))

# Exact split used by leakage-free matched.
INTERNAL_VAL_FRAC = 0.15

# Nested blocked CV only within the internal 15% block.
N_BLOCKED_FOLDS = 3


# =============================================================================
# EXISTING matched MODEL ARCHITECTURE
# =============================================================================

D_GAUGE_EMB = 8
D_HORIZON_EMB = 4
HIDDEN = (64, 32)
DROPOUT = 0.10

LOGSIG_MIN = -6.0
LOGSIG_MAX = 2.0


# =============================================================================
# SHAPE-REFINER SEARCH SPACE
# =============================================================================

PEAK_PERCENTILE = 95.0

# Different compact subsets of SPECTRA-only member geometry.
FEATURE_SETS = {
    "all": list(range(25)),

    "distribution": [
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9, 10, 11, 12, 13,
    ],

    "tail_trajectory": [
        0, 1, 4, 5,
        6, 7, 8, 9, 10, 13,
        14, 15, 16, 17, 18, 19, 20, 24,
    ],

    "asym_timing": [
        0, 1,
        6, 7, 8, 10, 11, 13,
        17, 18, 19, 20,
        21, 22, 23, 24,
    ],
}

GATE_PERCENTILES = [75.0, 80.0, 85.0, 90.0]
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
PEAK_WEIGHTS = [2.0, 5.0, 10.0]

SHRINKAGES = [0.50, 0.75, 1.00, 1.25]
CORRECTION_CAPS_M = [0.030, 0.050, 0.075, 0.100, 0.150]

# Reject candidates that hurt mean RMSE too much on internal blocked CV.
MAX_ALLOWED_RMSE_DEGRADATION_M = 0.002

SEED = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(
    int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# EXACT matched MODEL DEFINITIONS
# =============================================================================

class MeanDiscrepancyMLP(nn.Module):
    """Exact leakage-free matched SPECTRA discrepancy-mean architecture."""

    def __init__(
        self,
        n_numeric: int,
        n_gauges: int,
        n_horizons: int,
        d_static: int,
    ):
        super().__init__()

        self.gauge_emb = nn.Embedding(
            n_gauges,
            D_GAUGE_EMB,
        )

        self.horizon_emb = nn.Embedding(
            n_horizons,
            D_HORIZON_EMB,
        )

        d_in = (
            n_numeric
            + d_static
            + D_GAUGE_EMB
            + D_HORIZON_EMB
        )

        layers = []
        prev = d_in

        for h in HIDDEN:
            layers += [
                nn.Linear(prev, h),
                nn.GELU(),
                nn.Dropout(DROPOUT),
            ]
            prev = h

        self.trunk = nn.Sequential(*layers)
        self.head_mu = nn.Linear(prev, 1)

        nn.init.zeros_(self.head_mu.weight)
        nn.init.zeros_(self.head_mu.bias)

    def forward(
        self,
        x_num,
        g_idx,
        h_idx,
    ):
        z = torch.cat(
            [
                x_num,
                self.gauge_emb(g_idx),
                self.horizon_emb(h_idx),
            ],
            dim=-1,
        )

        z = self.trunk(z)

        return self.head_mu(z).squeeze(-1)


class SigmaDiscrepancyMLP(nn.Module):
    """Exact leakage-free matched SPECTRA discrepancy-sigma architecture."""

    def __init__(
        self,
        n_numeric: int,
        n_gauges: int,
        n_horizons: int,
        d_static: int,
    ):
        super().__init__()

        self.gauge_emb = nn.Embedding(
            n_gauges,
            D_GAUGE_EMB,
        )

        self.horizon_emb = nn.Embedding(
            n_horizons,
            D_HORIZON_EMB,
        )

        d_in = (
            n_numeric
            + d_static
            + D_GAUGE_EMB
            + D_HORIZON_EMB
        )

        layers = []
        prev = d_in

        for h in HIDDEN:
            layers += [
                nn.Linear(prev, h),
                nn.GELU(),
                nn.Dropout(DROPOUT),
            ]
            prev = h

        self.trunk = nn.Sequential(*layers)
        self.head_logsig = nn.Linear(prev, 1)

        nn.init.zeros_(self.head_logsig.weight)
        nn.init.constant_(
            self.head_logsig.bias,
            -2.0,
        )

    def forward(
        self,
        x_num,
        g_idx,
        h_idx,
    ):
        z = torch.cat(
            [
                x_num,
                self.gauge_emb(g_idx),
                self.horizon_emb(h_idx),
            ],
            dim=-1,
        )

        z = self.trunk(z)

        log_sig = self.head_logsig(z).squeeze(-1)

        return log_sig.clamp(
            LOGSIG_MIN,
            LOGSIG_MAX,
        )


# =============================================================================
# STATIC FEATURES / matched INPUT RECONSTRUCTION
# =============================================================================

def load_static_feats_aligned(
    path: Path,
    target_gauge_ids: np.ndarray,
) -> np.ndarray:

    if not path.exists():
        raise FileNotFoundError(path)

    d = np.load(
        path,
        allow_pickle=True,
    )

    src_ids = np.array(
        [str(x) for x in d["gauge_ids"]]
    )

    feats = d["feats"].astype(np.float32)

    tgt_ids = np.array(
        [str(x) for x in target_gauge_ids]
    )

    src_pos = {
        gid: i
        for i, gid in enumerate(src_ids)
    }

    missing = [
        gid
        for gid in tgt_ids
        if gid not in src_pos
    ]

    if missing:
        raise ValueError(
            f"Missing gauges in {path.name}: "
            f"{missing[:10]}"
        )

    order = np.array(
        [src_pos[gid] for gid in tgt_ids],
        dtype=np.int64,
    )

    aligned = feats[order]

    print(
        f"[static] {aligned.shape[0]} gauges, "
        f"{aligned.shape[1]} features"
    )

    return aligned


def build_full_spectra_numeric_cube(
    ds,
    split: str,
    static_by_gauge: np.ndarray,
):
    """
    Reconstruct exact SPECTRA numeric features used by matched:

        eta_spectra
        tide
        surge = eta_spectra - tide
        sigma_spectra
        sin(month)
        cos(month)
        static features
    """

    eta_s = ds[
        f"{split}_eta_spectra"
    ].astype(np.float32)

    tide = ds[
        f"{split}_tide"
    ].astype(np.float32)

    sigma_s = ds[
        f"{split}_sigma_spectra"
    ].astype(np.float32)

    month = ds[
        f"{split}_month"
    ].astype(np.float32)

    n, G, H = eta_s.shape

    surge = eta_s - tide

    sin_m = np.sin(
        2.0 * np.pi * month / 12.0
    ).astype(np.float32)

    cos_m = np.cos(
        2.0 * np.pi * month / 12.0
    ).astype(np.float32)

    x = np.stack(
        [
            eta_s,
            tide,
            surge,
            sigma_s,
            sin_m,
            cos_m,
        ],
        axis=-1,
    ).astype(np.float32)

    x_flat = x.reshape(-1, 6)

    g_idx = np.broadcast_to(
        np.arange(
            G,
            dtype=np.int64,
        )[None, :, None],
        (n, G, H),
    ).reshape(-1)

    h_idx = np.broadcast_to(
        np.arange(
            H,
            dtype=np.int64,
        )[None, None, :],
        (n, G, H),
    ).reshape(-1)

    x_flat = np.concatenate(
        [
            x_flat,
            static_by_gauge[g_idx],
        ],
        axis=-1,
    )

    x_flat = np.nan_to_num(
        x_flat,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)

    return (
        x_flat,
        g_idx,
        h_idx,
        (n, G, H),
    )


def predict_existing_matched_spectra(
    ds,
    split: str,
    gauge_ids: np.ndarray,
):
    """
    Reconstruct the already-trained matched SPECTRA:
      clean point prediction
      calibrated discrepancy sigma
    """

    for p in [
        MEAN_CKPT,
        SIGMA_CKPT,
        TAU_PATH,
    ]:
        if not p.exists():
            raise FileNotFoundError(p)

    static = load_static_feats_aligned(
        STATIC_FEATS_PATH,
        gauge_ids,
    )

    d_static = static.shape[1]

    n_gauges = len(gauge_ids)
    n_horizons = len(
        ds["horizon_offsets_h"]
    )

    mean_model = MeanDiscrepancyMLP(
        n_numeric=6,
        n_gauges=n_gauges,
        n_horizons=n_horizons,
        d_static=d_static,
    ).to(DEVICE)

    sigma_model = SigmaDiscrepancyMLP(
        n_numeric=6,
        n_gauges=n_gauges,
        n_horizons=n_horizons,
        d_static=d_static,
    ).to(DEVICE)

    mean_state = torch.load(
        MEAN_CKPT,
        map_location=DEVICE,
    )

    sigma_state = torch.load(
        SIGMA_CKPT,
        map_location=DEVICE,
    )

    mean_model.load_state_dict(mean_state)
    sigma_model.load_state_dict(sigma_state)

    tau = float(
        np.load(TAU_PATH).reshape(-1)[0]
    )

    x, g, h, shape = build_full_spectra_numeric_cube(
        ds,
        split,
        static,
    )

    xt = torch.from_numpy(x).to(DEVICE)
    gt = torch.from_numpy(g).to(DEVICE)
    ht = torch.from_numpy(h).to(DEVICE)

    N = xt.shape[0]
    BATCH = 65536

    mu = np.empty(
        N,
        dtype=np.float32,
    )

    sig = np.empty(
        N,
        dtype=np.float32,
    )

    mean_model.eval()
    sigma_model.eval()

    with torch.no_grad():

        for i in range(0, N, BATCH):

            sl = slice(
                i,
                min(i + BATCH, N),
            )

            mu[sl] = (
                mean_model(
                    xt[sl],
                    gt[sl],
                    ht[sl],
                )
                .cpu()
                .numpy()
            )

            sig[sl] = (
                sigma_model(
                    xt[sl],
                    gt[sl],
                    ht[sl],
                )
                .exp()
                .cpu()
                .numpy()
            )

    n, G, H = shape

    mu_cube = mu.reshape(
        n,
        G,
        H,
    )

    sig_cube = (
        tau * sig
    ).reshape(
        n,
        G,
        H,
    )

    clean_point = (
        ds[
            f"{split}_eta_spectra"
        ].astype(np.float32)
        + mu_cube
    )

    return clean_point, sig_cube


# =============================================================================
# DIRECT LOAD OF THE EXACT SAVED SPECTRA MEMBERS
# =============================================================================

def _alignment_report(
    a: np.ndarray,
    b: np.ndarray,
    label: str,
):
    if a.shape != b.shape:
        raise ValueError(
            f"{label}: shape mismatch "
            f"{a.shape} vs {b.shape}"
        )

    finite = (
        np.isfinite(a)
        & np.isfinite(b)
    )

    if finite.sum() == 0:
        raise ValueError(
            f"{label}: no finite comparison values"
        )

    diff = np.abs(
        a[finite].astype(np.float64)
        - b[finite].astype(np.float64)
    )

    med = float(np.median(diff))
    p99 = float(np.quantile(diff, 0.99))
    mx = float(np.max(diff))

    print(
        f"[align] {label:<22s} "
        f"median={med:.3e} "
        f"p99={p99:.3e} "
        f"max={mx:.3e}"
    )

    if p99 > 1e-4:
        raise ValueError(
            f"{label}: saved SPECTRA sample file is not aligned "
            f"with observation_dataset_ncep.npz "
            f"(p99={p99:.3e} > 1e-4)"
        )


def load_exact_member_split(
    path: Path,
    years,
    expected_target: np.ndarray,
    expected_tide: np.ndarray,
    label: str,
):
    """
    Load the exact K-member file already used by build_observation_dataset.py.

    The same year filter is applied, then O and T are verified against the
    residual dataset.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing exact saved member file: {path}"
        )

    d = np.load(
        path,
        allow_pickle=True,
    )

    required = [
        "P_samples",
        "O",
        "T",
        "S",
    ]

    missing = [
        k
        for k in required
        if k not in d.files
    ]

    if missing:
        raise KeyError(
            f"{path.name} missing fields: {missing}; "
            f"has {list(d.files)}"
        )

    P = d["P_samples"].astype(np.float32)
    O = d["O"].astype(np.float32)
    T = d["T"].astype(np.float32)
    S = d["S"].astype(int)

    if P.ndim != 4:
        raise ValueError(
            f"{path.name}: P_samples must be [K,N,G,H], "
            f"got {P.shape}"
        )

    if O.shape != P.shape[1:]:
        raise ValueError(
            f"{path.name}: O {O.shape} incompatible with P {P.shape}"
        )

    if T.shape != O.shape:
        raise ValueError(
            f"{path.name}: T {T.shape} != O {O.shape}"
        )

    if S.shape[0] != O.shape[0]:
        raise ValueError(
            f"{path.name}: S N={S.shape[0]} != O N={O.shape[0]}"
        )

    keep = np.isin(
        S,
        np.array(
            years,
            dtype=int,
        ),
    )

    P = P[:, keep, :, :]
    O = O[keep]
    T = T[keep]
    S = S[keep]

    print(
        f"[members] {label}: "
        f"K={P.shape[0]}, "
        f"N={P.shape[1]}, "
        f"years={sorted(np.unique(S).tolist())}"
    )

    if P.shape[1:] != expected_target.shape:
        raise ValueError(
            f"{label}: filtered P shape {P.shape[1:]} "
            f"!= residual shape {expected_target.shape}"
        )

    _alignment_report(
        O,
        expected_target,
        f"{label} ADCIRC target",
    )

    _alignment_report(
        T,
        expected_tide,
        f"{label} tide",
    )

    return P


# =============================================================================
# SPECTRA-ONLY ENSEMBLE SHAPE FEATURES
# =============================================================================

SHAPE_FEATURE_NAMES = [
    "member_mean_minus_spectra",          # 0
    "member_median_minus_spectra",        # 1
    "q10_minus_spectra",                  # 2
    "q25_minus_spectra",                  # 3
    "q75_minus_spectra",                  # 4
    "q90_minus_spectra",                  # 5
    "upper_width_q90_q50",                # 6
    "lower_width_q50_q10",                # 7
    "tail_asymmetry",                     # 8
    "member_std",                         # 9
    "member_skewness",                    # 10
    "member_excess_kurtosis",             # 11
    "range_over_std",                     # 12
    "fraction_above_spectra",             # 13
    "traj_peak_q50_minus_spectra",        # 14
    "traj_peak_q90_minus_spectra",        # 15
    "traj_peak_q90_q10_width",            # 16
    "traj_peak_time_mean",                # 17
    "traj_peak_time_std",                 # 18
    "prob_current_is_member_peak",        # 19
    "prob_within_1h_of_member_peak",      # 20
    "member_slope_median",                # 21
    "member_slope_q90_q10_width",         # 22
    "member_slope_asymmetry",             # 23
    "peak_q90_minus_current_q90",         # 24
]


def ensemble_shape_features(
    P: np.ndarray,
    spectra_center: np.ndarray,
) -> np.ndarray:
    """
    Parameters
    ----------
    P
        [K,N,G,H] exact saved frozen-SPECTRA members.

    spectra_center
        [N,G,H] original SPECTRA point prediction stored in
        observation_dataset_ncep.npz.

    Returns
    -------
    X
        [N,G,H,25] SPECTRA-only member-geometry descriptors.
    """

    if P.ndim != 4:
        raise ValueError(
            f"Expected P [K,N,G,H], got {P.shape}"
        )

    if P.shape[1:] != spectra_center.shape:
        raise ValueError(
            f"P {P.shape[1:]} != spectra center {spectra_center.shape}"
        )

    P = P.astype(
        np.float32,
        copy=False,
    )

    center = spectra_center.astype(
        np.float32,
        copy=False,
    )

    K, N, G, H = P.shape

    member_mean = P.mean(
        axis=0
    )

    member_std = P.std(
        axis=0,
        ddof=0,
    )

    std_safe = np.maximum(
        member_std,
        1e-6,
    )

    q10, q25, q50, q75, q90 = np.quantile(
        P,
        [0.10, 0.25, 0.50, 0.75, 0.90],
        axis=0,
    ).astype(np.float32)

    z = (
        P - member_mean[None, ...]
    ) / std_safe[None, ...]

    skew = np.mean(
        z ** 3,
        axis=0,
    )

    kurt = (
        np.mean(
            z ** 4,
            axis=0,
        )
        - 3.0
    )

    p_range = (
        P.max(axis=0)
        - P.min(axis=0)
    )

    frac_above_center = np.mean(
        P > center[None, ...],
        axis=0,
    )

    # ------------------------------------------------------------
    # Member-wise trajectory peak information
    # ------------------------------------------------------------
    member_peak = P.max(
        axis=3
    )  # [K,N,G]

    member_peak_idx = P.argmax(
        axis=3
    )  # [K,N,G]

    peak_q10, peak_q50, peak_q90 = np.quantile(
        member_peak,
        [0.10, 0.50, 0.90],
        axis=0,
    ).astype(np.float32)

    peak_time_mean = (
        member_peak_idx.mean(
            axis=0
        ).astype(np.float32)
        / max(H - 1, 1)
    )

    peak_time_std = (
        member_peak_idx.std(
            axis=0
        ).astype(np.float32)
        / max(H - 1, 1)
    )

    h_grid = np.arange(
        H,
        dtype=np.int64,
    )[None, None, None, :]

    peak_idx_4d = (
        member_peak_idx[..., None]
    )

    prob_is_peak = np.mean(
        peak_idx_4d == h_grid,
        axis=0,
    ).astype(np.float32)

    prob_within_1h = np.mean(
        np.abs(
            peak_idx_4d - h_grid
        ) <= 1,
        axis=0,
    ).astype(np.float32)

    # ------------------------------------------------------------
    # Member-wise temporal slope information
    # ------------------------------------------------------------
    slope = np.empty_like(P)

    slope[..., 0] = 0.0
    slope[..., 1:] = (
        P[..., 1:]
        - P[..., :-1]
    )

    slope_q10, slope_q50, slope_q90 = np.quantile(
        slope,
        [0.10, 0.50, 0.90],
        axis=0,
    ).astype(np.float32)

    def repeat_h(x_ng):
        return np.repeat(
            x_ng[..., None],
            H,
            axis=2,
        )

    peak_q10_h = repeat_h(peak_q10)
    peak_q50_h = repeat_h(peak_q50)
    peak_q90_h = repeat_h(peak_q90)

    peak_time_mean_h = repeat_h(
        peak_time_mean
    )

    peak_time_std_h = repeat_h(
        peak_time_std
    )

    X = np.stack(
        [
            member_mean - center,
            q50 - center,
            q10 - center,
            q25 - center,
            q75 - center,
            q90 - center,
            q90 - q50,
            q50 - q10,
            (q90 - q50) - (q50 - q10),
            member_std,
            skew,
            kurt,
            p_range / std_safe,
            frac_above_center,
            peak_q50_h - center,
            peak_q90_h - center,
            peak_q90_h - peak_q10_h,
            peak_time_mean_h,
            peak_time_std_h,
            prob_is_peak,
            prob_within_1h,
            slope_q50,
            slope_q90 - slope_q10,
            (
                (slope_q90 - slope_q50)
                - (slope_q50 - slope_q10)
            ),
            peak_q90_h - q90,
        ],
        axis=-1,
    ).astype(np.float32)

    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if X.shape[-1] != len(
        SHAPE_FEATURE_NAMES
    ):
        raise RuntimeError(
            f"Feature count {X.shape[-1]} "
            f"!= {len(SHAPE_FEATURE_NAMES)}"
        )

    return X


# =============================================================================
# FLATTEN SAMPLE BLOCKS
# =============================================================================

def flatten_block(
    X_shape_cube: np.ndarray,
    ds,
    split: str,
    sample_indices: np.ndarray,
    clean_point_cube: np.ndarray,
):
    valid_cube = ds[
        f"{split}_valid_mask"
    ][sample_indices]

    X_cube = X_shape_cube[
        sample_indices
    ].astype(np.float32)

    obs_cube = ds[
        f"{split}_obs_wl_msl"
    ][sample_indices].astype(np.float64)

    g_cube = ds[
        f"{split}_gauge_idx"
    ][sample_indices].astype(np.int64)

    base_cube = clean_point_cube[
        sample_indices
    ].astype(np.float64)

    valid = valid_cube.reshape(-1)

    X = X_cube.reshape(
        -1,
        X_cube.shape[-1],
    )[valid]

    obs = obs_cube.reshape(-1)[valid]
    g_idx = g_cube.reshape(-1)[valid]
    base = base_cube.reshape(-1)[valid]

    residual = obs - base

    return {
        "X": X,
        "obs": obs,
        "g_idx": g_idx,
        "base": base,
        "residual": residual,
    }


# =============================================================================
# PEAK-GATED PER-GAUGE RIDGE
# =============================================================================

def smooth_peak_gate(
    base: np.ndarray,
    q_gate: float,
    q_full: float,
):
    return np.clip(
        (
            np.abs(base)
            - q_gate
        )
        / max(
            q_full - q_gate,
            1e-6,
        ),
        0.0,
        1.0,
    )


def fit_one_gauge_ridge(
    X: np.ndarray,
    residual: np.ndarray,
    obs: np.ndarray,
    base: np.ndarray,
    gate_pct: float,
    alpha: float,
    peak_weight: float,
):
    """
    No intercept.

    After standardization, an average member geometry maps to zero correction.
    This prevents the model from becoming another generic bias corrector.
    """

    abs_base = np.abs(base)

    q_gate = float(
        np.percentile(
            abs_base,
            gate_pct,
        )
    )

    q_full = float(
        np.percentile(
            abs_base,
            min(
                99.0,
                gate_pct + 7.5,
            ),
        )
    )

    if q_full <= q_gate + 1e-6:
        q_full = q_gate + 1e-3

    selected = (
        abs_base >= q_gate
    )

    if selected.sum() < max(
        100,
        5 * X.shape[1],
    ):
        selected = np.ones(
            abs_base.shape,
            dtype=bool,
        )

    Xs = X[selected].astype(np.float64)
    ys = residual[selected].astype(np.float64)
    obs_s = obs[selected].astype(np.float64)

    x_mean = Xs.mean(
        axis=0
    )

    x_std = Xs.std(
        axis=0
    )

    x_std = np.where(
        x_std < 1e-6,
        1.0,
        x_std,
    )

    Z = (
        Xs - x_mean
    ) / x_std

    # Peak threshold is based on ALL available rows for this gauge in the
    # fitting block, not only the gated subset.
    obs_peak_thr = float(
        np.percentile(
            np.abs(obs),
            PEAK_PERCENTILE,
        )
    )

    weights = (
        1.0
        + float(peak_weight)
        * (
            np.abs(obs_s)
            >= obs_peak_thr
        ).astype(np.float64)
    )

    sw = np.sqrt(weights)

    Zw = (
        Z * sw[:, None]
    )

    yw = (
        ys * sw
    )

    A = Zw.T @ Zw
    b = Zw.T @ yw

    A.flat[
        :: A.shape[0] + 1
    ] += float(alpha)

    try:
        coef = np.linalg.solve(
            A,
            b,
        )
    except np.linalg.LinAlgError:
        coef = (
            np.linalg.pinv(A)
            @ b
        )

    return {
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "coef": coef.astype(np.float32),
        "q_gate": q_gate,
        "q_full": q_full,
    }


def fit_per_gauge_models(
    X,
    residual,
    obs,
    base,
    g_idx,
    n_gauges,
    gate_pct,
    alpha,
    peak_weight,
):
    models = []

    for g in range(n_gauges):

        m = (
            g_idx == g
        )

        if m.sum() == 0:
            models.append(None)
            continue

        models.append(
            fit_one_gauge_ridge(
                X[m],
                residual[m],
                obs[m],
                base[m],
                gate_pct=gate_pct,
                alpha=alpha,
                peak_weight=peak_weight,
            )
        )

    return models


def predict_per_gauge_raw_and_gate(
    models,
    X,
    base,
    g_idx,
):
    raw = np.zeros(
        base.size,
        dtype=np.float64,
    )

    gate = np.zeros(
        base.size,
        dtype=np.float64,
    )

    for g, model in enumerate(models):

        if model is None:
            continue

        m = (
            g_idx == g
        )

        if m.sum() == 0:
            continue

        Z = (
            X[m].astype(np.float64)
            - model[
                "x_mean"
            ].astype(np.float64)
        ) / model[
            "x_std"
        ].astype(np.float64)

        raw[m] = (
            Z
            @ model[
                "coef"
            ].astype(np.float64)
        )

        gate[m] = smooth_peak_gate(
            base[m],
            model["q_gate"],
            model["q_full"],
        )

    return raw, gate


# =============================================================================
# METRICS — SAME DEFINITIONS AS matched
# =============================================================================

def rmse(
    pred,
    obs,
):
    return float(
        np.sqrt(
            np.mean(
                (pred - obs) ** 2
            )
        )
    )


def willmott_d(
    pred,
    obs,
):
    o_bar = float(
        np.mean(obs)
    )

    num = float(
        np.sum(
            (pred - obs) ** 2
        )
    )

    den = float(
        np.sum(
            (
                np.abs(pred - o_bar)
                + np.abs(obs - o_bar)
            ) ** 2
        )
    )

    return (
        float(
            1.0 - num / den
        )
        if den > 0
        else np.nan
    )


def peak_rmse(
    pred,
    obs,
):
    thr = float(
        np.percentile(
            np.abs(obs),
            PEAK_PERCENTILE,
        )
    )

    m = (
        np.abs(obs) >= thr
    )

    return rmse(
        pred[m],
        obs[m],
    )


def mean_over_gauges_point(
    pred,
    obs,
    g_idx,
    n_gauges,
):
    rows = []

    for g in range(n_gauges):

        m = (
            g_idx == g
        )

        if m.sum() == 0:
            continue

        rows.append(
            {
                "g": g,
                "rmse": rmse(
                    pred[m],
                    obs[m],
                ),
                "peak_rmse": peak_rmse(
                    pred[m],
                    obs[m],
                ),
                "willmott_d": willmott_d(
                    pred[m],
                    obs[m],
                ),
                "n": int(m.sum()),
            }
        )

    return {
        "rmse": float(
            np.mean(
                [r["rmse"] for r in rows]
            )
        ),
        "peak_rmse": float(
            np.mean(
                [r["peak_rmse"] for r in rows]
            )
        ),
        "willmott_d": float(
            np.mean(
                [r["willmott_d"] for r in rows]
            )
        ),
    }


def crps_ensemble(
    members,
    obs,
):
    K, _ = members.shape

    term1 = np.abs(
        members
        - obs[None, :]
    ).mean(
        axis=0
    )

    ms = np.sort(
        members,
        axis=0,
    )

    coefs = (
        2.0
        * np.arange(
            1,
            K + 1,
            dtype=np.float64,
        )
        - K
        - 1.0
    ) / (
        K * K
    )

    term2 = (
        coefs[:, None]
        * ms
    ).sum(
        axis=0
    )

    return (
        term1 - term2
    )


def coverage_sharpness(
    members,
    obs,
    alpha,
):
    lo = np.quantile(
        members,
        (
            1.0 - alpha
        ) / 2.0,
        axis=0,
    )

    hi = np.quantile(
        members,
        1.0
        - (
            1.0 - alpha
        ) / 2.0,
        axis=0,
    )

    coverage = float(
        np.mean(
            (
                obs >= lo
            )
            & (
                obs <= hi
            )
        )
    )

    sharpness = float(
        np.mean(
            hi - lo
        )
    )

    return (
        coverage,
        sharpness,
    )


def pit_stats(
    members,
    obs,
):
    p = (
        members
        <= obs[None, :]
    ).mean(
        axis=0
    )

    return (
        float(p.mean()),
        float(p.var()),
    )


def per_gauge_full_metrics(
    point_pred,
    ensemble,
    obs,
    g_idx,
    n_gauges,
):
    crps_all = crps_ensemble(
        ensemble,
        obs,
    )

    rows = []

    for g in range(n_gauges):

        m = (
            g_idx == g
        )

        if m.sum() == 0:

            rows.append(
                {
                    "rmse": np.nan,
                    "peak_rmse": np.nan,
                    "willmott_d": np.nan,
                    "crps": np.nan,
                    "cov50": np.nan,
                    "cov90": np.nan,
                    "sharp50": np.nan,
                    "sharp90": np.nan,
                    "pit_mean": np.nan,
                    "pit_var": np.nan,
                    "n_valid_elems": 0,
                }
            )

            continue

        p = point_pred[m]
        o = obs[m]
        e = ensemble[:, m]

        cov50, sh50 = coverage_sharpness(
            e,
            o,
            0.50,
        )

        cov90, sh90 = coverage_sharpness(
            e,
            o,
            0.90,
        )

        pit_mean, pit_var = pit_stats(
            e,
            o,
        )

        rows.append(
            {
                "rmse": rmse(
                    p,
                    o,
                ),
                "peak_rmse": peak_rmse(
                    p,
                    o,
                ),
                "willmott_d": willmott_d(
                    p,
                    o,
                ),
                "crps": float(
                    crps_all[m].mean()
                ),
                "cov50": cov50,
                "cov90": cov90,
                "sharp50": sh50,
                "sharp90": sh90,
                "pit_mean": pit_mean,
                "pit_var": pit_var,
                "n_valid_elems": int(
                    m.sum()
                ),
            }
        )

    return rows


def mean_metric(
    rows,
    key,
):
    vals = [
        r[key]
        for r in rows
        if (
            r["n_valid_elems"] > 0
            and np.isfinite(
                r[key]
            )
        )
    ]

    return float(
        np.mean(vals)
    )


# =============================================================================
# BLOCKED CV
# =============================================================================

def blocked_folds(
    sample_indices: np.ndarray,
    n_folds: int,
):
    return [
        x.astype(np.int64)
        for x in np.array_split(
            sample_indices,
            n_folds,
        )
        if len(x) > 0
    ]


def run_internal_cv(
    X_shape_train,
    ds,
    clean_train,
    n_gauges,
):
    n_train_samples = ds[
        "train_valid_mask"
    ].shape[0]

    n_internal = max(
        1,
        int(
            round(
                INTERNAL_VAL_FRAC
                * n_train_samples
            )
        ),
    )

    n_base_fit = (
        n_train_samples
        - n_internal
    )

    internal_samples = np.arange(
        n_base_fit,
        n_train_samples,
        dtype=np.int64,
    )

    folds = blocked_folds(
        internal_samples,
        N_BLOCKED_FOLDS,
    )

    print(
        "\n[shape CV] exact residual split:"
    )

    print(
        f"  residual TRAIN total = "
        f"{n_train_samples:,}"
    )

    print(
        f"  original matched fit      = "
        f"{n_base_fit:,}"
    )

    print(
        f"  shape-refiner block  = "
        f"{n_internal:,}"
    )

    print(
        f"  blocked folds        = "
        f"{[len(f) for f in folds]}"
    )

    cv_rows = []

    for feature_name, feature_idx in FEATURE_SETS.items():

        print(
            f"\n[shape CV] feature_set="
            f"{feature_name} "
            f"(F={len(feature_idx)})"
        )

        # Build fold data once for this feature set.
        fold_data = []

        for k in range(
            len(folds)
        ):

            va_idx = folds[k]

            tr_idx = np.concatenate(
                [
                    folds[j]
                    for j in range(
                        len(folds)
                    )
                    if j != k
                ]
            )

            tr = flatten_block(
                X_shape_train[
                    ...,
                    feature_idx
                ],
                ds,
                "train",
                tr_idx,
                clean_train,
            )

            va = flatten_block(
                X_shape_train[
                    ...,
                    feature_idx
                ],
                ds,
                "train",
                va_idx,
                clean_train,
            )

            baseline = mean_over_gauges_point(
                va["base"],
                va["obs"],
                va["g_idx"],
                n_gauges,
            )

            fold_data.append(
                {
                    "tr": tr,
                    "va": va,
                    "baseline": baseline,
                }
            )

        for gate_pct in GATE_PERCENTILES:

            for alpha in RIDGE_ALPHAS:

                for peak_weight in PEAK_WEIGHTS:

                    fold_raw = []

                    for fd in fold_data:

                        tr = fd["tr"]
                        va = fd["va"]

                        models = fit_per_gauge_models(
                            tr["X"],
                            tr["residual"],
                            tr["obs"],
                            tr["base"],
                            tr["g_idx"],
                            n_gauges,
                            gate_pct=gate_pct,
                            alpha=alpha,
                            peak_weight=peak_weight,
                        )

                        raw, gate = (
                            predict_per_gauge_raw_and_gate(
                                models,
                                va["X"],
                                va["base"],
                                va["g_idx"],
                            )
                        )

                        fold_raw.append(
                            {
                                "va": va,
                                "raw": raw,
                                "gate": gate,
                                "baseline": fd[
                                    "baseline"
                                ],
                            }
                        )

                    for shrink in SHRINKAGES:

                        for cap in CORRECTION_CAPS_M:

                            peaks = []
                            rmses = []
                            base_peaks = []
                            base_rmses = []

                            for fr in fold_raw:

                                correction = (
                                    fr["gate"]
                                    * float(shrink)
                                    * np.clip(
                                        fr["raw"],
                                        -float(cap),
                                        float(cap),
                                    )
                                )

                                pred = (
                                    fr["va"]["base"]
                                    + correction
                                )

                                m = mean_over_gauges_point(
                                    pred,
                                    fr["va"]["obs"],
                                    fr["va"]["g_idx"],
                                    n_gauges,
                                )

                                peaks.append(
                                    m["peak_rmse"]
                                )

                                rmses.append(
                                    m["rmse"]
                                )

                                base_peaks.append(
                                    fr[
                                        "baseline"
                                    ][
                                        "peak_rmse"
                                    ]
                                )

                                base_rmses.append(
                                    fr[
                                        "baseline"
                                    ][
                                        "rmse"
                                    ]
                                )

                            row = {
                                "feature_set": feature_name,
                                "gate_pct": gate_pct,
                                "alpha": alpha,
                                "peak_weight": peak_weight,
                                "shrink": shrink,
                                "cap_m": cap,
                                "cv_peak_rmse": float(
                                    np.mean(peaks)
                                ),
                                "cv_rmse": float(
                                    np.mean(rmses)
                                ),
                                "cv_base_peak_rmse": float(
                                    np.mean(base_peaks)
                                ),
                                "cv_base_rmse": float(
                                    np.mean(base_rmses)
                                ),
                            }

                            cv_rows.append(row)

                    print(
                        f"  gate={gate_pct:4.1f} "
                        f"alpha={alpha:6.1f} "
                        f"peak_w={peak_weight:4.1f} "
                        f"done"
                    )

    eligible = [
        r
        for r in cv_rows
        if (
            r["cv_rmse"]
            <= (
                r["cv_base_rmse"]
                + MAX_ALLOWED_RMSE_DEGRADATION_M
            )
        )
    ]

    pool = (
        eligible
        if eligible
        else cv_rows
    )

    best = min(
        pool,
        key=lambda r: (
            r["cv_peak_rmse"],
            r["cv_rmse"],
        ),
    )

    print(
        "\n[shape CV] SELECTED:"
    )

    print(
        json.dumps(
            best,
            indent=2,
        )
    )

    print(
        "\n[shape CV] internal improvement:"
    )

    print(
        f"  peak_RMSE: "
        f"{best['cv_base_peak_rmse']:.4f} "
        f"-> {best['cv_peak_rmse']:.4f}"
    )

    print(
        f"  RMSE     : "
        f"{best['cv_base_rmse']:.4f} "
        f"-> {best['cv_rmse']:.4f}"
    )

    return (
        best,
        cv_rows,
        internal_samples,
    )


# =============================================================================
# RECONSTRUCT EXACT matched SPECTRA PROBABILISTIC ENSEMBLE
# =============================================================================

def reconstruct_matched_spectra_ensemble(
    P_samples_eval: np.ndarray,
    ds,
    clean_eval_cube: np.ndarray,
    delta_sigma_eval_cube: np.ndarray,
):
    K = P_samples_eval.shape[0]

    valid = ds[
        "eval_valid_mask"
    ]

    valid_flat = valid.reshape(-1)

    P_flat = (
        P_samples_eval
        .reshape(
            K,
            -1,
        )[
            :,
            valid_flat,
        ]
        .astype(np.float64)
    )

    P_mean_flat = P_flat.mean(
        axis=0
    )

    sigma_s_raw = np.maximum(
        ds[
            "eval_sigma_spectra"
        ]
        .reshape(-1)[
            valid_flat
        ]
        .astype(np.float64),
        1e-6,
    )

    # Exact matched logic.
    eps_shape = (
        P_flat
        - P_mean_flat[None, :]
    ) / sigma_s_raw[None, :]

    eps_shape = (
        eps_shape
        - eps_shape.mean(
            axis=0,
            keepdims=True,
        )
    )

    eps_std = eps_shape.std(
        axis=0,
        ddof=0,
        keepdims=True,
    )

    eps_shape = (
        eps_shape
        / np.maximum(
            eps_std,
            1e-6,
        )
    )

    sigma_delta = (
        delta_sigma_eval_cube
        .reshape(-1)[
            valid_flat
        ]
        .astype(np.float64)
    )

    sigma_total = np.sqrt(
        sigma_s_raw ** 2
        + sigma_delta ** 2
    )

    clean_point_flat = (
        clean_eval_cube
        .reshape(-1)[
            valid_flat
        ]
        .astype(np.float64)
    )

    ensemble = (
        clean_point_flat[None, :]
        + sigma_total[None, :]
        * eps_shape
    )

    return ensemble


# =============================================================================
# matched SUMMARY / SANITY CHECK
# =============================================================================

def read_matched_row(
    predictor: str,
):
    if not MATCHED_SUMMARY_PATH.exists():
        return None

    with open(
        MATCHED_SUMMARY_PATH,
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    for r in rows:

        if (
            r.get("predictor")
            == predictor
        ):

            out = {}

            for k in [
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
            ]:

                try:
                    out[k] = float(r[k])
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                ):
                    out[k] = np.nan

            return out

    return None


def assert_baseline_matches_matched(
    reconstructed: dict,
):
    expected = read_matched_row(
        "spectra_twostage_prob_ensemble"
    )

    if expected is None:

        print(
            "[sanity] matched summary row unavailable; "
            "skipping numerical cross-check"
        )

        return

    print(
        "\n[sanity] reconstructed baseline vs saved matched:"
    )

    keys = [
        "rmse",
        "peak_rmse",
        "crps",
        "cov90",
    ]

    max_diff = 0.0

    for k in keys:

        a = reconstructed[k]
        b = expected[k]

        diff = abs(
            a - b
        )

        max_diff = max(
            max_diff,
            diff,
        )

        print(
            f"  {k:<10s} "
            f"reconstructed={a:.6f} "
            f"saved_matched={b:.6f} "
            f"diff={diff:.2e}"
        )

    if max_diff > 1e-3:
        raise ValueError(
            "Reconstructed SPECTRA baseline does not match matched "
            f"(max diff={max_diff:.3e}). Refusing to evaluate "
            "the shape refiner on a mismatched baseline."
        )


# =============================================================================
# SAVE HELPERS
# =============================================================================

def save_csv(
    path: Path,
    rows,
    fieldnames,
):
    with open(
        path,
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        w.writeheader()
        w.writerows(rows)

    print(
        f"[save] {path}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    set_seed(SEED)

    print(
        f"[device] {DEVICE}"
    )

    print(
        "[rule] no SPECTRA model is loaded; "
        "this script uses the already-saved frozen K-member files."
    )

    # -------------------------------------------------------------------------
    # 0) Required files
    # -------------------------------------------------------------------------
    required = [
        DATASET_PATH,
        STATIC_FEATS_PATH,
        VAL_SAMPLES_PATH,
        TEST_SAMPLES_PATH,
        MEAN_CKPT,
        SIGMA_CKPT,
        TAU_PATH,
    ]

    for p in required:

        if not p.exists():
            raise FileNotFoundError(p)

    # -------------------------------------------------------------------------
    # 1) Residual dataset
    # -------------------------------------------------------------------------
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
        f"  TRAIN = {ds['train_eta_spectra'].shape}"
    )

    print(
        f"  EVAL  = {ds['eval_eta_spectra'].shape}"
    )

    # -------------------------------------------------------------------------
    # 2) Load exact K=16 saved member files already used by residual builder
    # -------------------------------------------------------------------------
    print(
        "\n[exact saved SPECTRA members]"
    )

    P_train = load_exact_member_split(
        VAL_SAMPLES_PATH,
        RESIDUAL_TRAIN_YEARS,
        ds["train_eta_adcirc"],
        ds["train_tide"],
        "residual TRAIN / SPECTRA VAL",
    )

    P_eval = load_exact_member_split(
        TEST_SAMPLES_PATH,
        FINAL_EVAL_YEARS,
        ds["eval_eta_adcirc"],
        ds["eval_tide"],
        "final EVAL / SPECTRA TEST",
    )

    # -------------------------------------------------------------------------
    # 3) Extract SPECTRA-only member geometry
    # -------------------------------------------------------------------------
    print(
        "\n[shape features] extracting from exact saved members ..."
    )

    X_shape_train = ensemble_shape_features(
        P_train,
        ds["train_eta_spectra"],
    )

    X_shape_eval = ensemble_shape_features(
        P_eval,
        ds["eval_eta_spectra"],
    )

    print(
        f"  TRAIN shape features = "
        f"{X_shape_train.shape}"
    )

    print(
        f"  EVAL  shape features = "
        f"{X_shape_eval.shape}"
    )

    # -------------------------------------------------------------------------
    # 4) Reconstruct exact existing leakage-free matched SPECTRA baseline
    # -------------------------------------------------------------------------
    print(
        "\n[matched baseline] reconstructing existing clean SPECTRA ..."
    )

    clean_train, _ = predict_existing_matched_spectra(
        ds,
        "train",
        gauge_ids,
    )

    clean_eval, delta_sigma_eval = predict_existing_matched_spectra(
        ds,
        "eval",
        gauge_ids,
    )

    # -------------------------------------------------------------------------
    # 5) Internal blocked CV only inside final 15% residual-TRAIN block
    # -------------------------------------------------------------------------
    best, cv_rows, internal_samples = run_internal_cv(
        X_shape_train,
        ds,
        clean_train,
        n_gauges,
    )

    save_csv(
        OUT_CV,
        cv_rows,
        list(
            cv_rows[0].keys()
        ),
    )

    # -------------------------------------------------------------------------
    # 6) Fit selected refiner on the whole internal block
    # -------------------------------------------------------------------------
    feature_idx = FEATURE_SETS[
        best["feature_set"]
    ]

    shape_train = flatten_block(
        X_shape_train[
            ...,
            feature_idx
        ],
        ds,
        "train",
        internal_samples,
        clean_train,
    )

    final_models = fit_per_gauge_models(
        shape_train["X"],
        shape_train["residual"],
        shape_train["obs"],
        shape_train["base"],
        shape_train["g_idx"],
        n_gauges,
        gate_pct=best["gate_pct"],
        alpha=best["alpha"],
        peak_weight=best["peak_weight"],
    )

    # Compact saved model.
    coef = np.stack(
        [
            (
                m["coef"]
                if m is not None
                else np.zeros(
                    len(feature_idx),
                    dtype=np.float32,
                )
            )
            for m in final_models
        ],
        axis=0,
    )

    x_mean = np.stack(
        [
            (
                m["x_mean"]
                if m is not None
                else np.zeros(
                    len(feature_idx),
                    dtype=np.float32,
                )
            )
            for m in final_models
        ],
        axis=0,
    )

    x_std = np.stack(
        [
            (
                m["x_std"]
                if m is not None
                else np.ones(
                    len(feature_idx),
                    dtype=np.float32,
                )
            )
            for m in final_models
        ],
        axis=0,
    )

    q_gate = np.array(
        [
            (
                m["q_gate"]
                if m is not None
                else np.inf
            )
            for m in final_models
        ],
        dtype=np.float32,
    )

    q_full = np.array(
        [
            (
                m["q_full"]
                if m is not None
                else np.inf
            )
            for m in final_models
        ],
        dtype=np.float32,
    )

    np.savez_compressed(
        OUT_MODEL,
        coef=coef,
        x_mean=x_mean,
        x_std=x_std,
        q_gate=q_gate,
        q_full=q_full,
        feature_idx=np.array(
            feature_idx,
            dtype=np.int64,
        ),
        feature_names=np.array(
            [
                SHAPE_FEATURE_NAMES[i]
                for i in feature_idx
            ],
            dtype=str,
        ),
        feature_set=np.array(
            [best["feature_set"]],
            dtype=str,
        ),
        gate_pct=np.array(
            [best["gate_pct"]],
            dtype=np.float32,
        ),
        alpha=np.array(
            [best["alpha"]],
            dtype=np.float32,
        ),
        peak_weight=np.array(
            [best["peak_weight"]],
            dtype=np.float32,
        ),
        shrink=np.array(
            [best["shrink"]],
            dtype=np.float32,
        ),
        cap_m=np.array(
            [best["cap_m"]],
            dtype=np.float32,
        ),
    )

    print(
        f"[save] {OUT_MODEL}"
    )

    # -------------------------------------------------------------------------
    # 7) FINAL EVAL — 2011-2014 touched now for scoring only
    # -------------------------------------------------------------------------
    print(
        "\n[FINAL EVAL 2011-2014]"
    )

    all_eval_samples = np.arange(
        ds[
            "eval_valid_mask"
        ].shape[0],
        dtype=np.int64,
    )

    test = flatten_block(
        X_shape_eval[
            ...,
            feature_idx
        ],
        ds,
        "eval",
        all_eval_samples,
        clean_eval,
    )

    raw_corr, gate = (
        predict_per_gauge_raw_and_gate(
            final_models,
            test["X"],
            test["base"],
            test["g_idx"],
        )
    )

    correction = (
        gate
        * float(
            best["shrink"]
        )
        * np.clip(
            raw_corr,
            -float(
                best["cap_m"]
            ),
            float(
                best["cap_m"]
            ),
        )
    )

    refined_point = (
        test["base"]
        + correction
    )

    # -------------------------------------------------------------------------
    # 8) Reconstruct exact matched ensemble and shift by shape-only correction
    # -------------------------------------------------------------------------
    base_ensemble = reconstruct_matched_spectra_ensemble(
        P_eval,
        ds,
        clean_eval,
        delta_sigma_eval,
    )

    refined_ensemble = (
        base_ensemble
        + correction[None, :]
    )

    base_rows = per_gauge_full_metrics(
        test["base"],
        base_ensemble,
        test["obs"],
        test["g_idx"],
        n_gauges,
    )

    refined_rows = per_gauge_full_metrics(
        refined_point,
        refined_ensemble,
        test["obs"],
        test["g_idx"],
        n_gauges,
    )

    base_summary = {
        "predictor": "spectra_twostage_prob_baseline",
        "rmse": mean_metric(
            base_rows,
            "rmse",
        ),
        "peak_rmse": mean_metric(
            base_rows,
            "peak_rmse",
        ),
        "willmott_d": mean_metric(
            base_rows,
            "willmott_d",
        ),
        "crps": mean_metric(
            base_rows,
            "crps",
        ),
        "cov50": mean_metric(
            base_rows,
            "cov50",
        ),
        "cov90": mean_metric(
            base_rows,
            "cov90",
        ),
        "sharp50": mean_metric(
            base_rows,
            "sharp50",
        ),
        "sharp90": mean_metric(
            base_rows,
            "sharp90",
        ),
        "pit_mean": mean_metric(
            base_rows,
            "pit_mean",
        ),
        "pit_var": mean_metric(
            base_rows,
            "pit_var",
        ),
    }

    refined_summary = {
        "predictor": "spectra_shape_refined_ensemble",
        "rmse": mean_metric(
            refined_rows,
            "rmse",
        ),
        "peak_rmse": mean_metric(
            refined_rows,
            "peak_rmse",
        ),
        "willmott_d": mean_metric(
            refined_rows,
            "willmott_d",
        ),
        "crps": mean_metric(
            refined_rows,
            "crps",
        ),
        "cov50": mean_metric(
            refined_rows,
            "cov50",
        ),
        "cov90": mean_metric(
            refined_rows,
            "cov90",
        ),
        "sharp50": mean_metric(
            refined_rows,
            "sharp50",
        ),
        "sharp90": mean_metric(
            refined_rows,
            "sharp90",
        ),
        "pit_mean": mean_metric(
            refined_rows,
            "pit_mean",
        ),
        "pit_var": mean_metric(
            refined_rows,
            "pit_var",
        ),
    }

    # Verify baseline before interpreting refinement.
    assert_baseline_matches_matched(
        base_summary
    )

    print(
        "\n=== FINAL PROBABILISTIC RESULTS ==="
    )

    print(
        f"{'predictor':<38s} "
        f"{'RMSE':>8s} "
        f"{'peak_RMSE':>10s} "
        f"{'CRPS':>8s} "
        f"{'cov90':>7s} "
        f"{'pit_var':>8s}"
    )

    for s in [
        base_summary,
        refined_summary,
    ]:

        print(
            f"{s['predictor']:<38s} "
            f"{s['rmse']:>8.4f} "
            f"{s['peak_rmse']:>10.4f} "
            f"{s['crps']:>8.4f} "
            f"{s['cov90']:>7.3f} "
            f"{s['pit_var']:>8.4f}"
        )

    adcirc_target = read_matched_row(
        "adcirc_twostage_prob_ensemble"
    )

    if adcirc_target is not None:

        print(
            "\n=== ADCIRC PROBABILISTIC BENCHMARK ==="
        )

        print(
            f"peak_RMSE={adcirc_target['peak_rmse']:.4f}  "
            f"RMSE={adcirc_target['rmse']:.4f}  "
            f"CRPS={adcirc_target['crps']:.4f}"
        )

        gap = (
            refined_summary[
                "peak_rmse"
            ]
            - adcirc_target[
                "peak_rmse"
            ]
        )

        if gap < 0:

            print(
                f"SUCCESS: refined SPECTRA beats the ADCIRC "
                f"probabilistic benchmark by {-gap:.4f} m "
                f"in mean peak RMSE."
            )

        else:

            print(
                f"NOT YET: refined SPECTRA remains "
                f"{gap:.4f} m above the ADCIRC probabilistic "
                f"benchmark in mean peak RMSE."
            )

    # -------------------------------------------------------------------------
    # 9) Diagnostics
    # -------------------------------------------------------------------------
    active = (
        gate > 0
    )

    print(
        "\n=== CORRECTION DIAGNOSTICS ==="
    )

    print(
        f"active elements          = "
        f"{100.0 * active.mean():.2f}%"
    )

    print(
        f"mean |correction|        = "
        f"{np.mean(np.abs(correction)):.4f} m"
    )

    mean_active_correction = (
        float(np.mean(np.abs(correction[active])))
        if active.any()
        else 0.0
    )

    print(
        f"mean |corr| when active  = "
        f"{mean_active_correction:.4f} m"
    )

    print(
        f"max |correction|         = "
        f"{np.max(np.abs(correction)):.4f} m"
    )

    # -------------------------------------------------------------------------
    # 10) Save per-gauge output
    # -------------------------------------------------------------------------
    per_gauge_rows = []

    for predictor, rows in [
        (
            "spectra_twostage_prob_baseline",
            base_rows,
        ),
        (
            "spectra_shape_refined_ensemble",
            refined_rows,
        ),
    ]:

        for g, r in enumerate(rows):

            out = {
                "gauge_id": str(
                    gauge_ids[g]
                ),
                "name": str(
                    gauge_names[g]
                ),
                "predictor": predictor,
            }

            out.update(r)

            per_gauge_rows.append(out)

    per_gauge_fields = [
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

    save_csv(
        OUT_PER_GAUGE,
        per_gauge_rows,
        per_gauge_fields,
    )

    # -------------------------------------------------------------------------
    # 11) Save summary
    # -------------------------------------------------------------------------
    summary_rows = [
        {
            **base_summary,
            "feature_set": "",
            "gate_pct": "",
            "alpha": "",
            "peak_weight": "",
            "shrink": "",
            "cap_m": "",
        },
        {
            **refined_summary,
            "feature_set": best[
                "feature_set"
            ],
            "gate_pct": best[
                "gate_pct"
            ],
            "alpha": best[
                "alpha"
            ],
            "peak_weight": best[
                "peak_weight"
            ],
            "shrink": best[
                "shrink"
            ],
            "cap_m": best[
                "cap_m"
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
        "feature_set",
        "gate_pct",
        "alpha",
        "peak_weight",
        "shrink",
        "cap_m",
    ]

    save_csv(
        OUT_SUMMARY,
        summary_rows,
        summary_fields,
    )


if __name__ == "__main__":
    main()
