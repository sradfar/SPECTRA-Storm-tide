"""
04_matched_output_correction.py
===============================

Leakage-free comparison of observational discrepancy correction on:

1) raw ADCIRC
2) raw SPECTRA
3) ADCIRC + deterministic discrepancy mean
4) SPECTRA + deterministic discrepancy mean
5) ADCIRC + two-stage probabilistic discrepancy
6) SPECTRA + two-stage probabilistic discrepancy

CRITICAL SPLIT RULE
-------------------
The final NCEP test years (2011-2014) are NEVER used for:
- training
- early stopping
- model selection
- sigma calibration
- temperature calibration

Instead, the original TRAIN cube is split along its sample axis:

    first 85%  -> fit
    last 15%   -> internal validation

The final EVAL cube (2011-2014) is touched only once, after every model and
temperature parameter has been fixed.

TWO-STAGE PROBABILISTIC DESIGN
------------------------------
Stage 1:
    Train discrepancy mean only:
        delta = OBS - BASE
        L_mean = MSE(mu_delta, delta)
                 + LAMBDA_TAIL * MSE_tail(mu_delta, delta)

Stage 2:
    Freeze the mean model completely.
    Train a separate sigma model on the remaining fixed residual:
        e = delta - mu_delta_fixed
        L_sigma = Gaussian NLL(e; 0, sigma_delta)

Stage 3:
    Calibrate a single multiplicative sigma temperature tau on the INTERNAL
    validation subset by minimum Gaussian CRPS.

For SPECTRA:
    final point = eta_spectra + mu_delta
    final ensemble =
        final point + sqrt(sigma_spectra^2 + (tau*sigma_delta)^2) * eps_shape

    eps_shape is taken from SPECTRA's own K-member ensemble deviations, so
    the original ensemble-member structure is reused.

For ADCIRC:
    final point = eta_adcirc + mu_delta
    final ensemble =
        final point + (tau*sigma_delta) * eps

    eps ~ N(0,1), K members, fixed random seed.

Outputs
-------
{OUT_DIR}/matched_correction_per_gauge.csv
{OUT_DIR}/matched_correction_summary.csv

Checkpoints/logs
----------------
{OUT_DIR}/adcirc_det_clean_mean.pt
{OUT_DIR}/spectra_det_clean_mean.pt
{OUT_DIR}/adcirc_twostage_sigma.pt
{OUT_DIR}/spectra_twostage_sigma.pt
{OUT_DIR}/adcirc_twostage_tau.npy
{OUT_DIR}/spectra_twostage_tau.npy
{OUT_DIR}/train_log_adcirc_det_clean_mean.csv
{OUT_DIR}/train_log_spectra_det_clean_mean.csv
{OUT_DIR}/train_log_adcirc_twostage_sigma.csv
{OUT_DIR}/train_log_spectra_twostage_sigma.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import erf
from spectra import paths


# =============================================================================
# CONFIG
# =============================================================================

DL_DIR = paths.OUTPUT_DIR

RESIDUAL_DIR = DL_DIR / "observation_correction"
DATASET_PATH = RESIDUAL_DIR / "observation_dataset_ncep.npz"
STATIC_FEATS_PATH = RESIDUAL_DIR / "gauge_static_feats.npz"

NCEP_RUN_DIR = DL_DIR / "spectra_ncep"
TEST_SAMPLES_PATH = NCEP_RUN_DIR / "test_preds.npz"

OUT_DIR = RESIDUAL_DIR

TEST_YEARS = list(range(2011, 2015))

# Internal validation carved only from original TRAIN split.
INTERNAL_VAL_FRAC = 0.15

# Static features
USE_STATIC_FEATS = True

# Shared architecture
D_GAUGE_EMB = 8
D_HORIZON_EMB = 4
HIDDEN = (64, 32)
DROPOUT = 0.10

LOGSIG_MIN = -6.0
LOGSIG_MAX = 2.0

# Mean training
MEAN_EPOCHS = 250
MEAN_BATCH_SIZE = 4096
MEAN_LR = 2e-3
MEAN_WEIGHT_DECAY = 1e-5
MEAN_EARLY_STOP_PAT = 30

# Peak-aware mean objective
LAMBDA_TAIL = 1.5
TAIL_PERCENTILE = 95.0

# Sigma training
SIGMA_EPOCHS = 250
SIGMA_BATCH_SIZE = 4096
SIGMA_LR = 2e-3
SIGMA_WEIGHT_DECAY = 1e-5
SIGMA_EARLY_STOP_PAT = 30

# Temperature calibration on INTERNAL validation only
TAU_GRID = np.linspace(0.50, 2.00, 61, dtype=np.float32)

# Final probabilistic ensemble size
# SPECTRA uses whatever K exists in test_preds.npz.
# ADCIRC uses the same K for fair probabilistic-score comparison.
SEED = 0

# Reporting
PEAK_PERCENTILE = 95.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

class MeanDiscrepancyMLP(nn.Module):
    """Shared discrepancy-mean architecture."""

    def __init__(
        self,
        n_numeric: int,
        n_gauges: int,
        n_horizons: int,
        d_static: int,
    ):
        super().__init__()

        self.gauge_emb = nn.Embedding(n_gauges, D_GAUGE_EMB)
        self.horizon_emb = nn.Embedding(n_horizons, D_HORIZON_EMB)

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

    def forward(self, x_num, g_idx, h_idx):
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
    """Separate uncertainty model trained after freezing the mean model."""

    def __init__(
        self,
        n_numeric: int,
        n_gauges: int,
        n_horizons: int,
        d_static: int,
    ):
        super().__init__()

        self.gauge_emb = nn.Embedding(n_gauges, D_GAUGE_EMB)
        self.horizon_emb = nn.Embedding(n_horizons, D_HORIZON_EMB)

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
        nn.init.constant_(self.head_logsig.bias, -2.0)

    def forward(self, x_num, g_idx, h_idx):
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

        return log_sig.clamp(LOGSIG_MIN, LOGSIG_MAX)


# =============================================================================
# STATIC FEATURES
# =============================================================================

def load_static_feats_aligned(
    static_path: Path,
    target_gauge_ids: np.ndarray,
) -> np.ndarray:

    if not static_path.exists():
        raise FileNotFoundError(
            f"{static_path} not found. "
            "Set USE_STATIC_FEATS=False or create the file first."
        )

    d = np.load(static_path, allow_pickle=True)

    src_ids = np.array([str(x) for x in d["gauge_ids"]])
    feats = d["feats"].astype(np.float32)

    tgt_ids = np.array([str(x) for x in target_gauge_ids])

    src_pos = {gid: i for i, gid in enumerate(src_ids)}

    missing = [gid for gid in tgt_ids if gid not in src_pos]

    if missing:
        raise ValueError(
            f"{len(missing)} target gauges are missing from "
            f"{static_path.name}: {missing[:10]}"
        )

    order = np.array([src_pos[gid] for gid in tgt_ids])
    aligned = feats[order]

    print(
        f"[static] loaded {aligned.shape[1]} static features "
        f"for {aligned.shape[0]} gauges"
    )

    return aligned


# =============================================================================
# DATA PREPARATION
# =============================================================================

def slice_split_cube(
    ds,
    split: str,
    sample_slice: slice,
) -> dict:

    required = [
        "valid_mask",
        "eta_spectra",
        "eta_adcirc",
        "tide",
        "sigma_spectra",
        "obs_wl_msl",
        "month",
        "gauge_idx",
        "horizon_idx",
    ]

    out = {}

    for name in required:
        key = f"{split}_{name}"

        if key not in ds:
            raise KeyError(f"Dataset is missing field: {key}")

        out[name] = ds[key][sample_slice]

    return out


def build_numeric_features(
    cube: dict,
    base_kind: str,
    static_by_gauge=None,
) -> dict:
    """
    base_kind:
        'adcirc'
        'spectra'
    """

    if base_kind not in {"adcirc", "spectra"}:
        raise ValueError(base_kind)

    valid = cube["valid_mask"]

    eta_s = cube["eta_spectra"][valid].astype(np.float32)
    eta_a = cube["eta_adcirc"][valid].astype(np.float32)
    tide = cube["tide"][valid].astype(np.float32)
    sigma_s = cube["sigma_spectra"][valid].astype(np.float32)
    obs = cube["obs_wl_msl"][valid].astype(np.float32)

    month = cube["month"][valid].astype(np.float32)
    g_idx = cube["gauge_idx"][valid].astype(np.int64)
    h_idx = cube["horizon_idx"][valid].astype(np.int64)

    sin_m = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    cos_m = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)

    if base_kind == "adcirc":
        base = eta_a
        surge = eta_a - tide

        x_num = np.stack(
            [
                eta_a,
                tide,
                surge,
                sin_m,
                cos_m,
            ],
            axis=-1,
        ).astype(np.float32)

    else:
        base = eta_s
        surge = eta_s - tide

        x_num = np.stack(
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

    if static_by_gauge is not None:
        x_num = np.concatenate(
            [
                x_num,
                static_by_gauge[g_idx],
            ],
            axis=-1,
        )

    delta = (obs - eta_a).astype(np.float32)

    return {
        "x_num": x_num,
        "g_idx": g_idx,
        "h_idx": h_idx,
        "obs": obs,
        "base": base.astype(np.float32),
        "eta_adcirc": eta_a,
        "eta_spectra": eta_s,
        "sigma_spectra": sigma_s,
        "delta": delta,
    }


def make_internal_fit_val(
    ds,
    base_kind: str,
    static_by_gauge=None,
):
    n_train_samples = ds["train_valid_mask"].shape[0]

    n_val = max(
        1,
        int(round(INTERNAL_VAL_FRAC * n_train_samples)),
    )

    n_fit = n_train_samples - n_val

    if n_fit < 1:
        raise ValueError(
            f"Not enough train samples: N={n_train_samples}"
        )

    fit_cube = slice_split_cube(
        ds,
        "train",
        slice(0, n_fit),
    )

    val_cube = slice_split_cube(
        ds,
        "train",
        slice(n_fit, n_train_samples),
    )

    fit = build_numeric_features(
        fit_cube,
        base_kind,
        static_by_gauge,
    )

    val = build_numeric_features(
        val_cube,
        base_kind,
        static_by_gauge,
    )

    print(
        f"[{base_kind}] internal split: "
        f"train samples={n_train_samples:,}, "
        f"fit={n_fit:,}, val={n_val:,}"
    )

    print(
        f"[{base_kind}] fit elems={fit['x_num'].shape[0]:,}, "
        f"val elems={val['x_num'].shape[0]:,}"
    )

    return fit, val


def flatten_final_eval(
    ds,
    base_kind: str,
    static_by_gauge=None,
):
    cube = slice_split_cube(
        ds,
        "eval",
        slice(None),
    )

    return build_numeric_features(
        cube,
        base_kind,
        static_by_gauge,
    )


def fit_tail_thresholds(
    obs,
    g_idx,
    n_gauges,
    pct,
):
    thr = np.zeros(n_gauges, dtype=np.float32)

    for g in range(n_gauges):
        m = g_idx == g

        if m.sum():
            thr[g] = float(
                np.percentile(np.abs(obs[m]), pct)
            )
        else:
            thr[g] = np.inf

    return thr


# =============================================================================
# STAGE 1: TRAIN CLEAN DETERMINISTIC MEAN
# =============================================================================

def train_mean_model(
    base_kind: str,
    fit: dict,
    val: dict,
    n_gauges: int,
    n_horizons: int,
    d_static: int,
):
    print(
        f"\n[{base_kind}] STAGE 1: "
        "train clean deterministic discrepancy mean"
    )

    set_seed(SEED)

    n_numeric = 5 if base_kind == "adcirc" else 6

    model = MeanDiscrepancyMLP(
        n_numeric=n_numeric,
        n_gauges=n_gauges,
        n_horizons=n_horizons,
        d_static=d_static,
    ).to(DEVICE)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=MEAN_LR,
        weight_decay=MEAN_WEIGHT_DECAY,
    )

    tail_thr = fit_tail_thresholds(
        fit["obs"],
        fit["g_idx"],
        n_gauges,
        TAIL_PERCENTILE,
    )

    def tail_mask(data):
        return (
            np.abs(data["obs"])
            >= tail_thr[data["g_idx"]]
        ).astype(np.float32)

    tm_fit = tail_mask(fit)
    tm_val = tail_mask(val)

    print(
        f"[{base_kind}] tail elems: "
        f"fit={int(tm_fit.sum()):,}/{tm_fit.size:,}, "
        f"val={int(tm_val.sum()):,}/{tm_val.size:,}"
    )

    x_fit = torch.from_numpy(fit["x_num"]).to(DEVICE)
    g_fit = torch.from_numpy(fit["g_idx"]).to(DEVICE)
    h_fit = torch.from_numpy(fit["h_idx"]).to(DEVICE)
    y_fit = torch.from_numpy(fit["delta"]).to(DEVICE)
    m_fit = torch.from_numpy(tm_fit).to(DEVICE)

    x_val = torch.from_numpy(val["x_num"]).to(DEVICE)
    g_val = torch.from_numpy(val["g_idx"]).to(DEVICE)
    h_val = torch.from_numpy(val["h_idx"]).to(DEVICE)
    y_val = torch.from_numpy(val["delta"]).to(DEVICE)
    m_val = torch.from_numpy(tm_val).to(DEVICE)

    N = x_fit.shape[0]

    best_loss = float("inf")
    best_state = None
    patience = 0
    log_rows = []

    for epoch in range(1, MEAN_EPOCHS + 1):

        model.train()
        perm = torch.randperm(N, device=DEVICE)

        train_mse_sum = 0.0
        train_tail_sum = 0.0
        train_loss_sum = 0.0

        for i in range(0, N, MEAN_BATCH_SIZE):

            b = perm[i : i + MEAN_BATCH_SIZE]

            mu = model(
                x_fit[b],
                g_fit[b],
                h_fit[b],
            )

            err2 = (mu - y_fit[b]) ** 2

            mse = err2.mean()

            mb = m_fit[b]

            tail = (
                (err2 * mb).sum()
                / mb.sum().clamp(min=1.0)
            )

            loss = mse + LAMBDA_TAIL * tail

            opt.zero_grad()
            loss.backward()
            opt.step()

            nb = float(b.numel())

            train_mse_sum += float(mse) * nb
            train_tail_sum += float(tail) * nb
            train_loss_sum += float(loss) * nb

        train_mse = train_mse_sum / N
        train_tail = train_tail_sum / N
        train_loss = train_loss_sum / N

        model.eval()

        with torch.no_grad():

            mu_val = model(
                x_val,
                g_val,
                h_val,
            )

            err2_val = (mu_val - y_val) ** 2

            val_mse = float(err2_val.mean())

            val_tail = float(
                (err2_val * m_val).sum()
                / m_val.sum().clamp(min=1.0)
            )

            val_loss = (
                val_mse
                + LAMBDA_TAIL * val_tail
            )

        log_rows.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "train_tail": train_tail,
                "train_loss": train_loss,
                "val_mse": val_mse,
                "val_tail": val_tail,
                "val_loss": val_loss,
            }
        )

        print(
            f"  {base_kind} mean ep {epoch:3d} "
            f"train_mse={train_mse:.5f} "
            f"train_tail={train_tail:.5f} "
            f"val_mse={val_mse:.5f} "
            f"val_tail={val_tail:.5f} "
            f"val_loss={val_loss:.5f}"
        )

        if val_loss < best_loss - 1e-6:

            best_loss = val_loss

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            patience = 0

        else:

            patience += 1

            if patience >= MEAN_EARLY_STOP_PAT:
                print(
                    f"  {base_kind} mean early stop @ {epoch}"
                )
                break

    if best_state is None:
        raise RuntimeError(
            f"{base_kind}: no valid mean checkpoint"
        )

    model.load_state_dict(best_state)

    ckpt = OUT_DIR / f"{base_kind}_det_clean_mean.pt"
    torch.save(best_state, ckpt)

    log_path = (
        OUT_DIR
        / f"train_log_{base_kind}_det_clean_mean.csv"
    )

    with open(log_path, "w", newline="") as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(log_rows[0].keys()),
        )

        w.writeheader()
        w.writerows(log_rows)

    print(f"[save] {ckpt}")
    print(f"[save] {log_path}")

    return model


# =============================================================================
# STAGE 2: TRAIN SIGMA AROUND FROZEN MEAN
# =============================================================================

def gaussian_nll_fixed_error(
    err: torch.Tensor,
    log_sig: torch.Tensor,
) -> torch.Tensor:

    return (
        0.5 * np.log(2.0 * np.pi)
        + log_sig
        + 0.5
        * (
            err
            * torch.exp(-log_sig)
        ) ** 2
    )


def train_sigma_model(
    base_kind: str,
    mean_model: MeanDiscrepancyMLP,
    fit: dict,
    val: dict,
    n_gauges: int,
    n_horizons: int,
    d_static: int,
):

    print(
        f"\n[{base_kind}] STAGE 2: "
        "train sigma around frozen mean"
    )

    set_seed(SEED)

    for p in mean_model.parameters():
        p.requires_grad_(False)

    mean_model.eval()

    n_numeric = 5 if base_kind == "adcirc" else 6

    sigma_model = SigmaDiscrepancyMLP(
        n_numeric=n_numeric,
        n_gauges=n_gauges,
        n_horizons=n_horizons,
        d_static=d_static,
    ).to(DEVICE)

    opt = torch.optim.Adam(
        sigma_model.parameters(),
        lr=SIGMA_LR,
        weight_decay=SIGMA_WEIGHT_DECAY,
    )

    x_fit = torch.from_numpy(fit["x_num"]).to(DEVICE)
    g_fit = torch.from_numpy(fit["g_idx"]).to(DEVICE)
    h_fit = torch.from_numpy(fit["h_idx"]).to(DEVICE)
    y_fit = torch.from_numpy(fit["delta"]).to(DEVICE)

    x_val = torch.from_numpy(val["x_num"]).to(DEVICE)
    g_val = torch.from_numpy(val["g_idx"]).to(DEVICE)
    h_val = torch.from_numpy(val["h_idx"]).to(DEVICE)
    y_val = torch.from_numpy(val["delta"]).to(DEVICE)

    with torch.no_grad():

        mu_fit = mean_model(
            x_fit,
            g_fit,
            h_fit,
        )

        mu_val = mean_model(
            x_val,
            g_val,
            h_val,
        )

    err_fit = y_fit - mu_fit
    err_val = y_val - mu_val

    print(
        f"[{base_kind}] frozen-error std: "
        f"fit={float(err_fit.std()):.4f} m, "
        f"val={float(err_val.std()):.4f} m"
    )

    N = x_fit.shape[0]

    best_loss = float("inf")
    best_state = None
    patience = 0
    log_rows = []

    for epoch in range(1, SIGMA_EPOCHS + 1):

        sigma_model.train()
        perm = torch.randperm(N, device=DEVICE)

        train_nll_sum = 0.0
        train_sig_sum = 0.0

        for i in range(0, N, SIGMA_BATCH_SIZE):

            b = perm[i : i + SIGMA_BATCH_SIZE]

            log_sig = sigma_model(
                x_fit[b],
                g_fit[b],
                h_fit[b],
            )

            nll = gaussian_nll_fixed_error(
                err_fit[b],
                log_sig,
            ).mean()

            opt.zero_grad()
            nll.backward()
            opt.step()

            nb = float(b.numel())

            train_nll_sum += float(nll) * nb
            train_sig_sum += (
                float(log_sig.exp().mean()) * nb
            )

        train_nll = train_nll_sum / N
        train_sig = train_sig_sum / N

        sigma_model.eval()

        with torch.no_grad():

            log_sig_val = sigma_model(
                x_val,
                g_val,
                h_val,
            )

            val_nll = float(
                gaussian_nll_fixed_error(
                    err_val,
                    log_sig_val,
                ).mean()
            )

            val_sig = float(
                log_sig_val.exp().mean()
            )

        log_rows.append(
            {
                "epoch": epoch,
                "train_nll": train_nll,
                "train_sigma_mean": train_sig,
                "val_nll": val_nll,
                "val_sigma_mean": val_sig,
            }
        )

        print(
            f"  {base_kind} sigma ep {epoch:3d} "
            f"train_nll={train_nll:+.5f} "
            f"train_sig={train_sig:.4f} "
            f"val_nll={val_nll:+.5f} "
            f"val_sig={val_sig:.4f}"
        )

        if val_nll < best_loss - 1e-6:

            best_loss = val_nll

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in sigma_model.state_dict().items()
            }

            patience = 0

        else:

            patience += 1

            if patience >= SIGMA_EARLY_STOP_PAT:
                print(
                    f"  {base_kind} sigma early stop @ {epoch}"
                )
                break

    if best_state is None:
        raise RuntimeError(
            f"{base_kind}: no valid sigma checkpoint"
        )

    sigma_model.load_state_dict(best_state)

    ckpt = OUT_DIR / f"{base_kind}_twostage_sigma.pt"
    torch.save(best_state, ckpt)

    log_path = (
        OUT_DIR
        / f"train_log_{base_kind}_twostage_sigma.csv"
    )

    with open(log_path, "w", newline="") as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(log_rows[0].keys()),
        )

        w.writeheader()
        w.writerows(log_rows)

    print(f"[save] {ckpt}")
    print(f"[save] {log_path}")

    return sigma_model


# =============================================================================
# TEMPERATURE CALIBRATION
# =============================================================================

def gaussian_crps(
    mu: np.ndarray,
    sigma: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:

    sigma = np.maximum(
        sigma.astype(np.float64),
        1e-8,
    )

    mu = mu.astype(np.float64)
    y = y.astype(np.float64)

    z = (y - mu) / sigma

    phi = (
        np.exp(-0.5 * z * z)
        / np.sqrt(2.0 * np.pi)
    )

    Phi = 0.5 * (
        1.0
        + erf(
            z / np.sqrt(2.0)
        )
    )

    return sigma * (
        z * (2.0 * Phi - 1.0)
        + 2.0 * phi
        - 1.0 / np.sqrt(np.pi)
    )


def calibrate_tau(
    base_kind: str,
    mean_model,
    sigma_model,
    val: dict,
) -> float:

    print(
        f"\n[{base_kind}] STAGE 3: "
        "calibrate tau on internal validation"
    )

    x = torch.from_numpy(val["x_num"]).to(DEVICE)
    g = torch.from_numpy(val["g_idx"]).to(DEVICE)
    h = torch.from_numpy(val["h_idx"]).to(DEVICE)

    mean_model.eval()
    sigma_model.eval()

    with torch.no_grad():

        mu = (
            mean_model(x, g, h)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        sigma = (
            sigma_model(x, g, h)
            .exp()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    y = val["delta"].astype(np.float64)

    rows = []

    for tau in TAU_GRID:

        sig_tau = (
            float(tau) * sigma
        )

        crps = float(
            np.mean(
                gaussian_crps(
                    mu,
                    sig_tau,
                    y,
                )
            )
        )

        lo = (
            mu
            - 1.6448536269514722 * sig_tau
        )

        hi = (
            mu
            + 1.6448536269514722 * sig_tau
        )

        cov90 = float(
            np.mean(
                (y >= lo) & (y <= hi)
            )
        )

        rows.append(
            {
                "tau": float(tau),
                "crps": crps,
                "cov90": cov90,
            }
        )

    best = min(
        rows,
        key=lambda r: (
            r["crps"],
            abs(r["cov90"] - 0.90),
        ),
    )

    tau = float(best["tau"])

    tau_path = (
        OUT_DIR / f"{base_kind}_twostage_tau.npy"
    )

    np.save(
        tau_path,
        np.array([tau], dtype=np.float32),
    )

    grid_path = (
        OUT_DIR
        / f"{base_kind}_twostage_tau_grid.csv"
    )

    with open(grid_path, "w", newline="") as f:

        w = csv.DictWriter(
            f,
            fieldnames=["tau", "crps", "cov90"],
        )

        w.writeheader()
        w.writerows(rows)

    print(
        f"[{base_kind}] tau={tau:.3f}, "
        f"internal-val CRPS={best['crps']:.5f}, "
        f"cov90={best['cov90']:.3f}"
    )

    print(f"[save] {tau_path}")
    print(f"[save] {grid_path}")

    return tau


# =============================================================================
# FINAL-EVAL PREDICTION
# =============================================================================

def predict_flat(
    model,
    data: dict,
    output_kind: str,
):
    """
    output_kind:
        'mean'
        'sigma'
    """

    x = torch.from_numpy(data["x_num"]).to(DEVICE)
    g = torch.from_numpy(data["g_idx"]).to(DEVICE)
    h = torch.from_numpy(data["h_idx"]).to(DEVICE)

    N = x.shape[0]
    B = 65536

    out = np.empty(N, dtype=np.float32)

    model.eval()

    with torch.no_grad():

        for i in range(0, N, B):

            sl = slice(i, i + B)

            pred = model(
                x[sl],
                g[sl],
                h[sl],
            )

            if output_kind == "sigma":
                pred = pred.exp()

            out[sl] = pred.cpu().numpy()

    return out


def load_spectra_test_samples(
    path: Path,
    n_expected: int,
):
    if not path.exists():
        raise FileNotFoundError(path)

    d = np.load(path)

    P = d["P_samples"].astype(np.float32)
    S = d["S"].astype(int)

    if P.ndim != 4:
        raise ValueError(
            f"P_samples must be [K,N,G,H], got {P.shape}"
        )

    if P.shape[1] != S.shape[0]:
        raise ValueError(
            f"P_samples N={P.shape[1]} != S N={S.shape[0]}"
        )

    keep = np.isin(
        S,
        np.array(TEST_YEARS, dtype=int),
    )

    P_sub = P[:, keep, :, :]

    if P_sub.shape[1] != n_expected:
        raise ValueError(
            f"After test-year filter, P_samples N="
            f"{P_sub.shape[1]} != expected {n_expected}"
        )

    print(
        f"[spectra samples] K={P_sub.shape[0]}, "
        f"N={P_sub.shape[1]}, years={TEST_YEARS}"
    )

    return P_sub


# =============================================================================
# METRICS
# =============================================================================

def rmse(pred, obs):
    return float(
        np.sqrt(
            np.mean(
                (pred - obs) ** 2
            )
        )
    )


def willmott_d(pred, obs):

    o_bar = float(np.mean(obs))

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
        float(1.0 - num / den)
        if den > 0
        else np.nan
    )


def peak_rmse(
    pred,
    obs,
    pct=PEAK_PERCENTILE,
):

    thr = np.percentile(
        np.abs(obs),
        pct,
    )

    m = np.abs(obs) >= thr

    return rmse(
        pred[m],
        obs[m],
    )


def crps_ensemble(
    members,
    obs,
):
    K, _ = members.shape

    term1 = np.abs(
        members - obs[None, :]
    ).mean(axis=0)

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
    ) / (K * K)

    term2 = (
        coefs[:, None] * ms
    ).sum(axis=0)

    return term1 - term2


def coverage_sharpness(
    members,
    obs,
    alpha,
):

    lo = np.quantile(
        members,
        (1.0 - alpha) / 2.0,
        axis=0,
    )

    hi = np.quantile(
        members,
        1.0 - (1.0 - alpha) / 2.0,
        axis=0,
    )

    coverage = float(
        np.mean(
            (obs >= lo)
            & (obs <= hi)
        )
    )

    sharpness = float(
        np.mean(
            hi - lo
        )
    )

    return coverage, sharpness


def pit_stats(
    members,
    obs,
):

    p = (
        members
        <= obs[None, :]
    ).mean(axis=0)

    return (
        float(p.mean()),
        float(p.var()),
    )


def deterministic_per_gauge(
    pred,
    obs,
    g_idx,
    n_gauges,
    predictor,
):

    rows = []

    for g in range(n_gauges):

        m = g_idx == g

        if m.sum() == 0:

            rows.append(
                {
                    "predictor": predictor,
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

        p = pred[m]
        o = obs[m]

        rows.append(
            {
                "predictor": predictor,
                "rmse": rmse(p, o),
                "peak_rmse": peak_rmse(p, o),
                "willmott_d": willmott_d(p, o),
                "crps": np.nan,
                "cov50": np.nan,
                "cov90": np.nan,
                "sharp50": np.nan,
                "sharp90": np.nan,
                "pit_mean": np.nan,
                "pit_var": np.nan,
                "n_valid_elems": int(m.sum()),
            }
        )

    return rows


def probabilistic_per_gauge(
    point_pred,
    ensemble,
    obs,
    g_idx,
    n_gauges,
    predictor,
):

    crps_all = crps_ensemble(
        ensemble,
        obs,
    )

    rows = []

    for g in range(n_gauges):

        m = g_idx == g

        if m.sum() == 0:

            rows.append(
                {
                    "predictor": predictor,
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
                "predictor": predictor,
                "rmse": rmse(p, o),
                "peak_rmse": peak_rmse(p, o),
                "willmott_d": willmott_d(p, o),
                "crps": float(
                    crps_all[m].mean()
                ),
                "cov50": cov50,
                "cov90": cov90,
                "sharp50": sh50,
                "sharp90": sh90,
                "pit_mean": pit_mean,
                "pit_var": pit_var,
                "n_valid_elems": int(m.sum()),
            }
        )

    return rows


# =============================================================================
# SUMMARY HELPERS
# =============================================================================

def mean_over_gauges(
    rows,
    key,
):
    vals = [
        r[key]
        for r in rows
        if r["n_valid_elems"] > 0
        and np.isfinite(
            r.get(key, np.nan)
        )
    ]

    return (
        float(np.mean(vals))
        if vals
        else np.nan
    )


def attach_gauge_metadata(
    rows,
    gauge_ids,
    gauge_names,
):
    out = []

    for g, r in enumerate(rows):

        rr = dict(r)

        rr["gauge_id"] = str(gauge_ids[g])
        rr["name"] = str(gauge_names[g])

        out.append(rr)

    return out


# =============================================================================
# MAIN
# =============================================================================

def main():

    set_seed(SEED)
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"[device] {DEVICE}")
    print(f"[load] {DATASET_PATH}")

    ds = np.load(
        DATASET_PATH,
        allow_pickle=True,
    )

    gauge_ids = ds["gauge_ids"]
    gauge_names = ds["gauge_names"]

    n_gauges = gauge_ids.shape[0]
    n_horizons = ds["horizon_offsets_h"].shape[0]

    static_by_gauge = None
    d_static = 0

    if USE_STATIC_FEATS:

        static_by_gauge = load_static_feats_aligned(
            STATIC_FEATS_PATH,
            gauge_ids,
        )

        d_static = static_by_gauge.shape[1]

    # -------------------------------------------------------------------------
    # Prepare clean fit/validation sets for BOTH backbones.
    # -------------------------------------------------------------------------
    adc_fit, adc_val = make_internal_fit_val(
        ds,
        "adcirc",
        static_by_gauge,
    )

    sp_fit, sp_val = make_internal_fit_val(
        ds,
        "spectra",
        static_by_gauge,
    )

    # -------------------------------------------------------------------------
    # Train deterministic means.
    # -------------------------------------------------------------------------
    adc_mean = train_mean_model(
        "adcirc",
        adc_fit,
        adc_val,
        n_gauges,
        n_horizons,
        d_static,
    )

    sp_mean = train_mean_model(
        "spectra",
        sp_fit,
        sp_val,
        n_gauges,
        n_horizons,
        d_static,
    )

    # -------------------------------------------------------------------------
    # Train uncertainty around FROZEN means.
    # -------------------------------------------------------------------------
    adc_sigma = train_sigma_model(
        "adcirc",
        adc_mean,
        adc_fit,
        adc_val,
        n_gauges,
        n_horizons,
        d_static,
    )

    sp_sigma = train_sigma_model(
        "spectra",
        sp_mean,
        sp_fit,
        sp_val,
        n_gauges,
        n_horizons,
        d_static,
    )

    # -------------------------------------------------------------------------
    # Calibrate tau on INTERNAL validation only.
    # -------------------------------------------------------------------------
    adc_tau = calibrate_tau(
        "adcirc",
        adc_mean,
        adc_sigma,
        adc_val,
    )

    sp_tau = calibrate_tau(
        "spectra",
        sp_mean,
        sp_sigma,
        sp_val,
    )

    # -------------------------------------------------------------------------
    # FINAL TEST: touched for first time only now.
    # -------------------------------------------------------------------------
    print(
        "\n[final test] evaluating untouched 2011-2014 eval set ..."
    )

    adc_eval = flatten_final_eval(
        ds,
        "adcirc",
        static_by_gauge,
    )

    sp_eval = flatten_final_eval(
        ds,
        "spectra",
        static_by_gauge,
    )

    obs = adc_eval["obs"].astype(np.float64)
    g_idx = adc_eval["g_idx"].astype(int)

    if not np.allclose(
        obs,
        sp_eval["obs"].astype(np.float64),
        equal_nan=True,
    ):
        raise ValueError(
            "ADCIRC and SPECTRA eval observations are not aligned."
        )

    if not np.array_equal(
        g_idx,
        sp_eval["g_idx"].astype(int),
    ):
        raise ValueError(
            "ADCIRC and SPECTRA eval gauge indices are not aligned."
        )

    # Raw point predictions.
    adc_raw = adc_eval["eta_adcirc"].astype(np.float64)
    sp_raw = sp_eval["eta_spectra"].astype(np.float64)

    # Clean deterministic discrepancy means.
    adc_mu = predict_flat(
        adc_mean,
        adc_eval,
        "mean",
    ).astype(np.float64)

    sp_mu = predict_flat(
        sp_mean,
        sp_eval,
        "mean",
    ).astype(np.float64)

    adc_det = adc_raw + adc_mu
    sp_det = sp_raw + sp_mu

    # Sigma.
    adc_sig = (
        adc_tau
        * predict_flat(
            adc_sigma,
            adc_eval,
            "sigma",
        ).astype(np.float64)
    )

    sp_sig_delta = (
        sp_tau
        * predict_flat(
            sp_sigma,
            sp_eval,
            "sigma",
        ).astype(np.float64)
    )

    # -------------------------------------------------------------------------
    # Load SPECTRA K-member final-test samples.
    # -------------------------------------------------------------------------
    n_test_samples = ds["eval_valid_mask"].shape[0]

    P_samples = load_spectra_test_samples(
        TEST_SAMPLES_PATH,
        n_test_samples,
    )

    K = P_samples.shape[0]

    valid = ds["eval_valid_mask"]
    valid_flat = valid.reshape(-1)

    P_flat = (
        P_samples
        .reshape(K, -1)[:, valid_flat]
        .astype(np.float64)
    )

    P_mean_flat = P_flat.mean(axis=0)

    sigma_s_raw = np.maximum(
        sp_eval["sigma_spectra"].astype(np.float64),
        1e-6,
    )

    eps_shape = (
        P_flat
        - P_mean_flat[None, :]
    ) / sigma_s_raw[None, :]

    # Normalize member shape exactly to zero mean and unit sample std per element.
    # This removes small K=16 scale drift before applying desired sigma_total.
    eps_shape = (
        eps_shape
        - eps_shape.mean(axis=0, keepdims=True)
    )

    eps_std = eps_shape.std(
        axis=0,
        ddof=0,
        keepdims=True,
    )

    eps_shape = (
        eps_shape
        / np.maximum(eps_std, 1e-6)
    )

    # SPECTRA total predictive spread.
    sigma_total_sp = np.sqrt(
        sigma_s_raw ** 2
        + sp_sig_delta ** 2
    )

    sp_ens = (
        sp_det[None, :]
        + sigma_total_sp[None, :]
        * eps_shape
    )

    # ADCIRC probabilistic ensemble.
    rng = np.random.default_rng(SEED)

    adc_eps = rng.standard_normal(
        size=(K, adc_det.size),
    )

    # Exact finite-K zero mean / unit std per element.
    adc_eps = (
        adc_eps
        - adc_eps.mean(axis=0, keepdims=True)
    )

    adc_eps = (
        adc_eps
        / np.maximum(
            adc_eps.std(
                axis=0,
                ddof=0,
                keepdims=True,
            ),
            1e-6,
        )
    )

    adc_ens = (
        adc_det[None, :]
        + adc_sig[None, :]
        * adc_eps
    )

    # -------------------------------------------------------------------------
    # Compute all requested rows.
    # -------------------------------------------------------------------------
    result_groups = []

    result_groups.append(
        (
            "adcirc_raw",
            deterministic_per_gauge(
                adc_raw,
                obs,
                g_idx,
                n_gauges,
                "adcirc_raw",
            ),
        )
    )

    result_groups.append(
        (
            "spectra_raw",
            deterministic_per_gauge(
                sp_raw,
                obs,
                g_idx,
                n_gauges,
                "spectra_raw",
            ),
        )
    )

    result_groups.append(
        (
            "adcirc_det_clean",
            deterministic_per_gauge(
                adc_det,
                obs,
                g_idx,
                n_gauges,
                "adcirc_det_clean",
            ),
        )
    )

    result_groups.append(
        (
            "spectra_det_clean",
            deterministic_per_gauge(
                sp_det,
                obs,
                g_idx,
                n_gauges,
                "spectra_det_clean",
            ),
        )
    )

    result_groups.append(
        (
            "adcirc_twostage_prob_mean",
            deterministic_per_gauge(
                adc_det,
                obs,
                g_idx,
                n_gauges,
                "adcirc_twostage_prob_mean",
            ),
        )
    )

    result_groups.append(
        (
            "adcirc_twostage_prob_ensemble",
            probabilistic_per_gauge(
                adc_det,
                adc_ens,
                obs,
                g_idx,
                n_gauges,
                "adcirc_twostage_prob_ensemble",
            ),
        )
    )

    result_groups.append(
        (
            "spectra_twostage_prob_mean",
            deterministic_per_gauge(
                sp_det,
                obs,
                g_idx,
                n_gauges,
                "spectra_twostage_prob_mean",
            ),
        )
    )

    result_groups.append(
        (
            "spectra_twostage_prob_ensemble",
            probabilistic_per_gauge(
                sp_det,
                sp_ens,
                obs,
                g_idx,
                n_gauges,
                "spectra_twostage_prob_ensemble",
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Save per-gauge output.
    # -------------------------------------------------------------------------
    all_rows = []

    for _, rows in result_groups:

        rows_meta = attach_gauge_metadata(
            rows,
            gauge_ids,
            gauge_names,
        )

        all_rows.extend(rows_meta)

    fields = [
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

    per_gauge_path = (
        OUT_DIR
        / "matched_correction_per_gauge.csv"
    )

    with open(
        per_gauge_path,
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        w.writeheader()

        for r in all_rows:

            out = {
                key: r.get(key, "")
                for key in fields
            }

            for key in [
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

                value = out[key]

                if (
                    isinstance(value, float)
                    and np.isfinite(value)
                ):
                    out[key] = f"{value:.6f}"
                else:
                    out[key] = ""

            w.writerow(out)

    print(f"\n[save] {per_gauge_path}")

    # -------------------------------------------------------------------------
    # Save and print mean-over-gauge summary.
    # -------------------------------------------------------------------------
    summary_rows = []

    for name, rows in result_groups:

        summary_rows.append(
            {
                "predictor": name,
                "rmse": mean_over_gauges(rows, "rmse"),
                "peak_rmse": mean_over_gauges(rows, "peak_rmse"),
                "willmott_d": mean_over_gauges(rows, "willmott_d"),
                "crps": mean_over_gauges(rows, "crps"),
                "cov50": mean_over_gauges(rows, "cov50"),
                "cov90": mean_over_gauges(rows, "cov90"),
                "sharp50": mean_over_gauges(rows, "sharp50"),
                "sharp90": mean_over_gauges(rows, "sharp90"),
                "pit_mean": mean_over_gauges(rows, "pit_mean"),
                "pit_var": mean_over_gauges(rows, "pit_var"),
                "tau": (
                    adc_tau
                    if name.startswith("adcirc_twostage")
                    else (
                        sp_tau
                        if name.startswith("spectra_twostage")
                        else np.nan
                    )
                ),
            }
        )

    summary_path = (
        OUT_DIR
        / "matched_correction_summary.csv"
    )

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
        "tau",
    ]

    with open(
        summary_path,
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=summary_fields,
        )

        w.writeheader()
        w.writerows(summary_rows)

    print(f"[save] {summary_path}")

    print(
        "\n=== LEAKAGE-FREE ABLATION: "
        "mean over 49 gauges, final NCEP test years ==="
    )

    print(
        f"{'predictor':<37s} "
        f"{'RMSE':>8s} "
        f"{'peak_RMSE':>10s} "
        f"{'Willmott_d':>11s} "
        f"{'CRPS':>8s} "
        f"{'cov90':>7s} "
        f"{'pit_var':>8s}"
    )

    for r in summary_rows:

        def fmt(key, width, nd=4):
            value = r[key]

            if np.isfinite(value):
                return f"{value:>{width}.{nd}f}"

            return f"{'--':>{width}s}"

        print(
            f"{r['predictor']:<37s} "
            f"{fmt('rmse', 8)} "
            f"{fmt('peak_rmse', 10)} "
            f"{fmt('willmott_d', 11)} "
            f"{fmt('crps', 8)} "
            f"{fmt('cov90', 7, 3)} "
            f"{fmt('pit_var', 8)}"
        )

    print("\nTemperature parameters:")
    print(f"  ADCIRC tau  = {adc_tau:.3f}")
    print(f"  SPECTRA tau = {sp_tau:.3f}")

    print(
        "\nInterpretation checks:"
    )

    print(
        "  1) adcirc_det_clean vs spectra_det_clean "
        "isolates SPECTRA approximation cost."
    )

    print(
        "  2) *_det_clean and *_twostage_prob_mean "
        "must be numerically identical by construction."
    )

    print(
        "  3) Only *_twostage_prob_ensemble has CRPS, "
        "coverage, sharpness, and PIT."
    )

    print(
        "  4) Final eval years were not used for fitting, "
        "early stopping, or tau calibration."
    )


if __name__ == "__main__":
    main()
