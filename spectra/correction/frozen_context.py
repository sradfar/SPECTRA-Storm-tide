"""
frozen_context.py
=================

Goal
----
Test whether the deterministic frozen SPECTRA hidden representation contains
observation-discrepancy information that is absent from the deterministic
ADCIRC/SPECTRA output.

This route was adopted after earlier tests showed that stochastic ensemble-member
manipulation does not reliably improve peak RMSE.

No SPECTRA retraining.
No SPECTRA fine-tuning.
No forcing perturbations.
No new ADCIRC runs.
No stochastic member features.
No final-test NOAA labels used for fitting or model selection.

Frozen representation
---------------------
For each NCEP val/test sample:

    ctx = model._encode_to_ctx_sa(batch)

with shape:

    [N, 49 gauges, 12 horizons, 64 hidden features]

This context is deterministic and is extracted BEFORE latent-z injection and
BEFORE random epsilon noise.

Exact final architecture
-------------------------
    d_model=64
    forcing GraphSAGE layers=2
    static GraphSAGE layers=2
    heads=4
    temporal transformer layers=2
    station self-attention layers=1
    d_z=32
    input snapshots=5
    horizons=12
    station query=8-D
    scalar sigma_y
    latent z retained
    prior_mix_prob=0.3

Leakage-free split
------------------
Residual TRAIN = 2006-2010 SPECTRA VAL samples.

    first 85% -> fit probe
    last 15%  -> select PCA dimension, ridge alpha, peak weight,
                 shrinkage, correction cap, and whether a validation-derived
                 gauge enable mask is used

Final EVAL = 2011-2014. It is scored only after all choices are fixed.

Probe
-----
Per gauge, one weighted ridge model across all 12 horizons:

    input = PCA(frozen 64-D context) + 12-D horizon one-hot
    target = NOAA - existing leakage-free corrected SPECTRA point prediction

The existing matched clean SPECTRA prediction remains the anchor:

    y_final = y_matched_clean + correction

Search
------
    PCA dims      : 8, 16, 32, 64
    ridge alpha   : 0.1, 1, 10, 100, 1000
    peak weights  : 1, 3, 5, 10
    shrinkage     : 0.5, 0.75, 1.0
    correction cap: 0.03, 0.05, 0.075, 0.10 m

The selected validation model must not worsen mean RMSE by more than 0.002 m.

Caching
-------
Frozen contexts are expensive enough to cache once:

    residual/frozen_context_cache_train.npy
    residual/frozen_context_cache_eval.npy
    residual/frozen_context_cache_meta.npz

If these files exist and align with the residual dataset, inference is skipped.

Outputs
-------
    residual/frozen_context_search_search.csv
    residual/frozen_context_search_per_gauge.csv
    residual/frozen_context_search_summary.csv
    residual/frozen_context_search_model.npz

Dependency
----------
Keep the corrected file below in the same scripts directory:

    output_mapping.py

frozen-context reuses its already-verified matched baseline and probabilistic metrics.

Run
---
python frozen_context.py
"""

import csv
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import spectra.correction.output_mapping as omap


# =============================================================================
# PATHS
# =============================================================================

DL_DIR = omap.DL_DIR
RESIDUAL_DIR = omap.RESIDUAL_DIR

DATASET_PATH = omap.DATASET_PATH
NCEP_RUN_DIR = DL_DIR / "spectra_ncep"   #
MODEL_CKPT = NCEP_RUN_DIR / "best_model.pt"

CTX_TRAIN_PATH = RESIDUAL_DIR / "frozen_context_cache_train.npy"
CTX_EVAL_PATH = RESIDUAL_DIR / "frozen_context_cache_eval.npy"
CTX_META_PATH = RESIDUAL_DIR / "frozen_context_cache_meta.npz"

OUT_SEARCH = RESIDUAL_DIR / "frozen_context_search_search.csv"
OUT_PER_GAUGE = RESIDUAL_DIR / "frozen_context_search_per_gauge.csv"
OUT_SUMMARY = RESIDUAL_DIR / "frozen_context_search_summary.csv"
OUT_MODEL = RESIDUAL_DIR / "frozen_context_search_model.npz"


# =============================================================================
# MODEL / SPLIT CONFIG
# =============================================================================

INTERNAL_VAL_FRAC = 0.15
PEAK_PERCENTILE = 95.0

BATCH_SIZE_CONTEXT = 128
NUM_WORKERS = 0

PCA_MAX_ROWS = 200000

PCA_DIMS = [8, 16, 32, 64]
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
PEAK_WEIGHTS = [1.0, 3.0, 5.0, 10.0]
SHRINKAGES = [0.50, 0.75, 1.00]
CORRECTION_CAPS_M = [0.030, 0.050, 0.075, 0.100]

MAX_ALLOWED_RMSE_DEGRADATION_M = 0.002
MAX_ALLOWED_GAUGE_RMSE_DEGRADATION_M = 0.002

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

def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# FILE / CSV HELPERS
# =============================================================================

def save_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    print("[save] {}".format(path))


def alignment_report(a, b, label):
    if a.shape != b.shape:
        raise ValueError(
            "{}: shape mismatch {} vs {}".format(
                label,
                a.shape,
                b.shape,
            )
        )

    finite = np.isfinite(a) & np.isfinite(b)

    if finite.sum() == 0:
        raise ValueError(
            "{}: no finite values".format(label)
        )

    diff = np.abs(
        a[finite].astype(np.float64)
        - b[finite].astype(np.float64)
    )

    med = float(np.median(diff))
    p99 = float(np.quantile(diff, 0.99))
    mx = float(np.max(diff))

    print(
        "[align] {:<24s} median={:.3e} p99={:.3e} max={:.3e}".format(
            label,
            med,
            p99,
            mx,
        )
    )

    if p99 > 1e-4:
        raise ValueError(
            "{}: p99 mismatch {:.3e} > 1e-4".format(
                label,
                p99,
            )
        )


# =============================================================================
# MODEL CONSTRUCTION
# =============================================================================

def build_frozen_model():
    """
    Build exact NCEP final architecture and load best_model.pt.
    """

    from spectra.datasets_ncep import (
        load_static_metadata,
        load_static_features,
        H5_PATH,
        STATIC_PATH,
    )

    from spectra.backbone import (
        build_norm_adjacency,
        build_norm_adjacency_dense,
    )

    from spectra.emulator import (
        SpectraHybridProbEmulator,
    )

    meta = load_static_metadata(H5_PATH)
    static = load_static_features(STATIC_PATH)

    n_forc_nodes = meta["n_nodes_roi"]
    n_input_T = meta["n_snapshots"]
    n_horizons = meta["forecast_horizon_h"]
    n_gauges = meta["n_gauges"]

    if n_input_T != 5:
        raise ValueError(
            "Expected final n_input_times=5, got {}".format(
                n_input_T
            )
        )

    if n_horizons != 12:
        raise ValueError(
            "Expected 12 horizons, got {}".format(
                n_horizons
            )
        )

    if n_gauges != 49:
        raise ValueError(
            "Expected 49 gauges, got {}".format(
                n_gauges
            )
        )

    forc_ei = torch.from_numpy(
        meta["edge_index"]
    ).long()

    forc_A = build_norm_adjacency_dense(
        forc_ei,
        n_forc_nodes,
    ).to(DEVICE)

    stat_ei = torch.from_numpy(
        static["edge_index"]
    ).long()

    stat_A = build_norm_adjacency(
        stat_ei,
        len(static["node_lat"]),
    ).to(DEVICE)

    # -------------------------------------------------------------------------
    # Exact 8-D final station query
    # -------------------------------------------------------------------------
    g = meta["gauge"]

    lat_n = (
        g["lat"] - g["lat"].mean()
    ) / (
        np.ptp(g["lat"]) / 2.0 + 1e-6
    )

    lon_n = (
        g["lon"] - g["lon"].mean()
    ) / (
        np.ptp(g["lon"]) / 2.0 + 1e-6
    )

    M2_A = g["M2_amplitude"]

    M2_A_n = (
        M2_A - np.nanmean(M2_A)
    ) / (
        np.nanstd(M2_A) + 1e-6
    )

    depth = static["gauge_depth"]

    logd = np.log1p(
        np.maximum(depth, 0)
    )

    depth_n = (
        logd - logd.mean()
    ) / (
        logd.std() + 1e-6
    )

    shelf50 = static[
        "gauge_shelf50_dist"
    ]

    shelf50_n = (
        shelf50 - np.nanmean(shelf50)
    ) / (
        np.nanstd(shelf50) + 1e-6
    )

    grad = static[
        "gauge_depth_grad"
    ]

    grad_n = (
        grad - grad.mean()
    ) / (
        grad.std() + 1e-6
    )

    station_meta = np.stack(
        [
            lat_n,
            lon_n,
            np.nan_to_num(M2_A_n),
        ],
        axis=1,
    ).astype(np.float32)   # 3-D descriptor [lat, lon, M2 amp]

    if station_meta.shape[1] != 3:
        raise ValueError(
            "Expected final 3-D station query, got {}".format(
                station_meta.shape
            )
        )

    station_meta_t = torch.from_numpy(
        station_meta
    ).to(DEVICE)

    # -------------------------------------------------------------------------
    # Exact 6-D static graph features
    # -------------------------------------------------------------------------
    s_lat = static["node_lat"]
    s_lon = static["node_lon"]
    s_dep = static["node_depth"]
    s_cd = static["node_coast_dist"]
    s_sh = static["node_shelf50_dist"]
    s_gr = static["node_depth_grad"]

    s_lat_n = (
        s_lat - s_lat.mean()
    ) / (
        np.ptp(s_lat) / 2.0 + 1e-6
    )

    s_lon_n = (
        s_lon - s_lon.mean()
    ) / (
        np.ptp(s_lon) / 2.0 + 1e-6
    )

    s_logd = np.log1p(
        np.maximum(s_dep, 0)
    )

    s_logd_n = (
        s_logd - s_logd.mean()
    ) / (
        s_logd.std() + 1e-6
    )

    s_cd_n = (
        s_cd - s_cd.mean()
    ) / (
        s_cd.std() + 1e-6
    )

    s_sh_imp = np.where(
        np.isnan(s_sh),
        np.nanmean(s_sh),
        s_sh,
    )

    s_sh_n = (
        s_sh_imp - s_sh_imp.mean()
    ) / (
        s_sh_imp.std() + 1e-6
    )

    s_gr_n = (
        s_gr - s_gr.mean()
    ) / (
        s_gr.std() + 1e-6
    )

    static_feat = np.stack(
        [
            s_lat_n,
            s_lon_n,
            s_logd_n,
            s_cd_n,
            s_sh_n,
            s_gr_n,
        ],
        axis=1,
    ).astype(np.float32)

    static_feat_t = torch.from_numpy(
        static_feat
    ).to(DEVICE)

    # -------------------------------------------------------------------------
    # Exact final constructor
    # -------------------------------------------------------------------------
    model = SpectraHybridProbEmulator(
        d_forc_in=5,
        d_stat_in=6,
        d_station=3,
        d_model=64,
        n_sage_layers_f=2,
        n_sage_layers_s=2,
        n_heads=4,
        n_trf_layers=1,
        n_stat_attn=1,
        d_z=32,
        n_input_times=5,
        n_horizons=12,
        n_gauges=49,
        dropout=0.05,
        prior_mix_prob=0.3,
        use_tide_reattach=True,
        use_static_encoder=True,
        use_latent_z=True,
        use_heteroscedastic=False,
    ).to(DEVICE)

    model.set_static(
        forc_A,
        stat_A,
        station_meta_t,
        static_feat_t,
    )

    if not MODEL_CKPT.exists():
        raise FileNotFoundError(
            MODEL_CKPT
        )

    ckpt = torch.load(
        MODEL_CKPT,
        map_location=DEVICE,
    )

    if isinstance(ckpt, dict) and "state" in ckpt:
        state = ckpt["state"]
    else:
        state = ckpt

    model.load_state_dict(
        state,
        strict=True,
    )

    for p in model.parameters():
        p.requires_grad_(False)

    model.eval()

    n_trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if n_trainable != 0:
        raise RuntimeError(
            "Frozen SPECTRA still has {} trainable parameters".format(
                n_trainable
            )
        )

    epoch = (
        ckpt.get("epoch", "?")
        if isinstance(ckpt, dict)
        else "?"
    )

    val_rmse = (
        ckpt.get("val_rmse", np.nan)
        if isinstance(ckpt, dict)
        else np.nan
    )

    print(
        "[model] loaded epoch={} val_rmse={}".format(
            epoch,
            val_rmse,
        )
    )

    print(
        "[model] trainable SPECTRA parameters = 0"
    )

    return model, meta


# =============================================================================
# FROZEN CONTEXT EXTRACTION AND CACHE
# =============================================================================

def extract_one_context_split(
    model,
    meta,
    split_name,
    out_path,
):
    from spectra.datasets_ncep import (
        SpectraHybridDataset,
    )

    ds = SpectraHybridDataset(
        split_name,
        node_lat=meta["node_lat"],
        node_lon=meta["node_lon"],
    )

    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE_CONTEXT,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    n = len(ds)

    ctx_mm = np.lib.format.open_memmap(
        str(out_path),
        mode="w+",
        dtype=np.float32,
        shape=(n, 49, 12, 64),
    )

    O = np.empty(
        (n, 49, 12),
        dtype=np.float32,
    )

    T = np.empty(
        (n, 49, 12),
        dtype=np.float32,
    )

    S = np.empty(
        n,
        dtype=np.int32,
    )

    pos = 0

    print(
        "[context] extracting {} N={} ...".format(
            split_name,
            n,
        )
    )

    with torch.no_grad():

        for batch_id, batch in enumerate(loader):

            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(
                        DEVICE,
                        non_blocking=True,
                    )

            ctx = model._encode_to_ctx_sa(
                batch
            )

            ctx_np = ctx.cpu().numpy().astype(
                np.float32
            )

            bs = ctx_np.shape[0]

            sl = slice(
                pos,
                pos + bs,
            )

            ctx_mm[sl] = ctx_np

            O[sl] = (
                batch["target_storm"]
                .transpose(1, 2)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            T[sl] = (
                batch["tide_at_gauges"]
                .transpose(1, 2)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            season = batch["season"]

            if isinstance(season, torch.Tensor):
                season = season.cpu().numpy()

            S[sl] = np.asarray(
                season,
                dtype=np.int32,
            )

            pos += bs

            if (
                batch_id % 10 == 0
                or pos == n
            ):
                print(
                    "  {}: {}/{}".format(
                        split_name,
                        pos,
                        n,
                    )
                )

    ctx_mm.flush()

    if pos != n:
        raise RuntimeError(
            "{}: wrote {} contexts, expected {}".format(
                split_name,
                pos,
                n,
            )
        )

    del ctx_mm

    return O, T, S


def ensure_context_cache(ds_residual):
    have_cache = (
        CTX_TRAIN_PATH.exists()
        and CTX_EVAL_PATH.exists()
        and CTX_META_PATH.exists()
    )

    if have_cache:
        print(
            "[context cache] existing cache found"
        )

        meta_cache = np.load(
            CTX_META_PATH,
            allow_pickle=True,
        )

        train_ctx = np.load(
            CTX_TRAIN_PATH,
            mmap_mode="r",
        )

        eval_ctx = np.load(
            CTX_EVAL_PATH,
            mmap_mode="r",
        )

        expected_train = (
            ds_residual["train_eta_adcirc"].shape
            + (64,)
        )

        expected_eval = (
            ds_residual["eval_eta_adcirc"].shape
            + (64,)
        )

        if train_ctx.shape != expected_train:
            raise ValueError(
                "TRAIN context cache shape {} != {}".format(
                    train_ctx.shape,
                    expected_train,
                )
            )

        if eval_ctx.shape != expected_eval:
            raise ValueError(
                "EVAL context cache shape {} != {}".format(
                    eval_ctx.shape,
                    expected_eval,
                )
            )

        alignment_report(
            meta_cache["train_O"],
            ds_residual["train_eta_adcirc"],
            "cached TRAIN ADCIRC",
        )

        alignment_report(
            meta_cache["train_T"],
            ds_residual["train_tide"],
            "cached TRAIN tide",
        )

        alignment_report(
            meta_cache["eval_O"],
            ds_residual["eval_eta_adcirc"],
            "cached EVAL ADCIRC",
        )

        alignment_report(
            meta_cache["eval_T"],
            ds_residual["eval_tide"],
            "cached EVAL tide",
        )

        return train_ctx, eval_ctx

    print(
        "[context cache] cache missing; running frozen final inference once"
    )

    model, meta = build_frozen_model()

    train_O, train_T, train_S = extract_one_context_split(
        model,
        meta,
        "val",
        CTX_TRAIN_PATH,
    )

    eval_O, eval_T, eval_S = extract_one_context_split(
        model,
        meta,
        "test",
        CTX_EVAL_PATH,
    )

    alignment_report(
        train_O,
        ds_residual["train_eta_adcirc"],
        "new TRAIN ADCIRC",
    )

    alignment_report(
        train_T,
        ds_residual["train_tide"],
        "new TRAIN tide",
    )

    alignment_report(
        eval_O,
        ds_residual["eval_eta_adcirc"],
        "new EVAL ADCIRC",
    )

    alignment_report(
        eval_T,
        ds_residual["eval_tide"],
        "new EVAL tide",
    )

    np.savez_compressed(
        CTX_META_PATH,
        train_O=train_O,
        train_T=train_T,
        train_S=train_S,
        eval_O=eval_O,
        eval_T=eval_T,
        eval_S=eval_S,
    )

    print(
        "[save] {}".format(
            CTX_META_PATH
        )
    )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_ctx = np.load(
        CTX_TRAIN_PATH,
        mmap_mode="r",
    )

    eval_ctx = np.load(
        CTX_EVAL_PATH,
        mmap_mode="r",
    )

    return train_ctx, eval_ctx


# =============================================================================
# PCA
# =============================================================================

def fit_pca(
    ctx,
    valid_mask,
    sample_indices,
    max_rows=PCA_MAX_ROWS,
    seed=SEED,
):
    """
    Fit PCA only from specified sample indices.

    Uses at most max_rows valid hidden vectors and eigendecomposition of the
    64x64 covariance matrix.
    """
    valid_sub = valid_mask[
        sample_indices
    ]

    flat_valid_idx = np.flatnonzero(
        valid_sub.reshape(-1)
    )

    if flat_valid_idx.size == 0:
        raise ValueError(
            "PCA fit has no valid rows"
        )

    rng = np.random.RandomState(
        seed
    )

    if flat_valid_idx.size > max_rows:
        chosen = rng.choice(
            flat_valid_idx,
            size=max_rows,
            replace=False,
        )
    else:
        chosen = flat_valid_idx

    n_samples = len(
        sample_indices
    )

    G = valid_sub.shape[1]
    H = valid_sub.shape[2]

    local_s, g_idx, h_idx = np.unravel_index(
        chosen,
        (n_samples, G, H),
    )

    global_s = sample_indices[
        local_s
    ]

    X = np.asarray(
        ctx[
            global_s,
            g_idx,
            h_idx,
            :,
        ],
        dtype=np.float64,
    )

    mean = X.mean(
        axis=0
    )

    Xc = X - mean

    cov = (
        Xc.T @ Xc
    ) / max(
        Xc.shape[0] - 1,
        1,
    )

    eigvals, eigvecs = np.linalg.eigh(
        cov
    )

    order = np.argsort(
        eigvals
    )[::-1]

    eigvals = eigvals[
        order
    ]

    components = eigvecs[
        :,
        order
    ].T

    explained = eigvals / max(
        eigvals.sum(),
        1e-12,
    )

    print(
        "[PCA] fit rows={} top cumulative variance: d8={:.3f} d16={:.3f} d32={:.3f} d64={:.3f}".format(
            X.shape[0],
            explained[:8].sum(),
            explained[:16].sum(),
            explained[:32].sum(),
            explained[:64].sum(),
        )
    )

    return (
        mean.astype(np.float32),
        components.astype(np.float32),
        explained.astype(np.float32),
    )


def project_context(
    ctx_4d,
    pca_mean,
    pca_components,
    d,
):
    """
    ctx_4d: [N,H,64]
    return: [N,H,d]
    """
    centered = (
        np.asarray(
            ctx_4d,
            dtype=np.float32,
        )
        - pca_mean[
            None,
            None,
            :,
        ]
    )

    scores = np.matmul(
        centered,
        pca_components[
            :d
        ].T,
    )

    return scores.astype(
        np.float32
    )


# =============================================================================
# RIDGE PROBE
# =============================================================================

def build_design(
    scores,
    valid,
    ctx_mean=None,
    ctx_std=None,
):
    """
    scores: [N,H,d]
    valid : [N,H]

    Design = standardized PCA scores + horizon one-hot.
    No intercept.
    """
    N, H, d = scores.shape

    flat_scores = scores.reshape(
        -1,
        d,
    )

    flat_valid = valid.reshape(
        -1
    )

    h_idx = np.broadcast_to(
        np.arange(
            H,
            dtype=np.int64,
        )[None, :],
        (N, H),
    ).reshape(-1)

    Z = flat_scores[
        flat_valid
    ].astype(np.float64)

    h = h_idx[
        flat_valid
    ]

    if ctx_mean is None:
        ctx_mean = Z.mean(
            axis=0
        )

    if ctx_std is None:
        ctx_std = Z.std(
            axis=0,
            ddof=0,
        )

        ctx_std = np.where(
            ctx_std < 1e-6,
            1.0,
            ctx_std,
        )

    Z = (
        Z - ctx_mean
    ) / ctx_std

    onehot = np.eye(
        H,
        dtype=np.float64,
    )[
        h
    ]

    X = np.concatenate(
        [
            Z,
            onehot,
        ],
        axis=1,
    )

    return (
        X,
        flat_valid,
        ctx_mean.astype(np.float32),
        ctx_std.astype(np.float32),
    )


def solve_weighted_ridge(
    X,
    y,
    weights,
    alpha,
):
    sw = np.sqrt(
        weights.astype(np.float64)
    )

    Xw = (
        X * sw[:, None]
    )

    yw = (
        y.astype(np.float64)
        * sw
    )

    A = Xw.T @ Xw
    b = Xw.T @ yw

    A.flat[
        :: A.shape[0] + 1
    ] += float(
        alpha
    )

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

    return coef.astype(
        np.float32
    )


def fit_predict_all_gauges(
    ctx_fit,
    ctx_pred,
    ds,
    fit_split,
    pred_split,
    fit_indices,
    pred_indices,
    clean_fit,
    pca_mean,
    pca_components,
    d,
    alpha,
    peak_weight,
):
    """
    Fit one probe per gauge and predict raw residual corrections for pred_indices.
    """
    G = clean_fit.shape[1]
    H = clean_fit.shape[2]

    pred_shape = (
        len(pred_indices),
        G,
        H,
    )

    raw_pred = np.zeros(
        pred_shape,
        dtype=np.float32,
    )

    coef_all = np.zeros(
        (G, d + H),
        dtype=np.float32,
    )

    ctx_mean_all = np.zeros(
        (G, d),
        dtype=np.float32,
    )

    ctx_std_all = np.ones(
        (G, d),
        dtype=np.float32,
    )

    for g in range(G):

        fit_valid = ds[
            "{}_valid_mask".format(
                fit_split
            )
        ][
            fit_indices,
            g,
            :,
        ]

        pred_valid = ds[
            "{}_valid_mask".format(
                pred_split
            )
        ][
            pred_indices,
            g,
            :,
        ]

        if fit_valid.sum() == 0:
            continue

        fit_scores = project_context(
            ctx_fit[
                fit_indices,
                g,
                :,
                :,
            ],
            pca_mean,
            pca_components,
            d,
        )

        pred_scores = project_context(
            ctx_pred[
                pred_indices,
                g,
                :,
                :,
            ],
            pca_mean,
            pca_components,
            d,
        )

        (
            X_fit,
            fit_flat_valid,
            ctx_mean_g,
            ctx_std_g,
        ) = build_design(
            fit_scores,
            fit_valid,
        )

        (
            X_pred,
            pred_flat_valid,
            _,
            _,
        ) = build_design(
            pred_scores,
            pred_valid,
            ctx_mean=ctx_mean_g,
            ctx_std=ctx_std_g,
        )

        obs_fit = ds[
            "{}_obs_wl_msl".format(
                fit_split
            )
        ][
            fit_indices,
            g,
            :,
        ].astype(np.float64)

        base_fit = clean_fit[
            fit_indices,
            g,
            :,
        ].astype(np.float64)

        residual_fit = (
            obs_fit - base_fit
        ).reshape(-1)[
            fit_flat_valid
        ]

        obs_fit_flat = obs_fit.reshape(
            -1
        )[
            fit_flat_valid
        ]

        peak_thr = float(
            np.percentile(
                np.abs(
                    obs_fit_flat
                ),
                PEAK_PERCENTILE,
            )
        )

        weights = (
            1.0
            + float(
                peak_weight
            )
            * (
                np.abs(
                    obs_fit_flat
                )
                >= peak_thr
            ).astype(np.float64)
        )

        coef = solve_weighted_ridge(
            X_fit,
            residual_fit,
            weights,
            alpha,
        )

        pred_flat = np.zeros(
            pred_valid.size,
            dtype=np.float32,
        )

        pred_flat[
            pred_flat_valid
        ] = (
            X_pred
            @ coef.astype(np.float64)
        ).astype(np.float32)

        raw_pred[
            :,
            g,
            :,
        ] = pred_flat.reshape(
            pred_valid.shape
        )

        coef_all[
            g
        ] = coef

        ctx_mean_all[
            g
        ] = ctx_mean_g

        ctx_std_all[
            g
        ] = ctx_std_g

    model_state = {
        "coef": coef_all,
        "ctx_mean": ctx_mean_all,
        "ctx_std": ctx_std_all,
    }

    return (
        raw_pred,
        model_state,
    )


# =============================================================================
# METRICS / CORRECTION APPLICATION
# =============================================================================

def score_cube(
    pred_cube,
    ds,
    split,
    sample_indices,
    n_gauges,
):
    obs = ds[
        "{}_obs_wl_msl".format(
            split
        )
    ][
        sample_indices
    ].astype(np.float64)

    valid = ds[
        "{}_valid_mask".format(
            split
        )
    ][
        sample_indices
    ]

    g_idx = ds[
        "{}_gauge_idx".format(
            split
        )
    ][
        sample_indices
    ].astype(np.int64)

    return omap.mean_over_gauges_point(
        pred_cube[
            valid
        ],
        obs[
            valid
        ],
        g_idx[
            valid
        ],
        n_gauges,
    )


def apply_raw_correction(
    base_cube,
    raw_cube,
    shrink,
    cap_m,
    gauge_mask=None,
):
    corr = (
        float(
            shrink
        )
        * np.clip(
            raw_cube.astype(np.float64),
            -float(
                cap_m
            ),
            float(
                cap_m
            ),
        )
    )

    if gauge_mask is not None:
        corr = (
            corr
            * gauge_mask[
                None,
                :,
                None,
            ].astype(np.float64)
        )

    return (
        base_cube.astype(np.float64)
        + corr,
        corr,
    )


def per_gauge_point_scores(
    pred_cube,
    base_cube,
    ds,
    split,
    sample_indices,
    n_gauges,
):
    rows = []

    for g in range(
        n_gauges
    ):

        valid = ds[
            "{}_valid_mask".format(
                split
            )
        ][
            sample_indices,
            g,
            :,
        ]

        obs = ds[
            "{}_obs_wl_msl".format(
                split
            )
        ][
            sample_indices,
            g,
            :,
        ].astype(np.float64)

        pred = pred_cube[
            :,
            g,
            :,
        ].astype(np.float64)

        base = base_cube[
            :,
            g,
            :,
        ].astype(np.float64)

        if valid.sum() == 0:
            rows.append(
                {
                    "g": g,
                    "base_rmse": np.nan,
                    "base_peak_rmse": np.nan,
                    "refined_rmse": np.nan,
                    "refined_peak_rmse": np.nan,
                    "peak_improvement": np.nan,
                }
            )
            continue

        o = obs[
            valid
        ]

        p = pred[
            valid
        ]

        b = base[
            valid
        ]

        base_rmse = omap.rmse(
            b,
            o,
        )

        base_peak = omap.peak_rmse(
            b,
            o,
        )

        refined_rmse = omap.rmse(
            p,
            o,
        )

        refined_peak = omap.peak_rmse(
            p,
            o,
        )

        rows.append(
            {
                "g": g,
                "base_rmse": base_rmse,
                "base_peak_rmse": base_peak,
                "refined_rmse": refined_rmse,
                "refined_peak_rmse": refined_peak,
                "peak_improvement": (
                    base_peak
                    - refined_peak
                ),
            }
        )

    return rows


# =============================================================================
# HYPERPARAMETER SEARCH
# =============================================================================

def run_validation_search(
    ctx_train,
    ds,
    clean_train,
    n_gauges,
):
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

    print(
        "\n[frozen-context split]"
    )

    print(
        "  residual TRAIN total = {:,}".format(
            n_train
        )
    )

    print(
        "  probe fit           = {:,}".format(
            n_fit
        )
    )

    print(
        "  internal validation = {:,}".format(
            n_val
        )
    )

    baseline_val = score_cube(
        clean_train[
            val_idx
        ],
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    print(
        "\n[frozen-context validation baseline]"
    )

    print(
        "  RMSE      = {:.4f}".format(
            baseline_val["rmse"]
        )
    )

    print(
        "  peak_RMSE = {:.4f}".format(
            baseline_val["peak_rmse"]
        )
    )

    pca_mean, pca_components, explained = fit_pca(
        ctx_train,
        ds["train_valid_mask"],
        fit_idx,
    )

    rows = []

    best = {
        "pca_dim": 0,
        "alpha": 0.0,
        "peak_weight": 0.0,
        "shrink": 0.0,
        "cap_m": 0.0,
        "val_rmse": baseline_val["rmse"],
        "val_peak_rmse": baseline_val["peak_rmse"],
        "val_base_rmse": baseline_val["rmse"],
        "val_base_peak_rmse": baseline_val["peak_rmse"],
    }

    for d in PCA_DIMS:

        print(
            "\n[frozen-context search] PCA d={}".format(
                d
            )
        )

        for peak_weight in PEAK_WEIGHTS:

            for alpha in RIDGE_ALPHAS:

                raw_val, _ = fit_predict_all_gauges(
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
                    d,
                    alpha,
                    peak_weight,
                )

                for shrink in SHRINKAGES:

                    for cap_m in CORRECTION_CAPS_M:

                        pred_val, _ = apply_raw_correction(
                            clean_train[
                                val_idx
                            ],
                            raw_val,
                            shrink,
                            cap_m,
                        )

                        score = score_cube(
                            pred_val,
                            ds,
                            "train",
                            val_idx,
                            n_gauges,
                        )

                        row = {
                            "pca_dim": d,
                            "alpha": alpha,
                            "peak_weight": peak_weight,
                            "shrink": shrink,
                            "cap_m": cap_m,
                            "val_rmse": score["rmse"],
                            "val_peak_rmse": score["peak_rmse"],
                            "val_base_rmse": baseline_val["rmse"],
                            "val_base_peak_rmse": baseline_val["peak_rmse"],
                        }

                        rows.append(
                            row
                        )

                        eligible = (
                            score["rmse"]
                            <= (
                                baseline_val["rmse"]
                                + MAX_ALLOWED_RMSE_DEGRADATION_M
                            )
                        )

                        best_eligible = (
                            best["val_rmse"]
                            <= (
                                baseline_val["rmse"]
                                + MAX_ALLOWED_RMSE_DEGRADATION_M
                            )
                        )

                        key = (
                            score["peak_rmse"],
                            score["rmse"],
                        )

                        best_key = (
                            best["val_peak_rmse"],
                            best["val_rmse"],
                        )

                        if (
                            eligible
                            and (
                                (not best_eligible)
                                or key < best_key
                            )
                        ):
                            best = row.copy()

                print(
                    "  d={} peak_w={:.1f} alpha={:.1f} done".format(
                        d,
                        peak_weight,
                        alpha,
                    )
                )

    print(
        "\n[frozen-context SELECTED global hyperparameters]"
    )

    for key in [
        "pca_dim",
        "alpha",
        "peak_weight",
        "shrink",
        "cap_m",
        "val_rmse",
        "val_peak_rmse",
        "val_base_rmse",
        "val_base_peak_rmse",
    ]:
        print(
            "  {:<22s} = {}".format(
                key,
                best[key],
            )
        )

    return (
        best,
        rows,
        fit_idx,
        val_idx,
        pca_mean,
        pca_components,
        explained,
        baseline_val,
    )


# =============================================================================
# VALIDATION MASK DECISION
# =============================================================================

def choose_gauge_mask(
    ctx_train,
    ds,
    clean_train,
    fit_idx,
    val_idx,
    pca_mean,
    pca_components,
    best,
    n_gauges,
):
    raw_val, _ = fit_predict_all_gauges(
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
        int(best["pca_dim"]),
        float(best["alpha"]),
        float(best["peak_weight"]),
    )

    pred_all, _ = apply_raw_correction(
        clean_train[
            val_idx
        ],
        raw_val,
        float(best["shrink"]),
        float(best["cap_m"]),
    )

    gauge_rows = per_gauge_point_scores(
        pred_all,
        clean_train[
            val_idx
        ],
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    mask = np.zeros(
        n_gauges,
        dtype=bool,
    )

    for row in gauge_rows:

        g = int(
            row["g"]
        )

        if not np.isfinite(
            row["peak_improvement"]
        ):
            continue

        peak_better = (
            row["peak_improvement"] > 0.0
        )

        rmse_ok = (
            row["refined_rmse"]
            <= (
                row["base_rmse"]
                + MAX_ALLOWED_GAUGE_RMSE_DEGRADATION_M
            )
        )

        mask[
            g
        ] = (
            peak_better
            and rmse_ok
        )

    pred_masked, _ = apply_raw_correction(
        clean_train[
            val_idx
        ],
        raw_val,
        float(best["shrink"]),
        float(best["cap_m"]),
        gauge_mask=mask,
    )

    score_all = score_cube(
        pred_all,
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    score_masked = score_cube(
        pred_masked,
        ds,
        "train",
        val_idx,
        n_gauges,
    )

    use_mask = False

    masked_eligible = (
        score_masked["rmse"]
        <= (
            best["val_base_rmse"]
            + MAX_ALLOWED_RMSE_DEGRADATION_M
        )
    )

    all_eligible = (
        score_all["rmse"]
        <= (
            best["val_base_rmse"]
            + MAX_ALLOWED_RMSE_DEGRADATION_M
        )
    )

    if masked_eligible:

        if not all_eligible:
            use_mask = True

        else:
            masked_key = (
                score_masked["peak_rmse"],
                score_masked["rmse"],
            )

            all_key = (
                score_all["peak_rmse"],
                score_all["rmse"],
            )

            use_mask = (
                masked_key < all_key
            )

    final_mask = (
        mask
        if use_mask
        else np.ones(
            n_gauges,
            dtype=bool,
        )
    )

    print(
        "\n[frozen-context gauge-mask decision]"
    )

    print(
        "  validation-positive gauges = {}/{}".format(
            int(mask.sum()),
            n_gauges,
        )
    )

    print(
        "  all-gauge val peak_RMSE    = {:.4f}".format(
            score_all["peak_rmse"]
        )
    )

    print(
        "  masked val peak_RMSE       = {:.4f}".format(
            score_masked["peak_rmse"]
        )
    )

    print(
        "  selected mask mode         = {}".format(
            "validation-positive"
            if use_mask
            else "all-gauges"
        )
    )

    return (
        final_mask,
        use_mask,
        gauge_rows,
        score_all,
        score_masked,
    )


# =============================================================================
# FINAL MODEL REFIT / EVAL
# =============================================================================

def fit_final_probe_and_predict(
    ctx_train,
    ctx_eval,
    ds,
    clean_train,
    best,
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

    pca_mean, pca_components, explained = fit_pca(
        ctx_train,
        ds["train_valid_mask"],
        all_train_idx,
        seed=SEED + 1,
    )

    raw_eval, probe_state = fit_predict_all_gauges(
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
        int(best["pca_dim"]),
        float(best["alpha"]),
        float(best["peak_weight"]),
    )

    state = {
        "pca_mean": pca_mean,
        "pca_components": pca_components,
        "explained": explained,
        "coef": probe_state["coef"],
        "ctx_mean": probe_state["ctx_mean"],
        "ctx_std": probe_state["ctx_std"],
    }

    return raw_eval, state


# =============================================================================
# MAIN
# =============================================================================

def main():
    set_seed(
        SEED
    )

    print(
        "[device] {}".format(
            DEVICE
        )
    )

    print(
        "[rule] no SPECTRA parameter will be trained; frozen-context reads deterministic frozen context only"
    )

    required = [
        DATASET_PATH,
        MODEL_CKPT,
        omap.MEAN_CKPT,
        omap.SIGMA_CKPT,
        omap.TAU_PATH,
        omap.TEST_SAMPLES_PATH,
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

    clean_train, _ = omap.predict_existing_matched_spectra(
        ds,
        "train",
        gauge_ids,
    )

    clean_eval, delta_sigma_eval = omap.predict_existing_matched_spectra(
        ds,
        "eval",
        gauge_ids,
    )

    # -------------------------------------------------------------------------
    # Frozen final contexts
    # -------------------------------------------------------------------------
    print(
        "\n[frozen final context]"
    )

    ctx_train, ctx_eval = ensure_context_cache(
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
    # Validation search
    # -------------------------------------------------------------------------
    (
        best,
        search_rows,
        fit_idx,
        val_idx,
        pca_mean_search,
        pca_components_search,
        explained_search,
        baseline_val,
    ) = run_validation_search(
        ctx_train,
        ds,
        clean_train,
        n_gauges,
    )

    save_csv(
        OUT_SEARCH,
        search_rows,
        list(
            search_rows[
                0
            ].keys()
        ),
    )

    # -------------------------------------------------------------------------
    # Decide whether validation-positive per-gauge mask is useful
    # -------------------------------------------------------------------------
    (
        gauge_mask,
        use_mask,
        val_gauge_rows,
        val_score_all,
        val_score_masked,
    ) = choose_gauge_mask(
        ctx_train,
        ds,
        clean_train,
        fit_idx,
        val_idx,
        pca_mean_search,
        pca_components_search,
        best,
        n_gauges,
    )

    # -------------------------------------------------------------------------
    # Refit PCA + probe on all residual TRAIN and predict untouched EVAL
    # -------------------------------------------------------------------------
    print(
        "\n[frozen-context final refit on all 2006-2010 residual TRAIN]"
    )

    raw_eval, final_state = fit_final_probe_and_predict(
        ctx_train,
        ctx_eval,
        ds,
        clean_train,
        best,
    )

    refined_eval, correction_eval = apply_raw_correction(
        clean_eval,
        raw_eval,
        float(best["shrink"]),
        float(best["cap_m"]),
        gauge_mask=gauge_mask,
    )

    all_eval_idx = np.arange(
        clean_eval.shape[
            0
        ],
        dtype=np.int64,
    )

    base_point_score = score_cube(
        clean_eval,
        ds,
        "eval",
        all_eval_idx,
        n_gauges,
    )

    refined_point_score = score_cube(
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
        "{:<40s} {:>8s} {:>10s} {:>11s}".format(
            "model",
            "RMSE",
            "peak_RMSE",
            "Willmott_d",
        )
    )

    print(
        "{:<40s} {:>8.4f} {:>10.4f} {:>11.4f}".format(
            "spectra_det_clean",
            base_point_score["rmse"],
            base_point_score["peak_rmse"],
            base_point_score["willmott_d"],
        )
    )

    print(
        "{:<40s} {:>8.4f} {:>10.4f} {:>11.4f}".format(
            "frozen_context_search",
            refined_point_score["rmse"],
            refined_point_score["peak_rmse"],
            refined_point_score["willmott_d"],
        )
    )

    # -------------------------------------------------------------------------
    # Exact matched probabilistic ensemble + same deterministic context correction
    # -------------------------------------------------------------------------
    test_samples = np.load(
        omap.TEST_SAMPLES_PATH,
        allow_pickle=True,
    )[
        "P_samples"
    ].astype(np.float32)

    base_ensemble = omap.reconstruct_matched_spectra_ensemble(
        test_samples,
        ds,
        clean_eval,
        delta_sigma_eval,
    )

    valid_flat = ds[
        "eval_valid_mask"
    ].reshape(-1)

    correction_valid = correction_eval.reshape(
        -1
    )[
        valid_flat
    ].astype(np.float64)

    refined_ensemble = (
        base_ensemble
        + correction_valid[
            None,
            :,
        ]
    )

    obs_matched = ds[
        "eval_obs_wl_msl"
    ].reshape(-1)[
        valid_flat
    ].astype(np.float64)

    g_matched = ds[
        "eval_gauge_idx"
    ].reshape(-1)[
        valid_flat
    ].astype(np.int64)

    base_point_matched = clean_eval.reshape(-1)[
        valid_flat
    ].astype(np.float64)

    refined_point_matched = refined_eval.reshape(-1)[
        valid_flat
    ].astype(np.float64)

    base_rows = omap.per_gauge_full_metrics(
        base_point_matched,
        base_ensemble,
        obs_matched,
        g_matched,
        n_gauges,
    )

    refined_rows = omap.per_gauge_full_metrics(
        refined_point_matched,
        refined_ensemble,
        obs_matched,
        g_matched,
        n_gauges,
    )

    base_summary = {
        "predictor": "spectra_twostage_prob_baseline",
        "rmse": omap.mean_metric(
            base_rows,
            "rmse",
        ),
        "peak_rmse": omap.mean_metric(
            base_rows,
            "peak_rmse",
        ),
        "willmott_d": omap.mean_metric(
            base_rows,
            "willmott_d",
        ),
        "crps": omap.mean_metric(
            base_rows,
            "crps",
        ),
        "cov50": omap.mean_metric(
            base_rows,
            "cov50",
        ),
        "cov90": omap.mean_metric(
            base_rows,
            "cov90",
        ),
        "sharp50": omap.mean_metric(
            base_rows,
            "sharp50",
        ),
        "sharp90": omap.mean_metric(
            base_rows,
            "sharp90",
        ),
        "pit_mean": omap.mean_metric(
            base_rows,
            "pit_mean",
        ),
        "pit_var": omap.mean_metric(
            base_rows,
            "pit_var",
        ),
    }

    refined_summary = {
        "predictor": "frozen_context_search_ensemble",
        "rmse": omap.mean_metric(
            refined_rows,
            "rmse",
        ),
        "peak_rmse": omap.mean_metric(
            refined_rows,
            "peak_rmse",
        ),
        "willmott_d": omap.mean_metric(
            refined_rows,
            "willmott_d",
        ),
        "crps": omap.mean_metric(
            refined_rows,
            "crps",
        ),
        "cov50": omap.mean_metric(
            refined_rows,
            "cov50",
        ),
        "cov90": omap.mean_metric(
            refined_rows,
            "cov90",
        ),
        "sharp50": omap.mean_metric(
            refined_rows,
            "sharp50",
        ),
        "sharp90": omap.mean_metric(
            refined_rows,
            "sharp90",
        ),
        "pit_mean": omap.mean_metric(
            refined_rows,
            "pit_mean",
        ),
        "pit_var": omap.mean_metric(
            refined_rows,
            "pit_var",
        ),
    }

    omap.assert_baseline_matches_matched(
        base_summary
    )

    print(
        "\n=== FINAL PROBABILISTIC RESULTS ==="
    )

    print(
        "{:<42s} {:>8s} {:>10s} {:>8s} {:>7s} {:>8s}".format(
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
            "{:<42s} {:>8.4f} {:>10.4f} {:>8.4f} {:>7.3f} {:>8.4f}".format(
                summary["predictor"],
                summary["rmse"],
                summary["peak_rmse"],
                summary["crps"],
                summary["cov90"],
                summary["pit_var"],
            )
        )

    adcirc_target = omap.read_matched_row(
        "adcirc_twostage_prob_ensemble"
    )

    if adcirc_target is not None:

        print(
            "\n=== ADCIRC PROBABILISTIC BENCHMARK ==="
        )

        print(
            "peak_RMSE={:.4f}  RMSE={:.4f}  CRPS={:.4f}".format(
                adcirc_target["peak_rmse"],
                adcirc_target["rmse"],
                adcirc_target["crps"],
            )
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
                "SUCCESS: frozen-context SPECTRA beats the ADCIRC benchmark by {:.4f} m in mean peak RMSE.".format(
                    -gap
                )
            )
        else:
            print(
                "NOT YET: frozen-context SPECTRA remains {:.4f} m above the ADCIRC benchmark in mean peak RMSE.".format(
                    gap
                )
            )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------
    active = (
        np.abs(
            correction_eval
        )
        > 0
    )

    if active.any():
        mean_active = float(
            np.mean(
                np.abs(
                    correction_eval[
                        active
                    ]
                )
            )
        )
    else:
        mean_active = 0.0

    print(
        "\n=== FROZEN-CONTEXT DIAGNOSTICS ==="
    )

    print(
        "selected PCA dim          = {}".format(
            int(
                best[
                    "pca_dim"
                ]
            )
        )
    )

    print(
        "selected alpha            = {}".format(
            best[
                "alpha"
            ]
        )
    )

    print(
        "selected peak weight      = {}".format(
            best[
                "peak_weight"
            ]
        )
    )

    print(
        "selected shrink           = {}".format(
            best[
                "shrink"
            ]
        )
    )

    print(
        "selected cap              = {:.3f} m".format(
            best[
                "cap_m"
            ]
        )
    )

    print(
        "gauge mask mode           = {}".format(
            "validation-positive"
            if use_mask
            else "all-gauges"
        )
    )

    print(
        "enabled gauges            = {}/{}".format(
            int(
                gauge_mask.sum()
            ),
            n_gauges,
        )
    )

    print(
        "active corrected elements = {:.2f}%".format(
            100.0
            * active.mean()
        )
    )

    print(
        "mean |correction| active  = {:.4f} m".format(
            mean_active
        )
    )

    print(
        "max |correction|          = {:.4f} m".format(
            np.max(
                np.abs(
                    correction_eval
                )
            )
        )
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
        gauge_mask=gauge_mask.astype(
            np.uint8
        ),
        pca_dim=np.array(
            [
                int(
                    best[
                        "pca_dim"
                    ]
                )
            ],
            dtype=np.int16,
        ),
        alpha=np.array(
            [
                float(
                    best[
                        "alpha"
                    ]
                )
            ],
            dtype=np.float32,
        ),
        peak_weight=np.array(
            [
                float(
                    best[
                        "peak_weight"
                    ]
                )
            ],
            dtype=np.float32,
        ),
        shrink=np.array(
            [
                float(
                    best[
                        "shrink"
                    ]
                )
            ],
            dtype=np.float32,
        ),
        cap_m=np.array(
            [
                float(
                    best[
                        "cap_m"
                    ]
                )
            ],
            dtype=np.float32,
        ),
        use_validation_mask=np.array(
            [
                int(
                    use_mask
                )
            ],
            dtype=np.uint8,
        ),
        gauge_ids=np.array(
            [
                str(x)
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
    # Save per-gauge metrics
    # -------------------------------------------------------------------------
    val_gauge_by_g = {
        int(
            row[
                "g"
            ]
        ): row
        for row in val_gauge_rows
    }

    per_gauge_rows = []

    for predictor, rows in [
        (
            "spectra_twostage_prob_baseline",
            base_rows,
        ),
        (
            "frozen_context_search_ensemble",
            refined_rows,
        ),
    ]:

        for g, metrics in enumerate(
            rows
        ):

            val_row = val_gauge_by_g[
                g
            ]

            row = {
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
                "v9_enabled": int(
                    gauge_mask[
                        g
                    ]
                ),
                "val_peak_improvement_m": val_row[
                    "peak_improvement"
                ],
            }

            row.update(
                metrics
            )

            per_gauge_rows.append(
                row
            )

    per_gauge_fields = [
        "gauge_id",
        "name",
        "predictor",
        "v9_enabled",
        "val_peak_improvement_m",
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
    # Save summary
    # -------------------------------------------------------------------------
    summary_rows = [
        {
            **base_summary,
            "pca_dim": "",
            "alpha": "",
            "peak_weight": "",
            "shrink": "",
            "cap_m": "",
            "mask_mode": "",
            "n_enabled_gauges": "",
            "validation_peak_rmse": baseline_val[
                "peak_rmse"
            ],
        },
        {
            **refined_summary,
            "pca_dim": int(
                best[
                    "pca_dim"
                ]
            ),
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
            "mask_mode": (
                "validation-positive"
                if use_mask
                else "all-gauges"
            ),
            "n_enabled_gauges": int(
                gauge_mask.sum()
            ),
            "validation_peak_rmse": (
                val_score_masked[
                    "peak_rmse"
                ]
                if use_mask
                else val_score_all[
                    "peak_rmse"
                ]
            ),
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
        "cap_m",
        "mask_mode",
        "n_enabled_gauges",
        "validation_peak_rmse",
    ]

    save_csv(
        OUT_SUMMARY,
        summary_rows,
        summary_fields,
    )


if __name__ == "__main__":
    main()
