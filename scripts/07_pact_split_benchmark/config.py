"""
config.py — SPECTRA matched-protocol runs (standalone bundle).

Two ready-to-run variants, both: PACT split (train 1979-2000 / val 2001-2007
/ test 2008-2014), surge target, first 6 horizons, 49 gauges jointly, clean
(Nov-1-trimmed) H5, published-number comparison in the final report.

  MODEL_VARIANT = 'probabilistic' : faithful port of the final probabilistic
      SPECTRA (5-snapshot forcing GraphSAGE + station cross-attention readout,
      static coastal GraphSAGE, M2 phasor, temporal Transformer, horizon
      attention, station self-attention, CVAE latent z with prior mixing,
      scalar sigma_y, NLL + tail + slope + beta*KL loss). Point prediction =
      median of K prior draws.
  MODEL_VARIANT = 'deterministic'   : same encoder stack, deterministic
      (no latent z, no NLL/KL; MSE + tail + slope), used for the
      deterministic row of Table S1.

Note: the model predicts surge directly (final's tide reattachment is an
additive deterministic term, so training on storm tide with reattach is
mathematically identical to training on surge; dropped here since the target
and all published PACT numbers are surge).
"""
from pathlib import Path
from spectra import paths

# ── Paths ────────────────────────────────────────────────────────────────────
DL_DIR      = paths.OUTPUT_DIR
H5_PATH     = DL_DIR / 'pact_dataset_ncep_hybrid.h5'
STATIC_PATH = DL_DIR / 'static_features.npz'
RUN_ROOT    = DL_DIR / 'spectra_matched_runs'

# ── PACT split ───────────────────────────────────────────────────────────────
TRAIN_YEARS = tuple(range(1979, 2001))
VAL_YEARS   = tuple(range(2001, 2008))
TEST_YEARS  = tuple(range(2008, 2015))

# ── Task ─────────────────────────────────────────────────────────────────────
N_HORIZONS      = 6        # PACT 6-hour window (H5 stores 12; first 6 used)
CENTER_PRESSURE = True     # per-snapshot spatial-mean removal
TAIL_FRACTION   = 0.05     # per-gauge tail threshold from train sample peaks

PACT_GAUGES = {'8518750': 'Battery', '8443970': 'Boston',
               '8557380': 'Lewes',   '8638901': 'CBBT'}
PUBLISHED = {   # PACT best config (Tables 2, 3)
    '8518750': dict(rmse=0.0337, top5_rmse=0.0479),
    '8443970': dict(rmse=0.0274, top5_rmse=0.0413),
    '8557380': dict(rmse=0.0276, top5_rmse=0.0434),
    '8638901': dict(rmse=0.0306, top5_rmse=0.0375),
}
BASELINE_ANCHOR = {  # our clean-data ST-GNN baseline (difficulty anchor)
    '8518750': 0.0382, '8443970': 0.0292, '8557380': 0.0295, '8638901': 0.0333,
}

# ── Variant selection & switches ─────────────────────────────────────────────
MODEL_VARIANT    = 'probabilistic'   # 'probabilistic' | 'deterministic'
TARGET_NORMALIZE = False           # per-gauge train z-scored targets;
                                   # metrics always de-normalized (meters)
SEEDS            = (42,)

# ── Architecture (final) ────────────────────────────────────────────────────
D_MODEL         = 64
N_SAGE_LAYERS_F = 2
N_SAGE_LAYERS_S = 2
N_HEADS         = 4
N_TRF_LAYERS    = 1
N_STAT_ATTN     = 1
STATION_META_DIMS = 3    # 8 = full descriptor; 3 = [lat, lon, M2 amplitude]
D_Z             = 32
DROPOUT         = 0.05
PRIOR_MIX_PROB  = 0.3
LOG_SIGMA_MIN   = -4.0
LOG_SIGMA_MAX   = 1.0
USE_STATIC_ENCODER = True
TAIL_CLIP       = 0.5

# ── Loss (final) ────────────────────────────────────────────────────────────
LAMBDA_TAIL     = 3.0
LAMBDA_SLOPE    = 0.0
BETA_KL         = 1e-3
KL_WARMUP       = 10
CHARBONNIER_EPS = 1e-3

# ── Training (per variant) ───────────────────────────────────────────────────
VARIANT_HP = {
    'probabilistic': dict(lr=4e-3, warmup=10, epochs=300, batch=256),
    'deterministic':   dict(lr=5e-3, warmup=5,  epochs=300, batch=256),
}
WEIGHT_DECAY = 1e-5
MIN_LR       = 1e-6
GRAD_CLIP    = 1.0

# ── Selection & eval ─────────────────────────────────────────────────────────
SELECTION_SCOPE = 'pact4'   # val surge RMSE over these gauges drives checkpoint
K_SELECT        = 8         # prior draws for epoch selection (prob variant)
N_SAMPLES_EVAL  = 50        # final eval draws (prob variant)
