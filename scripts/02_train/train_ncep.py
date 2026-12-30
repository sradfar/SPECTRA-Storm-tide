"""
train_ncep.py
=============
Training loop for the probabilistic SPECTRA-Hybrid with σ_y output head.

L_total = L_nll(μ_y, σ_y; y) + λ_tail·L_tail(μ) + λ_slope·L_slope(μ) + β·KL(z)

Outputs in RUN_DIR (extends the deterministic schema):
  best_model.pt, last_model.pt, epoch_log.csv, train.log
  val_per_gauge.csv, test_per_gauge.csv               (point: sample median)
  val_per_season.csv, test_per_season.csv
  val_per_gauge_surge.csv, test_per_gauge_surge.csv
  val_preds.npz, test_preds.npz                       (P_median, P_samples, O, T, S)
  val_probabilistic.csv, test_probabilistic.csv       (CRPS / coverage / sharpness)
"""
import os
import sys
import time
import csv
import logging
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader


from spectra.datasets_ncep import (
    SpectraHybridDataset, load_static_metadata, load_static_features,
    H5_PATH, NORM_PATH, STATIC_PATH,
)
from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
from spectra.emulator import SpectraHybridProbEmulator
from spectra.losses import SpectraHetProbLoss
from spectra import paths


# =============================================================================
# CONFIG
# =============================================================================
OUTPUT_DIR = str(paths.OUTPUT_DIR)
RUN_NAME   = 'spectra_ncep'
RUN_DIR    = Path(OUTPUT_DIR) / RUN_NAME

HP = dict(
    d_model         = 64,
    n_sage_layers_f = 2,
    n_sage_layers_s = 2,
    n_heads         = 4,
    n_trf_layers    = 1,
    n_stat_attn     = 1,
    d_z             = 32,
    dropout         = 0.05,
    lr              = 4e-3,
    weight_decay    = 1e-5,
    batch_size      = 256,
    max_epochs      = 300,
    warmup_epochs   = 10,
    min_lr          = 1e-6,
    grad_clip       = 1.0,
    early_stop_patience = 40,
    lambda_tail     = 3.0,
    lambda_slope    = 0.0,
    use_heteroscedastic = False,   # scalar sigma_y (paper config)
    # Probabilistic
    beta_kl         = 1e-3,
    kl_warmup_epochs= 10,
    n_samples_eval  = 50,
    # ── NEW: prior-prior gap mitigation ────────────────────────────────────
    prior_mix_prob  = 0.3,         # P(replace z_post with z_prior) per training sample
    sample_eval_every = 3,         # epochs between full sample-median val RMSE evals
    n_samples_running = 16,        # samples for in-training sample-median val RMSE
    select_on_sample  = True,      # best_model selected on sample-median val RMSE, not posterior
)

SEED        = 42
NUM_WORKERS = 0
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))


# =============================================================================
# LOGGING / METRICS (unchanged from deterministic version)
# =============================================================================
def setup_logger(log_path):
    logger = logging.getLogger('spectra-hybrid-prob')
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path); fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); logger.addHandler(sh)
    return logger


class MetricAccumulator:
    def __init__(self):
        self.n=0; self.sum_res=0.0; self.sum_res2=0.0
        self.sum_abs=0.0; self.sum_y=0.0; self.sum_y2=0.0
    def update(self, y_pred, y_true):
        yp = y_pred.detach().cpu().numpy().ravel().astype(np.float64)
        yt = y_true.detach().cpu().numpy().ravel().astype(np.float64)
        res = yp - yt
        self.n += yp.size
        self.sum_res  += res.sum()
        self.sum_res2 += (res**2).sum()
        self.sum_abs  += np.abs(res).sum()
        self.sum_y    += yt.sum()
        self.sum_y2   += (yt**2).sum()
    def finalize(self):
        n = self.n
        if n == 0:
            return dict(rmse=0.0, mae=0.0, bias=0.0, nse=0.0)
        mean_y = self.sum_y / n
        bias   = self.sum_res / n
        rmse   = float(np.sqrt(self.sum_res2 / n))
        mae    = float(self.sum_abs / n)
        ss_tot = self.sum_y2 - n * mean_y**2
        nse    = float(1.0 - self.sum_res2 / (ss_tot + 1e-12))
        return dict(rmse=rmse, mae=mae, bias=bias, nse=nse)


def _metrics_from_arrays(P, O):
    p = P.ravel().astype(np.float64); o = O.ravel().astype(np.float64)
    mask = np.isfinite(p) & np.isfinite(o)
    p, o = p[mask], o[mask]
    n = p.size
    if n == 0:
        return dict(rmse=np.nan, mae=np.nan, bias=np.nan, nse=np.nan,
                    crmse=np.nan, nrmse_range=np.nan, willmott_d=np.nan, n_samples=0)
    res = p - o
    mean_o = o.mean(); mean_p = p.mean()
    rmse = float(np.sqrt((res**2).mean()))
    mae  = float(np.abs(res).mean())
    bias = float(res.mean())
    var_o = ((o - mean_o)**2).sum()
    nse  = float(1.0 - (res**2).sum() / (var_o + 1e-12))
    crmse = float(np.sqrt((((p - mean_p) - (o - mean_o))**2).mean()))
    range_o = o.max() - o.min()
    nrmse_range = float(rmse / range_o) if range_o > 1e-12 else float('nan')
    denom_d = ((np.abs(p - mean_o) + np.abs(o - mean_o))**2).sum()
    willmott_d = float(1.0 - (res**2).sum() / (denom_d + 1e-12)) if denom_d > 1e-12 else float('nan')
    return dict(rmse=rmse, mae=mae, bias=bias, nse=nse, crmse=crmse,
                nrmse_range=nrmse_range, willmott_d=willmott_d, n_samples=n)


def _peak_and_tail_metrics(P, O, tau_g):
    N, H = O.shape
    if N == 0:
        return dict(peak_rmse=np.nan, peak_bias=np.nan, n_tail=0, tail_rmse=np.nan)
    idx = O.argmax(axis=1)
    o_peak = O[np.arange(N), idx]; p_peak = P[np.arange(N), idx]
    peak_res = p_peak - o_peak
    peak_rmse = float(np.sqrt((peak_res**2).mean()))
    peak_bias = float(peak_res.mean())
    tail_mask = o_peak >= tau_g
    n_tail = int(tail_mask.sum())
    tail_rmse = float(np.sqrt(((P - O)**2).mean(axis=1)[tail_mask].mean())) if n_tail > 0 else float('nan')
    return dict(peak_rmse=peak_rmse, peak_bias=peak_bias, n_tail=n_tail, tail_rmse=tail_rmse)


def compute_per_gauge_table(P, O, gauge_ids, gauge_names, tail_thr_np):
    N, G, H = O.shape
    rows = []
    for g in range(G):
        m  = _metrics_from_arrays(P[:, g, :], O[:, g, :])
        pt = _peak_and_tail_metrics(P[:, g, :], O[:, g, :], float(tail_thr_np[g]))
        rows.append(dict(gauge_id=str(gauge_ids[g]), name=str(gauge_names[g]), **m, **pt))
    return rows


def compute_per_season_table(P, O, seasons):
    rows = []
    for yr in sorted(np.unique(seasons).tolist()):
        mask = seasons == yr
        m = _metrics_from_arrays(P[mask], O[mask])
        rows.append(dict(season=int(yr), **m))
    return rows


def write_csv(rows, path):
    if not rows:
        return
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


# =============================================================================
# Probabilistic scoring
# =============================================================================
def fair_crps(samples, truth):
    samples = np.asarray(samples, dtype=np.float64)
    truth   = np.asarray(truth,   dtype=np.float64)
    N = samples.shape[0]
    term1 = np.mean(np.abs(samples - truth[None, ...]), axis=0)
    sorted_s = np.sort(samples, axis=0)
    ranks    = (np.arange(1, N + 1) - (N + 1) / 2.0)
    pair_sum = 2.0 * np.einsum('i,i...->...', ranks, sorted_s)
    fair     = pair_sum / (N * (N - 1))
    crps     = term1 - 0.5 * fair
    return crps, float(np.nanmean(crps))


def coverage_and_sharpness(samples, truth, low_q, high_q):
    lo = np.quantile(samples, low_q, axis=0)
    hi = np.quantile(samples, high_q, axis=0)
    cov = float(np.mean((truth >= lo) & (truth <= hi)))
    sharp = float(np.mean(hi - lo))
    return cov, sharp


def pit_values(samples, truth):
    N = samples.shape[0]
    cnt = np.sum(samples <= truth[None, ...], axis=0)
    pit = (cnt + np.random.rand(*cnt.shape)) / (N + 1.0)
    return pit.ravel()


def compute_prob_per_gauge(P_samples, O, gauge_ids, gauge_names):
    Nsamp, B, G, H = P_samples.shape
    rows = []
    for g in range(G):
        s = P_samples[:, :, g, :]
        o = O[:, g, :]
        _, crps_g = fair_crps(s, o)
        cov50, sharp50 = coverage_and_sharpness(s, o, 0.25, 0.75)
        cov90, sharp90 = coverage_and_sharpness(s, o, 0.05, 0.95)
        pit  = pit_values(s, o)
        rows.append(dict(
            gauge_id=str(gauge_ids[g]), name=str(gauge_names[g]),
            crps=crps_g,
            coverage_50=cov50, coverage_90=cov90,
            sharpness_50=sharp50, sharpness_90=sharp90,
            pit_mean=float(np.mean(pit)), pit_var=float(np.var(pit)),
        ))
    return rows


# =============================================================================
# Epoch loop
# =============================================================================
def run_epoch(model, loader, criterion, optimizer, device, is_train,
              grad_clip, beta_kl_current):
    model.train(is_train)
    acc = MetricAccumulator()
    loss_acc = dict(L_nll=0.0, L_mse=0.0, L_tail=0.0, L_slope=0.0, L_kl=0.0,
                    L_total=0.0, sigma_y_mean=0.0, n=0)
    criterion.beta_kl = beta_kl_current

    ctx_mgr = torch.enable_grad() if is_train else torch.no_grad()
    with ctx_mgr:
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            out = model(batch, use_posterior=True)
            storm_pred = out['storm_tide_pred']                      # μ + tide
            storm_true = batch['target_storm'].transpose(1, 2)       # [B, G, H]
            total, info = criterion(out, storm_true)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            # Point metric (RMSE) tracked on μ
            acc.update(storm_pred, storm_true)
            bs = storm_pred.size(0)
            for k in ('L_nll', 'L_mse', 'L_tail', 'L_slope', 'L_kl',
                      'L_total', 'sigma_y_mean'):
                loss_acc[k] += info[k] * bs
            loss_acc['n'] += bs
    metrics = acc.finalize()
    losses  = {k: loss_acc[k] / max(loss_acc['n'], 1)
               for k in ('L_nll', 'L_mse', 'L_tail', 'L_slope', 'L_kl',
                         'L_total', 'sigma_y_mean')}
    return metrics, losses


def collect_samples(model, loader, device, n_samples):
    model.eval()
    samps, Os, Ts, Ss = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            storm_samples, _ = model.sample(batch, n_samples=n_samples)
            samps.append(storm_samples.cpu().numpy())
            Os.append(batch['target_storm'].transpose(1, 2).cpu().numpy())
            Ts.append(batch['tide_at_gauges'].transpose(1, 2).cpu().numpy())
            season = batch['season']
            if isinstance(season, torch.Tensor):
                season = season.cpu().numpy()
            else:
                season = np.asarray(season)
            Ss.append(season)
    P_samples = np.concatenate(samps, axis=1)
    return (P_samples,
            np.concatenate(Os),
            np.concatenate(Ts),
            np.concatenate(Ss))


def sample_median_val_rmse(model, loader, device, n_samples=16):
    """
    Compute storm-tide RMSE of the sample median under PRIOR z (μ_sample + σ_y·ε).
    This is the honest inference-time metric (no posterior peeking at targets).
    Runs without storing all samples; takes the median on-the-fly per batch.
    Returns scalar RMSE in meters.
    """
    model.eval()
    sum_res2 = 0.0
    n_total  = 0
    with torch.no_grad():
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            storm_samples, _ = model.sample(batch, n_samples=n_samples)   # [N,B,G,H]
            P_med = storm_samples.median(dim=0).values                    # [B,G,H]
            y     = batch['target_storm'].transpose(1, 2)                 # [B,G,H]
            res2  = ((P_med - y) ** 2).sum().item()
            sum_res2 += res2
            n_total  += P_med.numel()
    return float(np.sqrt(sum_res2 / max(n_total, 1)))


def lr_lambda_factory(warmup, total, min_ratio):
    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / max(warmup, 1)
        p = (ep - warmup) / max(total - warmup, 1)
        cos = 0.5 * (1.0 + np.cos(np.pi * p))
        return float(min_ratio + (1.0 - min_ratio) * cos)
    return lr_lambda


def kl_anneal(epoch, warmup_epochs, beta_final):
    if warmup_epochs <= 0:
        return beta_final
    return float(min(1.0, epoch / warmup_epochs)) * beta_final


# =============================================================================
# MAIN
# =============================================================================
def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(RUN_DIR / 'train.log')
    torch.manual_seed(SEED); np.random.seed(SEED)

    logger.info(f'Device  : {DEVICE}')
    logger.info(f'Run dir : {RUN_DIR}')
    logger.info(f'HP      : {HP}')

    # ── Static metadata + features ──────────────────────────────────────────
    meta   = load_static_metadata(H5_PATH)
    static = load_static_features(STATIC_PATH)
    n_forc_nodes = meta['n_nodes_roi']
    n_input_T    = meta['n_snapshots']
    n_horizons   = meta['forecast_horizon_h']
    n_gauges     = meta['n_gauges']

    forc_ei = torch.from_numpy(meta['edge_index']).long()
    forc_A  = build_norm_adjacency_dense(forc_ei, n_forc_nodes).to(DEVICE)
    stat_ei = torch.from_numpy(static['edge_index']).long()
    stat_A  = build_norm_adjacency(stat_ei, len(static['node_lat'])).to(DEVICE)

    # ── Station / static features (verbatim from deterministic) ─────────────
    g = meta['gauge']
    lat_n = (g['lat'] - g['lat'].mean()) / (np.ptp(g['lat']) / 2 + 1e-6)
    lon_n = (g['lon'] - g['lon'].mean()) / (np.ptp(g['lon']) / 2 + 1e-6)
    M2_A  = g['M2_amplitude']
    M2_A_n = (M2_A - np.nanmean(M2_A)) / (np.nanstd(M2_A) + 1e-6)
    depth   = static['gauge_depth']; logd = np.log1p(np.maximum(depth, 0))
    depth_n = (logd - logd.mean()) / (logd.std() + 1e-6)
    shelf50   = static['gauge_shelf50_dist']
    shelf50_n = (shelf50 - np.nanmean(shelf50)) / (np.nanstd(shelf50) + 1e-6)
    grad      = static['gauge_depth_grad']
    grad_n    = (grad - grad.mean()) / (grad.std() + 1e-6)
    station_meta = np.stack([
        lat_n, lon_n,
        np.nan_to_num(M2_A_n),
    ], axis=1).astype(np.float32)   # 3-D descriptor [lat, lon, M2 amp]
    station_meta_t = torch.from_numpy(station_meta).to(DEVICE)

    s_lat = static['node_lat']; s_lon = static['node_lon']
    s_dep = static['node_depth']; s_cd = static['node_coast_dist']
    s_sh  = static['node_shelf50_dist']; s_gr = static['node_depth_grad']
    s_lat_n  = (s_lat - s_lat.mean()) / (np.ptp(s_lat) / 2 + 1e-6)
    s_lon_n  = (s_lon - s_lon.mean()) / (np.ptp(s_lon) / 2 + 1e-6)
    s_logd   = np.log1p(np.maximum(s_dep, 0))
    s_logd_n = (s_logd - s_logd.mean()) / (s_logd.std() + 1e-6)
    s_cd_n   = (s_cd  - s_cd.mean())  / (s_cd.std()  + 1e-6)
    s_sh_imp = np.where(np.isnan(s_sh), np.nanmean(s_sh), s_sh)
    s_sh_n   = (s_sh_imp - s_sh_imp.mean()) / (s_sh_imp.std() + 1e-6)
    s_gr_n   = (s_gr  - s_gr.mean())  / (s_gr.std()  + 1e-6)
    static_feat = np.stack([s_lat_n, s_lon_n, s_logd_n, s_cd_n, s_sh_n, s_gr_n],
                           axis=1).astype(np.float32)
    static_feat_t = torch.from_numpy(static_feat).to(DEVICE)

    # ── Datasets ────────────────────────────────────────────────────────────
    train_ds = SpectraHybridDataset('train', node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    val_ds   = SpectraHybridDataset('val',   node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    test_ds  = SpectraHybridDataset('test',  node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    logger.info(f'Samples : train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}')

    train_loader = DataLoader(train_ds, batch_size=HP['batch_size'], shuffle=True,
                              num_workers=NUM_WORKERS, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=HP['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=HP['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)

    # ── Model ───────────────────────────────────────────────────────────────
    model = SpectraHybridProbEmulator(
        d_forc_in       = 5,
        d_stat_in       = static_feat.shape[1],
        d_station       = station_meta.shape[1],
        d_model         = HP['d_model'],
        n_sage_layers_f = HP['n_sage_layers_f'],
        n_sage_layers_s = HP['n_sage_layers_s'],
        n_heads         = HP['n_heads'],
        n_trf_layers    = HP['n_trf_layers'],
        n_stat_attn     = HP['n_stat_attn'],
        d_z             = HP['d_z'],
        n_input_times   = n_input_T,
        n_horizons      = n_horizons,
        n_gauges        = n_gauges,
        dropout         = HP['dropout'],
        prior_mix_prob  = HP['prior_mix_prob'],
        use_heteroscedastic = HP['use_heteroscedastic'],
    ).to(DEVICE)
    model.set_static(forc_A, stat_A, station_meta_t, static_feat_t)
    logger.info(f'Model   : SPECTRA-Hybrid-Prob (heteroscedastic) '
                f'params={model.count_parameters():,}')

    # ── Loss / optimizer / scheduler ────────────────────────────────────────
    norm = np.load(NORM_PATH)
    tail_thr_t = torch.from_numpy(norm['tail_threshold']).to(DEVICE)
    criterion  = SpectraHetProbLoss(
        tail_threshold = tail_thr_t,
        lambda_tail    = HP['lambda_tail'],
        lambda_slope   = HP['lambda_slope'],
        beta_kl        = HP['beta_kl'],
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay'])
    min_lr_ratio = HP['min_lr'] / HP['lr']
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_lambda_factory(HP['warmup_epochs'], HP['max_epochs'], min_lr_ratio))

    # ── Training loop ───────────────────────────────────────────────────────
    csv_path = RUN_DIR / 'epoch_log.csv'
    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['epoch', 'lr', 'beta_kl',
                    'train_rmse', 'train_mae', 'train_bias', 'train_nse',
                    'train_L_nll', 'train_L_mse', 'train_L_tail',
                    'train_L_slope', 'train_L_kl', 'train_L_total',
                    'train_sigma_y_mean',
                    'val_rmse',   'val_mae',   'val_bias',   'val_nse',
                    'val_L_nll',  'val_L_mse',  'val_L_tail',
                    'val_L_slope','val_L_kl', 'val_L_total',
                    'val_sigma_y_mean',
                    'epoch_seconds'])

    best_val = float('inf'); epochs_no_imp = 0
    for epoch in range(1, HP['max_epochs'] + 1):
        t0 = time.time()
        beta_now = kl_anneal(epoch, HP['kl_warmup_epochs'], HP['beta_kl'])
        tr_m, tr_l = run_epoch(model, train_loader, criterion, optimizer,
                               DEVICE, is_train=True,  grad_clip=HP['grad_clip'],
                               beta_kl_current=beta_now)
        va_m, va_l = run_epoch(model, val_loader,   criterion, optimizer=None,
                               device=DEVICE, is_train=False, grad_clip=HP['grad_clip'],
                               beta_kl_current=beta_now)
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0

        logger.info(f'Epoch {epoch:3d}  lr={lr:.2e}  β={beta_now:.2e}  '
                    f'TRAIN rmse={tr_m["rmse"]:.4f} σy={tr_l["sigma_y_mean"]:.4f} '
                    f'L_kl={tr_l["L_kl"]:.2f}  '
                    f'VAL rmse={va_m["rmse"]:.4f} σy={va_l["sigma_y_mean"]:.4f} '
                    f'nse={va_m["nse"]:.3f}  {dt:.1f}s')

        with open(csv_path, 'a', newline='') as fh:
            w = csv.writer(fh)
            w.writerow([epoch, f'{lr:.6e}', f'{beta_now:.6e}',
                        f'{tr_m["rmse"]:.6f}', f'{tr_m["mae"]:.6f}',
                        f'{tr_m["bias"]:.6f}', f'{tr_m["nse"]:.6f}',
                        f'{tr_l["L_nll"]:.6f}', f'{tr_l["L_mse"]:.6f}',
                        f'{tr_l["L_tail"]:.6f}', f'{tr_l["L_slope"]:.6f}',
                        f'{tr_l["L_kl"]:.6f}', f'{tr_l["L_total"]:.6f}',
                        f'{tr_l["sigma_y_mean"]:.6f}',
                        f'{va_m["rmse"]:.6f}', f'{va_m["mae"]:.6f}',
                        f'{va_m["bias"]:.6f}', f'{va_m["nse"]:.6f}',
                        f'{va_l["L_nll"]:.6f}', f'{va_l["L_mse"]:.6f}',
                        f'{va_l["L_tail"]:.6f}', f'{va_l["L_slope"]:.6f}',
                        f'{va_l["L_kl"]:.6f}', f'{va_l["L_total"]:.6f}',
                        f'{va_l["sigma_y_mean"]:.6f}',
                        f'{dt:.1f}'])

        torch.save({'epoch': epoch, 'state': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'val_rmse': va_m['rmse'], 'beta_kl': beta_now,
                    'sigma_y_mean': va_l['sigma_y_mean']},
                   RUN_DIR / 'last_model.pt')

        # ── Periodic sample-median val RMSE (honest selection metric) ───────
        # Posterior val_rmse can hide the posterior-prior gap. Every
        # `sample_eval_every` epochs run a quick prior-sample eval and use
        # that for best-model selection.
        do_sample_eval = (epoch % HP['sample_eval_every'] == 0) or (epoch == HP['max_epochs'])
        if HP['select_on_sample'] and do_sample_eval:
            sm_rmse = sample_median_val_rmse(model, val_loader, DEVICE,
                                             n_samples=HP['n_samples_running'])
            logger.info(f'  sample-median val RMSE (N={HP["n_samples_running"]}): '
                        f'{sm_rmse:.4f}   (posterior val RMSE: {va_m["rmse"]:.4f}   '
                        f'gap: {sm_rmse - va_m["rmse"]:+.4f})')
            selection_metric = sm_rmse
        else:
            selection_metric = va_m['rmse']     # falls back to posterior RMSE between eval epochs

        if selection_metric < best_val:
            best_val = selection_metric; epochs_no_imp = 0
            torch.save({'epoch': epoch, 'state': model.state_dict(),
                        'val_rmse': va_m['rmse'],
                        'val_sample_median_rmse': selection_metric,
                        'beta_kl': beta_now,
                        'sigma_y_mean': va_l['sigma_y_mean']},
                       RUN_DIR / 'best_model.pt')
            tag = 'sample-median' if HP['select_on_sample'] and do_sample_eval else 'posterior'
            logger.info(f'  ✓ new best val RMSE ({tag}) = {selection_metric:.4f}')
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= HP['early_stop_patience']:
                logger.info(f'Early stopping at epoch {epoch}')
                break

    # ── Final probabilistic eval ────────────────────────────────────────────
    logger.info(f'\nFinal eval using best_model.pt — drawing {HP["n_samples_eval"]} '
                f'joint prior samples per batch')
    ckpt = torch.load(RUN_DIR / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])

    tail_thr_np = norm['tail_threshold'].astype(np.float64)
    gauge_ids   = meta['gauge']['gauge_id']
    gauge_names = meta['gauge']['name']

    for split_name, loader in [('val', val_loader), ('test', test_loader)]:
        P_samples, O, T, S = collect_samples(model, loader, DEVICE,
                                             n_samples=HP['n_samples_eval'])
        P_median = np.median(P_samples, axis=0)

        np.savez_compressed(RUN_DIR / f'{split_name}_preds.npz',
                            P_median=P_median,
                            P_samples=P_samples.astype(np.float32),
                            O=O, T=T, S=S,
                            tail_threshold=tail_thr_np,
                            gauge_ids=gauge_ids.astype(str),
                            gauge_names=gauge_names.astype(str))

        per_gauge  = compute_per_gauge_table(P_median, O, gauge_ids, gauge_names, tail_thr_np)
        per_season = compute_per_season_table(P_median, O, S)
        write_csv(per_gauge,  RUN_DIR / f'{split_name}_per_gauge.csv')
        write_csv(per_season, RUN_DIR / f'{split_name}_per_season.csv')

        P_med_srg = P_median - T; O_srg = O - T
        per_gauge_srg  = compute_per_gauge_table(P_med_srg, O_srg, gauge_ids, gauge_names, tail_thr_np)
        per_season_srg = compute_per_season_table(P_med_srg, O_srg, S)
        write_csv(per_gauge_srg,  RUN_DIR / f'{split_name}_per_gauge_surge.csv')
        write_csv(per_season_srg, RUN_DIR / f'{split_name}_per_season_surge.csv')

        prob_rows = compute_prob_per_gauge(P_samples, O, gauge_ids, gauge_names)
        write_csv(prob_rows, RUN_DIR / f'{split_name}_probabilistic.csv')

        bi = int(np.where(gauge_ids == '8518750')[0][0])
        b_st = per_gauge[bi]; b_sr = per_gauge_srg[bi]; b_pr = prob_rows[bi]
        logger.info(f'\n{split_name.upper()} Battery (8518750):')
        logger.info(f'  STORM TIDE  rmse(median)={b_st["rmse"]:.4f}  '
                    f'bias={b_st["bias"]:+.4f}  NSE={b_st["nse"]:.3f}  '
                    f'd={b_st["willmott_d"]:.3f}')
        logger.info(f'  SURGE       rmse(median)={b_sr["rmse"]:.4f}  '
                    f'NSE={b_sr["nse"]:.3f}  d={b_sr["willmott_d"]:.3f}')
        logger.info(f'  PROB        CRPS={b_pr["crps"]:.4f}  '
                    f'cov50={b_pr["coverage_50"]:.3f} (target 0.50)  '
                    f'cov90={b_pr["coverage_90"]:.3f} (target 0.90)  '
                    f'sharp90={b_pr["sharpness_90"]:.4f}')

        pact_ids   = ['8518750', '8443970', '8557380', '8638901']
        pact_names = ['Battery', 'Boston', 'Lewes', 'CBBT']
        logger.info(f'\n  PACT-comparable surge (posterior median + CRPS):')
        for gid, name in zip(pact_ids, pact_names):
            idxs = np.where(gauge_ids == gid)[0]
            if len(idxs) == 0:
                logger.info(f'    {name:10s} ({gid})  NOT FOUND'); continue
            i = int(idxs[0])
            r  = per_gauge_srg[i]
            pr = prob_rows[i]
            logger.info(f'    {name:10s} ({gid})  rmse={r["rmse"]:.4f}  '
                        f'peak={r["peak_rmse"]:.4f}  CRPS={pr["crps"]:.4f}  '
                        f'cov90={pr["coverage_90"]:.3f}')

    logger.info(f'\nAll outputs written to {RUN_DIR}')


if __name__ == '__main__':
    main()
