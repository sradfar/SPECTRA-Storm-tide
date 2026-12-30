"""
train_gcm.py
============
Per-(GCM, split) trainer for probabilistic SPECTRA-Hybrid, matching the
NCEP training contract exactly via helpers imported from spectra.training.

Loop order: GCM-outer, split-inner.
    MRI/future_period -> MRI/past_only -> MPI/future_period -> ...

Per (GCM, split):
  - Skip if RUN_DIR contains all expected output files
  - Train on h5_hist_hybrid (PACT splits via spectra.config.SPLITS)
  - Test from h5_hist_hybrid (past_only: 2008-2014) OR
              h5_future_hybrid (future_period: 2070-2099) per test_source
  - Write best_model.pt, last_model.pt, epoch_log.csv, train.log,
    val_*.csv, val_preds.npz, test_*.csv, test_preds.npz

Architecture and all helpers come from spectra.training (NCEP final):
  - SpectraHybridProbEmulator (spectra.emulator)
  - SpectraHetProbLoss        (spectra.losses)
  - run_epoch, collect_samples, sample_median_val_rmse, kl_anneal,
    lr_lambda_factory, compute_per_gauge_table, compute_per_season_table,
    compute_prob_per_gauge, write_csv  (all from spectra.training)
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


from spectra.config import GCMS, SPLITS, paths_for, folder_complete, BASE_DIR
from spectra.datasets_gcm import (SpectraHybridDataset,
                                     load_static_metadata, load_static_features)
from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
from spectra.emulator import SpectraHybridProbEmulator
from spectra.losses import SpectraHetProbLoss

# Reuse every helper from the NCEP train script — guarantees apples-to-apples
from spectra.training import (
    MetricAccumulator,
    _metrics_from_arrays, _peak_and_tail_metrics,
    compute_per_gauge_table, compute_per_season_table, write_csv,
    fair_crps, coverage_and_sharpness, pit_values, compute_prob_per_gauge,
    run_epoch, collect_samples,
    sample_median_val_rmse,
    lr_lambda_factory, kl_anneal,
)

# NaN guard wrapping NCEP run_epoch — keep MRI/MPI from poisoning training
import spectra.training as _tshp
_orig_run_epoch = _tshp.run_epoch

def _safe_run_epoch(model, loader, criterion, optimizer, device, is_train,
                    grad_clip, beta_kl_current):
    """Per-batch NaN/Inf guard around NCEP's run_epoch."""
    from spectra.training import MetricAccumulator
    model.train(is_train)
    acc = MetricAccumulator()
    loss_acc = dict(L_nll=0.0, L_mse=0.0, L_tail=0.0, L_slope=0.0, L_kl=0.0,
                    L_total=0.0, sigma_y_mean=0.0, n=0)
    criterion.beta_kl = beta_kl_current
    n_skipped = 0

    ctx_mgr = torch.enable_grad() if is_train else torch.no_grad()
    with ctx_mgr:
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            out = model(batch, use_posterior=True)
            storm_pred = out['storm_tide_pred']
            storm_true = batch['target_storm'].transpose(1, 2)
            total, info = criterion(out, storm_true)

            if not torch.isfinite(total):
                n_skipped += 1
                if is_train:
                    optimizer.zero_grad(set_to_none=True)
                continue

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if not torch.isfinite(gnorm):
                    n_skipped += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()

            acc.update(storm_pred, storm_true)
            bs = storm_pred.size(0)
            for k in ('L_nll', 'L_mse', 'L_tail', 'L_slope', 'L_kl',
                      'L_total', 'sigma_y_mean'):
                loss_acc[k] += info[k] * bs
            loss_acc['n'] += bs

    if n_skipped > 0:
        print(f'  [run_epoch] skipped {n_skipped} non-finite batches')
    metrics = acc.finalize()
    losses  = {k: loss_acc[k] / max(loss_acc['n'], 1)
               for k in ('L_nll', 'L_mse', 'L_tail', 'L_slope', 'L_kl',
                         'L_total', 'sigma_y_mean')}
    return metrics, losses

# Override the imported symbol used by train_one
run_epoch = _safe_run_epoch

# =============================================================================
# CONFIG — final: n_trf_layers=1, 3-D station descriptor, lt=3.0, ls=0.0
# =============================================================================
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
    max_epochs      = 300,         # final ablation used 300 (was 150)
    warmup_epochs   = 10,
    min_lr          = 1e-6,
    grad_clip       = 1.0,
    early_stop_patience = 40,
    lambda_tail     = 3.0,
    lambda_slope    = 0.0,
    beta_kl         = 1e-3,
    kl_warmup_epochs= 10,
    n_samples_eval  = 50,
    prior_mix_prob  = 0.3,
    sample_eval_every = 3,
    n_samples_running = 16,
    select_on_sample  = True,
    use_heteroscedastic = False,   # scalar σ_y
)

SEED        = 42
NUM_WORKERS = 0
STATIC_PATH = BASE_DIR / 'static_features.npz'
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))


# =============================================================================
# LOGGING
# =============================================================================
def setup_logger(log_path, name):
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path); fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); logger.addHandler(sh)
    return logger


# =============================================================================
# TRAIN ONE (GCM, SPLIT)
# =============================================================================
def train_one(gcm, split):
    p = paths_for(gcm, split['name'])
    run_dir          = p['run_dir']
    h5_hist_hybrid   = p['h5_hist_hybrid']
    h5_future_hybrid = p['h5_future_hybrid']
    norm_path        = p['norm_path']
    test_source      = p['test_source']

    print(f'\n\n========== {gcm} / {split["name"]} ==========')
    print(f'  RUN_DIR     : {run_dir}')
    print(f'  test_source : {test_source}')

    if folder_complete(p['train_files']):
        print(f'  SKIP: all expected files present in {run_dir}')
        return

    if not h5_hist_hybrid.exists():
        print(f'  SKIP: hist hybrid h5 not found: {h5_hist_hybrid}')
        return
    if not norm_path.exists():
        print(f'  SKIP: norm file not found: {norm_path}')
        return
    if test_source == 'future' and not h5_future_hybrid.exists():
        print(f'  SKIP: future hybrid h5 not found: {h5_future_hybrid}')
        return
    if not STATIC_PATH.exists():
        print(f'  SKIP: static_features.npz not found: {STATIC_PATH}')
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / 'train.log', f'spectra.{gcm}.{split["name"]}')

    torch.manual_seed(SEED); np.random.seed(SEED)

    logger.info(f'GCM       : {gcm}')
    logger.info(f'SPLIT     : {split["name"]}')
    logger.info(f'H5 hist   : {h5_hist_hybrid}')
    if test_source == 'future':
        logger.info(f'H5 future : {h5_future_hybrid}')
    logger.info(f'Norm      : {norm_path}')
    logger.info(f'Train     : {split["train_years"][0]}-{split["train_years"][-1]+1} '
                f'({len(split["train_years"])})')
    logger.info(f'Val       : {split["val_years"][0]}-{split["val_years"][-1]+1} '
                f'({len(split["val_years"])})')
    logger.info(f'Test      : {split["test_years"][0]}-{split["test_years"][-1]+1} '
                f'({len(split["test_years"])}) source={test_source}')
    logger.info(f'Device    : {DEVICE}')
    logger.info(f'HP        : {HP}')

    # ── Static metadata + features ──────────────────────────────────────────
    meta   = load_static_metadata(str(h5_hist_hybrid))
    static = load_static_features(str(STATIC_PATH))
    n_forc_nodes = meta['n_nodes_roi']
    n_input_T    = meta['n_snapshots']
    n_horizons   = meta['forecast_horizon_h']
    n_gauges     = meta['n_gauges']

    forc_ei = torch.from_numpy(meta['edge_index']).long()
    forc_A  = build_norm_adjacency_dense(forc_ei, n_forc_nodes).to(DEVICE)
    stat_ei = torch.from_numpy(static['edge_index']).long()
    stat_A  = build_norm_adjacency(stat_ei, len(static['node_lat'])).to(DEVICE)

    # ── Station / static features (verbatim from NCEP train script) ─────────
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

    # ── Datasets (per-(GCM, split)) ─────────────────────────────────────────
    ds_kw = dict(node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    train_ds = SpectraHybridDataset('train',
                                    h5_path=h5_hist_hybrid, norm_path=norm_path,
                                    years=split['train_years'], **ds_kw)
    val_ds   = SpectraHybridDataset('val',
                                    h5_path=h5_hist_hybrid, norm_path=norm_path,
                                    years=split['val_years'],   **ds_kw)
    h5_test  = h5_future_hybrid if test_source == 'future' else h5_hist_hybrid
    test_ds  = SpectraHybridDataset('test',
                                    h5_path=h5_test, norm_path=norm_path,
                                    years=split['test_years'],  **ds_kw)
    logger.info(f'Samples   : train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}')

    train_loader = DataLoader(train_ds, batch_size=HP['batch_size'], shuffle=True,
                              num_workers=NUM_WORKERS, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=HP['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=HP['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)

    # ── Model (NCEP production constructor — no ablation flags) ─────────────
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
    logger.info(f'Model     : SPECTRA-Hybrid-Prob params={model.count_parameters():,}')

    # ── Loss / optimizer / scheduler ────────────────────────────────────────
    norm = np.load(str(norm_path))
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
        optimizer,
        lr_lambda=lr_lambda_factory(HP['warmup_epochs'], HP['max_epochs'], min_lr_ratio))

    # ── HP record ───────────────────────────────────────────────────────────
    with open(run_dir / 'hp.txt', 'w') as fh:
        fh.write(f'GCM={gcm}\nSPLIT={split["name"]}\nTEST_SOURCE={test_source}\n\n')
        for k, v in HP.items():
            fh.write(f'{k} = {v}\n')

    # ── Training loop (verbatim contract from NCEP train script) ────────────
    csv_path = run_dir / 'epoch_log.csv'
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

        logger.info(f'Epoch {epoch:3d}  lr={lr:.2e}  b={beta_now:.2e}  '
                    f'TRAIN rmse={tr_m["rmse"]:.4f} sy={tr_l["sigma_y_mean"]:.4f} '
                    f'L_kl={tr_l["L_kl"]:.2f}  '
                    f'VAL rmse={va_m["rmse"]:.4f} sy={va_l["sigma_y_mean"]:.4f} '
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
                    'sigma_y_mean': va_l['sigma_y_mean'],
                    'gcm': gcm, 'split': split['name']},
                   run_dir / 'last_model.pt')

        # Periodic sample-median val RMSE (honest selection metric)
        do_sample_eval = (epoch % HP['sample_eval_every'] == 0) or (epoch == HP['max_epochs'])
        if HP['select_on_sample'] and do_sample_eval:
            sm_rmse = sample_median_val_rmse(model, val_loader, DEVICE,
                                             n_samples=HP['n_samples_running'])
            logger.info(f'  sample-median val RMSE (N={HP["n_samples_running"]}): '
                        f'{sm_rmse:.4f}   (posterior val RMSE: {va_m["rmse"]:.4f}   '
                        f'gap: {sm_rmse - va_m["rmse"]:+.4f})')
            selection_metric = sm_rmse
        else:
            selection_metric = va_m['rmse']

        if selection_metric < best_val:
            best_val = selection_metric; epochs_no_imp = 0
            torch.save({'epoch': epoch, 'state': model.state_dict(),
                        'val_rmse': va_m['rmse'],
                        'val_sample_median_rmse': selection_metric,
                        'beta_kl': beta_now,
                        'sigma_y_mean': va_l['sigma_y_mean'],
                        'gcm': gcm, 'split': split['name']},
                       run_dir / 'best_model.pt')
            tag = 'sample-median' if HP['select_on_sample'] and do_sample_eval else 'posterior'
            logger.info(f'  * new best val RMSE ({tag}) = {selection_metric:.4f}')
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= HP['early_stop_patience']:
                logger.info(f'Early stopping at epoch {epoch}')
                break

    # ── Final probabilistic eval ────────────────────────────────────────────
    logger.info(f'\nFinal eval using best_model.pt - drawing {HP["n_samples_eval"]} '
                f'joint prior samples per batch')
    ckpt = torch.load(run_dir / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])

    tail_thr_np = norm['tail_threshold'].astype(np.float64)
    gauge_ids   = meta['gauge']['gauge_id']
    gauge_names = meta['gauge']['name']

    for split_name, loader in [('val', val_loader), ('test', test_loader)]:
        P_samples, O, T, S = collect_samples(model, loader, DEVICE,
                                             n_samples=HP['n_samples_eval'])
        P_median = np.median(P_samples, axis=0)

        np.savez_compressed(run_dir / f'{split_name}_preds.npz',
                            P_median=P_median,
                            P_samples=P_samples.astype(np.float32),
                            O=O, T=T, S=S,
                            tail_threshold=tail_thr_np,
                            gauge_ids=gauge_ids.astype(str),
                            gauge_names=gauge_names.astype(str))

        per_gauge  = compute_per_gauge_table(P_median, O, gauge_ids, gauge_names, tail_thr_np)
        per_season = compute_per_season_table(P_median, O, S)
        write_csv(per_gauge,  run_dir / f'{split_name}_per_gauge.csv')
        write_csv(per_season, run_dir / f'{split_name}_per_season.csv')

        P_med_srg = P_median - T; O_srg = O - T
        per_gauge_srg  = compute_per_gauge_table(P_med_srg, O_srg, gauge_ids, gauge_names, tail_thr_np)
        per_season_srg = compute_per_season_table(P_med_srg, O_srg, S)
        write_csv(per_gauge_srg,  run_dir / f'{split_name}_per_gauge_surge.csv')
        write_csv(per_season_srg, run_dir / f'{split_name}_per_season_surge.csv')

        prob_rows = compute_prob_per_gauge(P_samples, O, gauge_ids, gauge_names)
        write_csv(prob_rows, run_dir / f'{split_name}_probabilistic.csv')

        if '8518750' in gauge_ids:
            bi = int(np.where(gauge_ids == '8518750')[0][0])
            b_st = per_gauge[bi]; b_sr = per_gauge_srg[bi]; b_pr = prob_rows[bi]
            logger.info(f'\n{split_name.upper()} Battery (8518750):')
            logger.info(f'  STORM TIDE  rmse={b_st["rmse"]:.4f}  bias={b_st["bias"]:+.4f}  '
                        f'NSE={b_st["nse"]:.3f}')
            logger.info(f'  SURGE       rmse={b_sr["rmse"]:.4f}  NSE={b_sr["nse"]:.3f}')
            logger.info(f'  PROB        CRPS={b_pr["crps"]:.4f}  cov90={b_pr["coverage_90"]:.3f}')

    logger.info(f'\nAll outputs written to {run_dir}')
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


# =============================================================================
# DISPATCH
# =============================================================================
def main():
    n_splits = len(SPLITS)
    n_total  = len(GCMS) * n_splits

    task_id = os.environ.get('SLURM_ARRAY_TASK_ID')
    if task_id is not None:
        i = int(task_id)
        if not (0 <= i < n_total):
            raise SystemExit(f'SLURM_ARRAY_TASK_ID={i} out of range [0,{n_total-1}]')
        gcm   = GCMS[i // n_splits]
        split = SPLITS[i % n_splits]
        print(f'Array task {i}/{n_total-1}: {gcm} / {split["name"]}')
        train_one(gcm, split)
        print(f'\nArray task {i} complete.')
    else:
        print(f'Training matrix: {len(GCMS)} GCMs x {n_splits} splits = '
              f'{n_total} runs (GCM-outer, split-inner)')
        for gcm in GCMS:
            for split in SPLITS:
                train_one(gcm, split)
        print('\nAll training runs complete.')


if __name__ == '__main__':
    main()
