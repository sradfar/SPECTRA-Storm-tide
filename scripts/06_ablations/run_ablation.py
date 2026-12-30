"""
run_ablation.py
===============
Single-task runner for the SPECTRA-Hybrid-Prob ablation study.

Each SLURM array task picks one ablation from ABLATIONS, configures HP and
model, trains for FIXED_EPOCHS (300) — no early stopping so all runs
get equal training budget for fair comparison — then runs the standard
sample-based eval.

Usage
-----
    SLURM_ARRAY_TASK_ID=0 python run_ablation.py     # baseline
    SLURM_ARRAY_TASK_ID=5 python run_ablation.py     # ablation #5
    python run_ablation.py baseline                  # by name on CLI
    python run_ablation.py --list                    # list ablations

Outputs
-------
For each task:
    {RUN_ROOT}/{ablation_name}/
        epoch_log.csv
        train.log
        best_model.pt          (best 100-epoch val_rmse)
        val_per_gauge.csv
        test_per_gauge.csv
        val_probabilistic.csv
        test_probabilistic.csv
        final_metrics.json     (key headline numbers for aggregation)
"""
import os
import sys
import time
import csv
import json
import logging
import copy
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

# Reuse helpers from training script
from spectra.training import (
    MetricAccumulator,
    _metrics_from_arrays, _peak_and_tail_metrics,
    compute_per_gauge_table, compute_per_season_table, write_csv,
    fair_crps, coverage_and_sharpness, pit_values, compute_prob_per_gauge,
    run_epoch, collect_samples, lr_lambda_factory, kl_anneal,
)
from spectra import paths


# =============================================================================
# CONFIG
# =============================================================================
RUN_ROOT      = paths.OUTPUT_DIR / 'ablations'
FIXED_EPOCHS  = 300      # same budget for every ablation — no early stopping
SEED          = 42
NUM_WORKERS   = 0
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))


# Shared baseline HP — every ablation starts from here and overrides specific keys
BASE_HP = dict(
    d_model         = 64,
    n_sage_layers_f = 2,
    n_sage_layers_s = 2,
    n_heads         = 4,
    n_trf_layers    = 2,
    n_stat_attn     = 1,
    d_z             = 32,
    dropout         = 0.05,
    lr              = 4e-3,
    weight_decay    = 1e-5,
    batch_size      = 384,
    warmup_epochs   = 10,
    min_lr          = 1e-6,
    grad_clip       = 1.0,
    lambda_tail     = 1.5,
    lambda_slope    = 0.5,
    beta_kl         = 1e-3,
    kl_warmup_epochs= 10,
    prior_mix_prob  = 0.3,
    n_samples_eval  = 50,
    # Ablation-only convenience flags (handled in runner, not in model)
    zero_m2_phasor  = False,         # zero out the M2 phasor input
    single_snapshot = False,         # use only t=0 (last) snapshot
    station_meta_dims = None,        # None = full 8; integer = slice to first N dims
    # Model ablation flags (forwarded into model __init__)
    use_tide_reattach    = True,
    use_static_encoder   = True,
    use_latent_z         = True,
    use_heteroscedastic  = True,
)


# =============================================================================
# ABLATION LIST — single source of truth
# =============================================================================
ABLATIONS = [
    # ── Reference (Table 7/8 reference: input-dependent sigma, lt=1.5, batch 384)
    ('baseline',                {}),

    # ── Table 7: single-component ablations ─────────────────────────────────
    ('no_hybrid_tide',          {'use_tide_reattach': False}),
    ('single_snapshot',         {'single_snapshot': True}),
    ('no_prior_mixing',         {'prior_mix_prob': 0.0}),
    ('no_m2_phasor',            {'zero_m2_phasor': True}),
    ('no_static_encoder',       {'use_static_encoder': False}),
    ('n_stat_attn_2',           {'n_stat_attn': 2}),
    ('n_trf_layers_1',          {'n_trf_layers': 1}),
    ('n_trf_layers_3',          {'n_trf_layers': 3}),
    ('d_z_8',                   {'d_z': 8}),
    ('d_z_64',                  {'d_z': 64}),
    ('no_slope_loss',           {'lambda_slope': 0.0}),
    ('prior_mix_0.5',           {'prior_mix_prob': 0.5}),
    ('prior_mix_0.7',           {'prior_mix_prob': 0.7}),
    ('no_tail_loss',            {'lambda_tail': 0.0}),
    ('d_model_128',             {'d_model': 128}),

    # ── Table 8: lambda_tail sweep (0.0 = no_tail_loss, 1.5 = baseline) ─────
    ('lambda_tail_0.5',         {'lambda_tail': 0.5}),
    ('lambda_tail_1.0',         {'lambda_tail': 1.0}),
    ('lambda_tail_3.0',         {'lambda_tail': 3.0}),

    # ── Batch-size paragraph ─────────────────────────────────────────────────
    ('batch_size_256',          {'batch_size': 256}),
    ('batch_size_384',          {'batch_size': 384}),

    # ── Tables 9-10: predictive-scale + auxiliary-loss interaction ──────────
    ('no_heteroscedastic',      {'use_heteroscedastic': False}),
    ('no_heteros_lambda_tail_1.0', {'use_heteroscedastic': False, 'lambda_tail': 1.0}),
    ('no_heteros_no_slope_loss',   {'use_heteroscedastic': False, 'lambda_slope': 0.0}),

    # ── Table 11: decoder components under scalar scale, lt=1.0, batch 256 ──
    ('final',  {'use_heteroscedastic': False, 'lambda_tail': 1.0,
                 'lambda_slope': 0.5, 'batch_size': 256}),
    ('combo01',  {'use_heteroscedastic': False, 'station_meta_dims': 3,
                 'lambda_tail': 1.0, 'lambda_slope': 0.5, 'batch_size': 256}),
    ('combo03',  {'use_heteroscedastic': False, 'use_latent_z': False,
                 'lambda_tail': 1.0, 'lambda_slope': 0.5, 'batch_size': 256}),
    ('final',   {'use_heteroscedastic': False, 'use_latent_z': False,
                 'n_stat_attn': 0, 'station_meta_dims': 3,
                 'lambda_tail': 1.0, 'lambda_slope': 0.5, 'batch_size': 256}),
    ('combo04',  {'use_heteroscedastic': False, 'station_meta_dims': 3,
                 'lambda_tail': 3.0, 'lambda_slope': 0.0, 'batch_size': 256}),
    ('combo05',  {'use_heteroscedastic': False, 'lambda_tail': 3.0,
                 'lambda_slope': 0.0, 'batch_size': 256}),
    ('final',  {'use_heteroscedastic': False, 'station_meta_dims': 3,
                 'lambda_tail': 3.0, 'lambda_slope': 0.0, 'batch_size': 256,
                 'n_trf_layers': 1}),
    ('combo07',  {'use_heteroscedastic': False, 'lambda_tail': 3.0,
                 'lambda_slope': 0.0, 'batch_size': 256, 'n_trf_layers': 1}),
    ('combo08',  {'use_heteroscedastic': False, 'station_meta_dims': 3,
                 'lambda_tail': 3.0, 'lambda_slope': 0.0, 'batch_size': 256,
                 'n_stat_attn': 2}),
    ('combo09',  {'use_heteroscedastic': False, 'lambda_tail': 3.0,
                 'lambda_slope': 0.0, 'batch_size': 256, 'n_stat_attn': 2}),
    ('combo10',  {'use_heteroscedastic': False, 'station_meta_dims': 3,
                 'lambda_tail': 3.0, 'lambda_slope': 0.0, 'batch_size': 256,
                 'n_stat_attn': 2, 'n_trf_layers': 1}),
    ('combo11',  {'use_heteroscedastic': False, 'lambda_tail': 3.0,
                 'lambda_slope': 0.0, 'batch_size': 256, 'n_stat_attn': 2,
                 'n_trf_layers': 1}),
]


# =============================================================================
# UTILS — batch patching for runtime-only ablations
# =============================================================================
def patch_batch_inplace(batch, hp):
    """Apply runtime data ablations: zero M2 phasor, slice to single snapshot."""
    if hp['zero_m2_phasor']:
        batch['m2_phasor'] = torch.zeros_like(batch['m2_phasor'])
    if hp['single_snapshot']:
        # forcing: [B, T, N, F] → [B, 1, N, F]   keep only t=0 (last) snapshot
        batch['forcing'] = batch['forcing'][:, -1:, :, :].contiguous()


# Wrap run_epoch / collect_samples to apply batch patching transparently
def run_epoch_patched(model, loader, criterion, optimizer, device, is_train,
                      grad_clip, beta_kl_current, hp):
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
            patch_batch_inplace(batch, hp)
            out = model(batch, use_posterior=True)
            storm_pred = out['storm_tide_pred']
            storm_true = batch['target_storm'].transpose(1, 2)
            total, info = criterion(out, storm_true)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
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


def collect_samples_patched(model, loader, device, n_samples, hp):
    model.eval()
    samps, Os, Ts, Ss = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            patch_batch_inplace(batch, hp)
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


def setup_logger(log_path):
    logger = logging.getLogger(f'ablation-{os.getpid()}')
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(log_path); fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); logger.addHandler(sh)
    return logger


# =============================================================================
# MAIN PER-ABLATION TRAINING
# =============================================================================
def run_one_ablation(name, override):
    hp = copy.deepcopy(BASE_HP)
    hp.update(override)

    run_dir = RUN_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir / 'train.log')
    torch.manual_seed(SEED); np.random.seed(SEED)

    logger.info(f'═══ ABLATION: {name} ═══')
    logger.info(f'Override: {override}')
    logger.info(f'Device  : {DEVICE}')
    logger.info(f'Run dir : {run_dir}')

    # ── Static metadata + features ───────────────────────────────────────────
    meta   = load_static_metadata(H5_PATH)
    static = load_static_features(STATIC_PATH)
    n_forc_nodes = meta['n_nodes_roi']
    n_input_T    = meta['n_snapshots']
    n_horizons   = meta['forecast_horizon_h']
    n_gauges     = meta['n_gauges']

    # Single-snapshot ablation: model expects n_input_times=1
    if hp['single_snapshot']:
        n_input_T = 1

    forc_ei = torch.from_numpy(meta['edge_index']).long()
    forc_A  = build_norm_adjacency_dense(forc_ei, n_forc_nodes).to(DEVICE)
    stat_ei = torch.from_numpy(static['edge_index']).long()
    stat_A  = build_norm_adjacency(stat_ei, len(static['node_lat'])).to(DEVICE)

    # ── Station meta (full 8 dims, then optionally slice) ───────────────────
    g = meta['gauge']
    lat_n = (g['lat'] - g['lat'].mean()) / (np.ptp(g['lat']) / 2 + 1e-6)
    lon_n = (g['lon'] - g['lon'].mean()) / (np.ptp(g['lon']) / 2 + 1e-6)
    M2_A_n = (g['M2_amplitude'] - np.nanmean(g['M2_amplitude'])) / (np.nanstd(g['M2_amplitude']) + 1e-6)
    logd    = np.log1p(np.maximum(static['gauge_depth'], 0))
    depth_n = (logd - logd.mean()) / (logd.std() + 1e-6)
    sh      = static['gauge_shelf50_dist']
    sh_n    = (sh - np.nanmean(sh)) / (np.nanstd(sh) + 1e-6)
    gr      = static['gauge_depth_grad']
    gr_n    = (gr - gr.mean()) / (gr.std() + 1e-6)
    station_meta_full = np.stack([
        lat_n, lon_n,
        np.nan_to_num(M2_A_n),
        np.nan_to_num(g['M2_phase_sin']), np.nan_to_num(g['M2_phase_cos']),
        depth_n, np.nan_to_num(sh_n), gr_n,
    ], axis=1).astype(np.float32)

    if hp['station_meta_dims'] is not None:
        K = int(hp['station_meta_dims'])
        station_meta = station_meta_full[:, :K]
        logger.info(f'  station meta sliced to first {K} dims')
    else:
        station_meta = station_meta_full
    station_meta_t = torch.from_numpy(station_meta).to(DEVICE)

    # ── Static node features (6 dims) ───────────────────────────────────────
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

    train_loader = DataLoader(train_ds, batch_size=hp['batch_size'], shuffle=True,
                              num_workers=NUM_WORKERS, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=hp['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds,  batch_size=hp['batch_size'], shuffle=False,
                              num_workers=NUM_WORKERS)

    # ── Model ───────────────────────────────────────────────────────────────
    model = SpectraHybridProbEmulator(
        d_forc_in            = 5,
        d_stat_in            = static_feat.shape[1],
        d_station            = station_meta.shape[1],
        d_model              = hp['d_model'],
        n_sage_layers_f      = hp['n_sage_layers_f'],
        n_sage_layers_s      = hp['n_sage_layers_s'],
        n_heads              = hp['n_heads'],
        n_trf_layers         = hp['n_trf_layers'],
        n_stat_attn          = hp['n_stat_attn'],
        d_z                  = hp['d_z'],
        n_input_times        = n_input_T,
        n_horizons           = n_horizons,
        n_gauges             = n_gauges,
        dropout              = hp['dropout'],
        prior_mix_prob       = hp['prior_mix_prob'],
        use_tide_reattach    = hp['use_tide_reattach'],
        use_static_encoder   = hp['use_static_encoder'],
        use_latent_z         = hp['use_latent_z'],
        use_heteroscedastic  = hp['use_heteroscedastic'],
    ).to(DEVICE)
    model.set_static(forc_A, stat_A, station_meta_t, static_feat_t)
    logger.info(f'Model params: {model.count_parameters():,}')

    # ── Loss / optimizer ────────────────────────────────────────────────────
    norm = np.load(NORM_PATH)
    tail_thr_t = torch.from_numpy(norm['tail_threshold']).to(DEVICE)
    criterion = SpectraHetProbLoss(
        tail_threshold=tail_thr_t,
        lambda_tail=hp['lambda_tail'],
        lambda_slope=hp['lambda_slope'],
        beta_kl=hp['beta_kl'],
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    min_lr_ratio = hp['min_lr'] / hp['lr']
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_lambda_factory(hp['warmup_epochs'], FIXED_EPOCHS, min_lr_ratio))

    # ── Training loop (NO early stopping — fixed budget for fair comparison) ─
    csv_path = run_dir / 'epoch_log.csv'
    with open(csv_path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['epoch', 'lr', 'beta_kl',
                    'train_rmse', 'train_L_nll', 'train_L_kl', 'train_sigma_y_mean',
                    'val_rmse', 'val_L_nll', 'val_L_kl', 'val_sigma_y_mean',
                    'epoch_seconds'])

    best_val = float('inf')
    for epoch in range(1, FIXED_EPOCHS + 1):
        t0 = time.time()
        beta_now = kl_anneal(epoch, hp['kl_warmup_epochs'], hp['beta_kl'])
        tr_m, tr_l = run_epoch_patched(model, train_loader, criterion, optimizer,
                                        DEVICE, True,  hp['grad_clip'], beta_now, hp)
        va_m, va_l = run_epoch_patched(model, val_loader,   criterion, optimizer=None,
                                        device=DEVICE, is_train=False,
                                        grad_clip=hp['grad_clip'],
                                        beta_kl_current=beta_now, hp=hp)
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        dt = time.time() - t0

        logger.info(f'Epoch {epoch:3d}  lr={lr:.2e}  β={beta_now:.2e}  '
                    f'TRAIN rmse={tr_m["rmse"]:.4f} σy={tr_l["sigma_y_mean"]:.4f}  '
                    f'VAL rmse={va_m["rmse"]:.4f} σy={va_l["sigma_y_mean"]:.4f}  {dt:.1f}s')

        with open(csv_path, 'a', newline='') as fh:
            w = csv.writer(fh)
            w.writerow([epoch, f'{lr:.6e}', f'{beta_now:.6e}',
                        f'{tr_m["rmse"]:.6f}', f'{tr_l["L_nll"]:.6f}',
                        f'{tr_l["L_kl"]:.6f}', f'{tr_l["sigma_y_mean"]:.6f}',
                        f'{va_m["rmse"]:.6f}', f'{va_l["L_nll"]:.6f}',
                        f'{va_l["L_kl"]:.6f}', f'{va_l["sigma_y_mean"]:.6f}',
                        f'{dt:.1f}'])

        # Track best by posterior val rmse (cheap; sample-median is similar w/ prior mixing)
        if va_m['rmse'] < best_val:
            best_val = va_m['rmse']
            torch.save({'epoch': epoch, 'state': model.state_dict(),
                        'val_rmse': va_m['rmse'], 'hp': hp},
                       run_dir / 'best_model.pt')

    # ── Final eval: 50 samples, posterior median = sample median ────────────
    logger.info(f'Final eval: drawing {hp["n_samples_eval"]} prior samples')
    ckpt = torch.load(run_dir / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])

    tail_thr_np = norm['tail_threshold'].astype(np.float64)
    gauge_ids   = meta['gauge']['gauge_id']
    gauge_names = meta['gauge']['name']

    headline = {'ablation': name, 'override': override,
                'best_epoch': int(ckpt['epoch']),
                'best_val_rmse_posterior': float(ckpt['val_rmse'])}

    for split_name, loader in [('val', val_loader), ('test', test_loader)]:
        P_samples, O, T, S = collect_samples_patched(model, loader, DEVICE,
                                                      hp['n_samples_eval'], hp)
        P_median = np.median(P_samples, axis=0)

        # Storm-tide tables (point: median)
        per_gauge  = compute_per_gauge_table(P_median, O, gauge_ids, gauge_names, tail_thr_np)
        per_season = compute_per_season_table(P_median, O, S)
        write_csv(per_gauge,  run_dir / f'{split_name}_per_gauge.csv')
        write_csv(per_season, run_dir / f'{split_name}_per_season.csv')

        # Surge tables (subtract tide IF the model still produces surge)
        # When use_tide_reattach=False, P_median IS storm tide directly;
        # P_median - T is then "surge equivalent" for diagnostic comparison.
        P_med_srg = P_median - T; O_srg = O - T
        per_gauge_srg = compute_per_gauge_table(P_med_srg, O_srg, gauge_ids, gauge_names, tail_thr_np)
        write_csv(per_gauge_srg, run_dir / f'{split_name}_per_gauge_surge.csv')

        # Probabilistic
        prob_rows = compute_prob_per_gauge(P_samples, O, gauge_ids, gauge_names)
        write_csv(prob_rows, run_dir / f'{split_name}_probabilistic.csv')

        # Headline numbers for aggregation
        bi = int(np.where(gauge_ids == '8518750')[0][0])
        pact_gauges = {'Battery': '8518750', 'Boston': '8443970',
                       'Lewes': '8557380', 'CBBT': '8638901'}
        for g_name, gid in pact_gauges.items():
            idxs = np.where(gauge_ids == gid)[0]
            if len(idxs) == 0:
                continue
            i = int(idxs[0])
            r  = per_gauge_srg[i]
            pr = prob_rows[i]
            headline[f'{split_name}_{g_name}_rmse']    = r['rmse']
            headline[f'{split_name}_{g_name}_peak']    = r['peak_rmse']
            headline[f'{split_name}_{g_name}_nse']     = r['nse']
            headline[f'{split_name}_{g_name}_d']       = r['willmott_d']
            headline[f'{split_name}_{g_name}_crps']    = pr['crps']
            headline[f'{split_name}_{g_name}_cov50']   = pr['coverage_50']
            headline[f'{split_name}_{g_name}_cov90']   = pr['coverage_90']
            headline[f'{split_name}_{g_name}_sharp90'] = pr['sharpness_90']

        rmses_sr  = np.array([r['rmse'] for r in per_gauge_srg])
        crps_all  = np.array([r['crps'] for r in prob_rows])
        cov90_all = np.array([r['coverage_90'] for r in prob_rows])
        headline[f'{split_name}_49gauge_rmse_mean']     = float(np.nanmean(rmses_sr))
        headline[f'{split_name}_49gauge_rmse_median']   = float(np.nanmedian(rmses_sr))
        headline[f'{split_name}_49gauge_crps_mean']     = float(np.nanmean(crps_all))
        headline[f'{split_name}_49gauge_crps_median']   = float(np.nanmedian(crps_all))
        headline[f'{split_name}_49gauge_cov90_median']  = float(np.nanmedian(cov90_all))

    with open(run_dir / 'final_metrics.json', 'w') as fh:
        json.dump(headline, fh, indent=2, default=float)
    logger.info(f'═══ DONE: {name} ═══')


# =============================================================================
# DISPATCH
# =============================================================================
def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--list':
        for i, (n, ov) in enumerate(ABLATIONS):
            print(f'  {i:2d}  {n:24s}  {ov}')
        return

    if len(sys.argv) > 1:
        # By name on CLI
        name_arg = sys.argv[1]
        match = [(n, ov) for n, ov in ABLATIONS if n == name_arg]
        if not match:
            sys.exit(f'Unknown ablation: {name_arg}')
        name, override = match[0]
    else:
        task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))
        if task_id >= len(ABLATIONS):
            sys.exit(f'SLURM_ARRAY_TASK_ID={task_id} out of range '
                     f'(have {len(ABLATIONS)} ablations)')
        name, override = ABLATIONS[task_id]

    run_one_ablation(name, override)


if __name__ == '__main__':
    main()
