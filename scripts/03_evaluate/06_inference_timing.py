"""
06_inference_timing.py
======================
Measure test-set inference time for each finished (gcm, split) run and
NCEP final. Reports total wall time, per-sample latency, throughput,
and PACT-style per-year-station time.

Methodology:
  - Warmup: first 5 batches discarded (CUDA compilation, cuDNN autotuning).
  - CUDA sync before start/stop timers (accurate timing on GPU).
  - Two measurements per split:
      MODEL-ONLY : forward + sampling only (batches pre-fetched to device)
      END-TO-END : includes h5 read + normalization (data loader in the loop)
  - n_samples = 50 (production probabilistic emulation setting)
  - batch size = HP['batch_size'] (matches training/eval batch size)

Output: writes {run_dir}/inference_time.csv per run and prints a summary.
Also produces a combined ./figures_gauge_maps/inference_time_summary.csv
covering all measured runs.
"""
import os
import sys
import time
import csv
import platform
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from spectra import paths



# =============================================================================
# CONFIG
# =============================================================================
INCLUDE_GCM_RUNS      = False
INCLUDE_EXPLICIT_DIRS = True

GCMS_TO_EVAL   = ['MPI', 'AWI', 'MRI', 'BCC', 'MIROC', 'CNRM', 'IPSL']
SPLITS_TO_EVAL = ['future_period', 'past_only']

EXPLICIT_RUN_DIRS = [
    (paths.OUTPUT_DIR / 'spectra_ncep'),
]

N_WARMUP_BATCHES = 5
N_SAMPLES_EVAL   = 50

HP = dict(
    d_model         = 64,
    n_sage_layers_f = 2,
    n_sage_layers_s = 2,
    n_heads         = 4,
    n_trf_layers    = 1,
    n_stat_attn     = 1,
    d_z             = 32,
    dropout         = 0.05,
    batch_size      = 256,
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))

SUMMARY_CSV = paths.OUTPUT_DIR / 'inference_timing/inference_time_summary.csv'


# =============================================================================
# HARDWARE FINGERPRINT
# =============================================================================
def hardware_info():
    info = dict(
        device=str(DEVICE),
        cuda_available=torch.cuda.is_available(),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        cpu_count=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)),
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        hostname=platform.node(),
    )
    return info


# =============================================================================
# TIMER
# =============================================================================
def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_forward_only(model, batches_on_device, n_samples):
    """Time N_forward passes on pre-loaded batches — model-only latency."""
    model.eval()
    cuda_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in batches_on_device:
            _ = model.sample(batch, n_samples=n_samples)
    cuda_sync()
    return time.perf_counter() - t0


def time_end_to_end(model, loader, n_samples, device):
    """Time full pipeline: h5 read + norm + forward, all in the loop."""
    model.eval()
    cuda_sync()
    t0 = time.perf_counter()
    n_batches = 0
    n_samples_seen = 0
    with torch.no_grad():
        for batch in loader:
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            _ = model.sample(batch, n_samples=n_samples)
            n_batches += 1
            n_samples_seen += batch['target_storm'].size(0)
    cuda_sync()
    return time.perf_counter() - t0, n_samples_seen, n_batches


# =============================================================================
# BUILD MODEL FOR A GIVEN RUN
# =============================================================================
def build_model_from_run(run_dir, is_ncep):
    from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
    from spectra.emulator import SpectraHybridProbEmulator

    if is_ncep:
        from spectra.datasets_ncep import (SpectraHybridDataset,
                                             load_static_metadata, load_static_features,
                                             H5_PATH, NORM_PATH, STATIC_PATH)
        meta   = load_static_metadata(H5_PATH)
        static = load_static_features(STATIC_PATH)
        return _finish_build(run_dir, meta, static, SpectraHybridDataset,
                             build_norm_adjacency, build_norm_adjacency_dense,
                             SpectraHybridProbEmulator, is_ncep=True)
    else:
        from spectra.datasets_gcm import (SpectraHybridDataset,
                                                 load_static_metadata, load_static_features)
        from spectra.config import BASE_DIR
        # meta path is per-GCM — caller supplies h5 path
        return SpectraHybridDataset, load_static_metadata, load_static_features, \
               build_norm_adjacency, build_norm_adjacency_dense, SpectraHybridProbEmulator, BASE_DIR


def _finish_build(run_dir, meta, static, SpectraHybridDataset,
                  build_norm_adjacency, build_norm_adjacency_dense,
                  SpectraHybridProbEmulator, is_ncep, h5_hybrid=None,
                  norm_path=None, split=None):
    n_forc_nodes = meta['n_nodes_roi']
    n_input_T    = meta['n_snapshots']
    n_horizons   = meta['forecast_horizon_h']
    n_gauges     = meta['n_gauges']

    forc_ei = torch.from_numpy(meta['edge_index']).long()
    forc_A  = build_norm_adjacency_dense(forc_ei, n_forc_nodes).to(DEVICE)
    stat_ei = torch.from_numpy(static['edge_index']).long()
    stat_A  = build_norm_adjacency(stat_ei, len(static['node_lat'])).to(DEVICE)

    g = meta['gauge']
    lat_n = (g['lat'] - g['lat'].mean()) / (np.ptp(g['lat']) / 2 + 1e-6)
    lon_n = (g['lon'] - g['lon'].mean()) / (np.ptp(g['lon']) / 2 + 1e-6)
    M2_A_n = (g['M2_amplitude'] - np.nanmean(g['M2_amplitude'])) / (np.nanstd(g['M2_amplitude']) + 1e-6)
    logd    = np.log1p(np.maximum(static['gauge_depth'], 0))
    depth_n = (logd - logd.mean()) / (logd.std() + 1e-6)
    sh   = static['gauge_shelf50_dist']
    sh_n = (sh - np.nanmean(sh)) / (np.nanstd(sh) + 1e-6)
    gr   = static['gauge_depth_grad']
    gr_n = (gr - gr.mean()) / (gr.std() + 1e-6)
    station_meta = np.stack([
        lat_n, lon_n, np.nan_to_num(M2_A_n),
        ], axis=1).astype(np.float32)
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

    model = SpectraHybridProbEmulator(
        d_forc_in=5, d_stat_in=static_feat.shape[1], d_station=station_meta.shape[1],
        d_model=HP['d_model'], n_sage_layers_f=HP['n_sage_layers_f'],
        n_sage_layers_s=HP['n_sage_layers_s'], n_heads=HP['n_heads'],
        n_trf_layers=HP['n_trf_layers'], n_stat_attn=HP['n_stat_attn'],
        d_z=HP['d_z'], n_input_times=n_input_T, n_horizons=n_horizons,
        n_gauges=n_gauges, dropout=HP['dropout'], use_heteroscedastic=False,
    ).to(DEVICE)
    model.set_static(forc_A, stat_A, station_meta_t, static_feat_t)

    ckpt = torch.load(run_dir / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])
    return model, meta, SpectraHybridDataset


# =============================================================================
# RUN LOOP
# =============================================================================
def build_test_loader_gcm(gcm, split_name, meta_hybrid=False):
    from spectra.config import SPLITS, paths_for
    from spectra.datasets_gcm import (SpectraHybridDataset,
                                             load_static_metadata, load_static_features)
    from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
    from spectra.emulator import SpectraHybridProbEmulator
    from spectra.config import BASE_DIR

    split = next(s for s in SPLITS if s['name'] == split_name)
    p = paths_for(gcm, split_name)
    run_dir          = p['run_dir']
    h5_hist_hybrid   = p['h5_hist_hybrid']
    h5_future_hybrid = p['h5_future_hybrid']
    norm_path        = p['norm_path']
    test_source      = p['test_source']

    if not (run_dir / 'best_model.pt').exists() or not h5_hist_hybrid.exists():
        return None
    if not norm_path.exists():
        return None
    if test_source == 'future' and not h5_future_hybrid.exists():
        return None

    meta = load_static_metadata(str(h5_hist_hybrid))
    static = load_static_features(str(BASE_DIR / 'static_features.npz'))
    model, meta, _ = _finish_build(run_dir, meta, static, SpectraHybridDataset,
                                   build_norm_adjacency, build_norm_adjacency_dense,
                                   SpectraHybridProbEmulator, is_ncep=False,
                                   h5_hybrid=h5_hist_hybrid, norm_path=norm_path,
                                   split=split)

    h5_test = h5_future_hybrid if test_source == 'future' else h5_hist_hybrid
    ds_kw = dict(node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    test_ds = SpectraHybridDataset('test',
                                   h5_path=h5_test, norm_path=norm_path,
                                   years=split['test_years'], **ds_kw)
    loader = DataLoader(test_ds, batch_size=HP['batch_size'], shuffle=False,
                        num_workers=0)
    n_years = len(split['test_years'])
    n_gauges = meta['n_gauges']
    return model, loader, test_ds, run_dir, n_years, n_gauges


def build_test_loader_ncep(run_dir):
    from spectra.datasets_ncep import (SpectraHybridDataset,
                                         load_static_metadata, load_static_features,
                                         H5_PATH, NORM_PATH, STATIC_PATH,
                                         TEST_YEARS)
    from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
    from spectra.emulator import SpectraHybridProbEmulator

    if not (run_dir / 'best_model.pt').exists():
        return None
    meta = load_static_metadata(H5_PATH)
    static = load_static_features(STATIC_PATH)
    model, meta, _ = _finish_build(run_dir, meta, static, SpectraHybridDataset,
                                   build_norm_adjacency, build_norm_adjacency_dense,
                                   SpectraHybridProbEmulator, is_ncep=True)
    test_ds = SpectraHybridDataset('test',
                                   node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    loader = DataLoader(test_ds, batch_size=HP['batch_size'], shuffle=False,
                        num_workers=0)
    n_years = len(TEST_YEARS)
    n_gauges = meta['n_gauges']
    return model, loader, test_ds, run_dir, n_years, n_gauges


# =============================================================================
# PER-RUN MEASUREMENT
# =============================================================================
def measure_run(label, bundle, hardware):
    model, loader, test_ds, run_dir, n_years, n_gauges = bundle
    N = len(test_ds)
    n_year_station = n_years * n_gauges

    print(f'\n=== {label} ===  N={N}  n_years={n_years}  n_gauges={n_gauges}')

    # ── Warmup ────────────────────────────────────────────────────────────
    warm_iter = iter(loader)
    warm_batches = []
    for _ in range(N_WARMUP_BATCHES):
        try:
            b = next(warm_iter)
            for k, v in b.items():
                if isinstance(v, torch.Tensor):
                    b[k] = v.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                _ = model.sample(b, n_samples=N_SAMPLES_EVAL)
        except StopIteration:
            break
    cuda_sync()
    print(f'  Warmup: {N_WARMUP_BATCHES} batches done')

    # ── Measurement 1: end-to-end (data loading + forward) ────────────────
    e2e_time, n_e2e, n_batches = time_end_to_end(
        model, loader, N_SAMPLES_EVAL, DEVICE)
    print(f'  END-TO-END : {e2e_time:.2f} s  '
          f'({n_e2e} samples, {n_batches} batches)')

    # ── Measurement 2: model-only (all batches pre-fetched) ───────────────
    print(f'  Prefetching batches for model-only timing...')
    batches_on_device = []
    for batch in loader:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(DEVICE, non_blocking=True)
        batches_on_device.append(batch)
    cuda_sync()
    model_time = time_forward_only(model, batches_on_device, N_SAMPLES_EVAL)
    print(f'  MODEL-ONLY : {model_time:.2f} s  '
          f'({N} samples, {len(batches_on_device)} batches)')

    # ── Derived metrics ────────────────────────────────────────────────────
    e2e_per_sample     = e2e_time / max(N, 1) * 1000                 # ms/sample
    model_per_sample   = model_time / max(N, 1) * 1000
    e2e_throughput     = N / e2e_time
    model_throughput   = N / model_time
    # PACT reports per-year-station. Total time / n_years / n_gauges.
    e2e_per_year_stn   = e2e_time / max(n_year_station, 1)
    model_per_year_stn = model_time / max(n_year_station, 1)

    print(f'  --- Derived ---')
    print(f'  E2E per-sample    : {e2e_per_sample:.2f} ms')
    print(f'  Model per-sample  : {model_per_sample:.2f} ms')
    print(f'  E2E throughput    : {e2e_throughput:.0f} samples/s')
    print(f'  Model throughput  : {model_throughput:.0f} samples/s')
    print(f'  E2E per-year-stn  : {e2e_per_year_stn:.4f} s   (PACT-style)')
    print(f'  Model per-year-stn: {model_per_year_stn:.4f} s')

    row = dict(
        label              = label,
        n_test             = N,
        n_years            = n_years,
        n_gauges           = n_gauges,
        n_samples_ensemble = N_SAMPLES_EVAL,
        batch_size         = HP['batch_size'],
        device             = hardware['device'],
        gpu_name           = hardware['gpu_name'],
        cpu_count          = hardware['cpu_count'],
        e2e_total_s        = round(e2e_time, 3),
        model_total_s      = round(model_time, 3),
        e2e_per_sample_ms  = round(e2e_per_sample, 4),
        model_per_sample_ms= round(model_per_sample, 4),
        e2e_throughput_sps = round(e2e_throughput, 1),
        model_throughput_sps=round(model_throughput, 1),
        e2e_per_year_stn_s = round(e2e_per_year_stn, 6),
        model_per_year_stn_s=round(model_per_year_stn, 6),
    )

    # Per-run CSV
    with open(run_dir / 'inference_time.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader(); w.writerow(row)

    return row


# =============================================================================
# MAIN
# =============================================================================
def main():
    hardware = hardware_info()
    print('Hardware:')
    for k, v in hardware.items():
        print(f'  {k}: {v}')

    all_rows = []

    if INCLUDE_GCM_RUNS:
        for gcm in GCMS_TO_EVAL:
            for split_name in SPLITS_TO_EVAL:
                label = f'{gcm}_{split_name}'
                try:
                    bundle = build_test_loader_gcm(gcm, split_name)
                    if bundle is None:
                        print(f'\n=== {label} ===  SKIP (missing data)')
                        continue
                    row = measure_run(label, bundle, hardware)
                    all_rows.append(row)
                    del bundle
                    torch.cuda.empty_cache()
                except Exception as e:
                    import traceback; traceback.print_exc()
                    print(f'  ERROR on {label}: {type(e).__name__}: {e}')

    if INCLUDE_EXPLICIT_DIRS:
        for rd in EXPLICIT_RUN_DIRS:
            label = rd.name
            try:
                bundle = build_test_loader_ncep(rd)
                if bundle is None:
                    print(f'\n=== {label} ===  SKIP (missing data)')
                    continue
                row = measure_run(label, bundle, hardware)
                all_rows.append(row)
                del bundle
                torch.cuda.empty_cache()
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f'  ERROR on {label}: {type(e).__name__}: {e}')

    if all_rows:
        with open(SUMMARY_CSV, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader(); w.writerows(all_rows)
        print(f'\nSummary written to {SUMMARY_CSV.resolve()}')

    print('\nDone.')


if __name__ == '__main__':
    main()
