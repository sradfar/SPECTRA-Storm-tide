"""
compute_cost.py
===============
Transparent computational cost, separating
one-time training cost from per-use inference cost. CPU only (FLOPs do not
depend on the device). Nothing is overwritten.

For NCEP and the 7 GCM forcing grids (final architecture, scalar sigma_y):
  - inference GFLOPs per forecast sample = one 12-h, 49-gauge, 50-member
    ensemble, measured on a batch of 256 (the batch size used throughout);
  - training GFLOPs per training sample (posterior forward + backward with the
    training loss);
  - static-graph encoder: its sparse adjacency products are not seen by the
    FLOP counter, so they are added analytically (2 * nnz * d per layer, once
    per batch, x3 for training);
  - training wall time on the MiG 1g.10gb slice from each run's epoch_log.csv,
    and total training FLOPs = per-sample training FLOPs x training samples x
    epochs run (lower bound: excludes validation and in-training sampling).

Output: outputs/compute_cost/compute_cost.csv (+ printed table)
"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from spectra import paths

DL = paths.OUTPUT_DIR
OUT = DL / 'compute_cost'
GCMS = ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']
NCEP_RUN = 'spectra_ncep'
B = 256
K = 50
DEVICE = torch.device('cpu')


# ----------------------------------------------------------------------------
def count_flops(fn):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            fn()
        return float(fc.get_total_flops()), 'FlopCounterMode'
    except ImportError:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
            fn()
        return float(sum(e.flops for e in prof.key_averages())), 'torch.profiler'


def station_and_static(meta, static):
    g = meta['gauge']
    lat_n = (g['lat'] - g['lat'].mean()) / (np.ptp(g['lat']) / 2 + 1e-6)
    lon_n = (g['lon'] - g['lon'].mean()) / (np.ptp(g['lon']) / 2 + 1e-6)
    M2 = g['M2_amplitude']
    M2_n = (M2 - np.nanmean(M2)) / (np.nanstd(M2) + 1e-6)
    station_meta = np.stack([lat_n, lon_n, np.nan_to_num(M2_n)], axis=1).astype(np.float32)
    s_lat, s_lon = static['node_lat'], static['node_lon']
    s_dep, s_cd = static['node_depth'], static['node_coast_dist']
    s_sh, s_gr = static['node_shelf50_dist'], static['node_depth_grad']
    z = lambda x: (x - x.mean()) / (x.std() + 1e-6)
    s_logd = np.log1p(np.maximum(s_dep, 0))
    s_sh_imp = np.where(np.isnan(s_sh), np.nanmean(s_sh), s_sh)
    static_feat = np.stack([(s_lat - s_lat.mean()) / (np.ptp(s_lat) / 2 + 1e-6),
                            (s_lon - s_lon.mean()) / (np.ptp(s_lon) / 2 + 1e-6),
                            z(s_logd), z(s_cd), z(s_sh_imp), z(s_gr)], axis=1).astype(np.float32)
    return station_meta, static_feat


def build(source):
    """Model + one training batch + loss, final configuration with scalar sigma_y."""
    from torch.utils.data import DataLoader
    from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
    from spectra.emulator import SpectraHybridProbEmulator
    from spectra.losses import SpectraHetProbLoss
    from spectra.train_gcm import HP
    if source == 'NCEP':
        import spectra.datasets_ncep as dmod
        meta = dmod.load_static_metadata(dmod.H5_PATH)
        static = dmod.load_static_features(dmod.STATIC_PATH)
        ds = dmod.SpectraHybridDataset('train', node_lat=meta['node_lat'], node_lon=meta['node_lon'])
        norm_path = dmod.NORM_PATH
    else:
        import spectra.datasets_gcm as dmod
        from spectra.config import paths_for, BASE_DIR
        p = paths_for(source, 'past_only')
        meta = dmod.load_static_metadata(str(p['h5_hist_hybrid']))
        static = dmod.load_static_features(str(BASE_DIR / 'static_features.npz'))
        ds = dmod.SpectraHybridDataset('train', h5_path=p['h5_hist_hybrid'], norm_path=p['norm_path'],
                                       years=list(range(1979, 2001)),
                                       node_lat=meta['node_lat'], node_lon=meta['node_lon'])
        norm_path = p['norm_path']
    station_meta, static_feat = station_and_static(meta, static)
    n_forc = meta['n_nodes_roi']
    forc_A = build_norm_adjacency_dense(torch.from_numpy(meta['edge_index']).long(), n_forc)
    stat_A = build_norm_adjacency(torch.from_numpy(static['edge_index']).long(), len(static['node_lat']))
    model = SpectraHybridProbEmulator(
        d_forc_in=5, d_stat_in=static_feat.shape[1], d_station=station_meta.shape[1],
        d_model=HP['d_model'], n_sage_layers_f=HP['n_sage_layers_f'],
        n_sage_layers_s=HP['n_sage_layers_s'], n_heads=HP['n_heads'],
        n_trf_layers=HP['n_trf_layers'], n_stat_attn=HP['n_stat_attn'], d_z=HP['d_z'],
        n_input_times=meta['n_snapshots'], n_horizons=meta['forecast_horizon_h'],
        n_gauges=meta['n_gauges'], dropout=HP['dropout'], prior_mix_prob=HP['prior_mix_prob'],
        use_heteroscedastic=False)
    model.set_static(forc_A, stat_A, torch.from_numpy(station_meta), torch.from_numpy(static_feat))
    batch = next(iter(DataLoader(ds, batch_size=B, shuffle=False, num_workers=0)))
    norm = np.load(str(norm_path))
    crit = SpectraHetProbLoss(tail_threshold=torch.from_numpy(norm['tail_threshold']),
                              lambda_tail=HP['lambda_tail'], lambda_slope=HP['lambda_slope'],
                              beta_kl=HP['beta_kl'])
    nnz = stat_A._nnz() if stat_A.is_sparse else int((stat_A != 0).sum())
    sparse_flops = 2.0 * nnz * HP['d_model'] * HP['n_sage_layers_s']   # per forward, once per batch
    return model, batch, crit, n_forc, sparse_flops, int(sum(p.numel() for p in model.parameters()))


def flops_for(source):
    torch.manual_seed(0)
    model, batch, crit, n_forc, sparse_f, n_par = build(source)

    def infer():
        # no torch.no_grad(): FlopCounterMode's module hooks fail on parameter
        # views created under no_grad; switching gradients off on the
        # parameters gives the same inference graph without that problem
        model.eval()
        model.sample(batch, n_samples=K)

    def train_step():
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(batch, use_posterior=True)
        total, _ = crit(out, batch['target_storm'].transpose(1, 2))
        total.backward()

    for p in model.parameters():
        p.requires_grad_(False)
    f_inf, tool = count_flops(infer)
    for p in model.parameters():
        p.requires_grad_(True)
    f_trn, _ = count_flops(train_step)
    return dict(forcing=source, forcing_nodes=int(n_forc), parameters=n_par, counter=tool,
                inference_gflops_per_sample=(f_inf + sparse_f) / B / 1e9,
                training_gflops_per_sample=(f_trn + 3 * sparse_f) / B / 1e9,
                static_sparse_gflops_per_batch=sparse_f / 1e9)


def training_time(run_dir):
    log = run_dir / 'epoch_log.csv'
    if not log.exists():
        return None
    with open(log) as f:
        rows = list(csv.DictReader(f))
    secs = sum(float(r['epoch_seconds']) for r in rows)
    n_train = None
    tl = run_dir / 'train.log'
    if tl.exists():
        m = re.findall(r'Samples\s*:\s*train=(\d+)', tl.read_text())
        n_train = int(m[-1]) if m else None
    return dict(epochs_run=len(rows), train_hours_mig=secs / 3600.0, n_train_samples=n_train)


# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    flops = {}
    for src in ['NCEP'] + GCMS:
        print(f'[{src}] counting FLOPs ...', flush=True)
        flops[src] = flops_for(src)
        r = flops[src]
        print(f'  nodes={r["forcing_nodes"]}  inference={r["inference_gflops_per_sample"]:.2f} GFLOP/sample '
              f'(50 members)  training={r["training_gflops_per_sample"]:.2f} GFLOP/sample  [{r["counter"]}]',
              flush=True)

    runs = [('NCEP', '-', DL / NCEP_RUN)]
    for g in GCMS:
        runs += [(g, 'past_only', DL / f'spectra_{g}_past_only'),
                 (g, 'future_period', DL / f'spectra_{g}_future_period')]
    rows = []
    for src, cfg, rd in runs:
        t = training_time(rd)
        f = flops[src]
        row = dict(forcing=src, configuration=cfg, **{k: v for k, v in f.items() if k != 'forcing'})
        if t is None:
            row.update(epochs_run='', train_hours_mig='', n_train_samples='', training_pflops_total='')
            print(f'{src:5s} {cfg:13s} no epoch_log.csv yet ({rd.name})')
        else:
            tot = (f['training_gflops_per_sample'] * t['n_train_samples'] * t['epochs_run'] / 1e6
                   if t['n_train_samples'] else float('nan'))
            row.update(t, training_pflops_total=tot)
            print(f'{src:5s} {cfg:13s} epochs={t["epochs_run"]:3d}  train={t["train_hours_mig"]:5.2f} h on MiG 1g.10gb  '
                  f'n_train={t["n_train_samples"]}  total training ~ {tot:.1f} PFLOP')
        rows.append(row)
    with open(OUT / 'compute_cost.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {OUT / "compute_cost.csv"}')


if __name__ == '__main__':
    main()
