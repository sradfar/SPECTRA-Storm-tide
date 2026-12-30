"""
historical_model_on_future_forcing.py
=====================================
Evaluate the SAME trained model on both
the historical and the future period, with uncertainty on the difference.

Stage A (GPU, inference only): for each GCM, load the existing
    spectra_{GCM}_past_only/best_model.pt   (trained 1979-2000)
and run it, with its own normalisation (norm_{GCM}_past_only.npz), on the
2070-2099 future ADCIRC data (h5_future_hybrid). Model construction, data
pipeline and 50-member sampling are identical to
train_gcm.py (use_heteroscedastic=False).
    -> outputs/historical_model_on_future/spectra_{GCM}_past_only_on_future/test_preds.npz

Stage B (CPU): 49-gauge mean RMSE, CRPS, Cov90, Sharp90 (same definitions as
Tables 2-3) for
    (1) past_only model on 2008-2014            [existing test_preds.npz]
    (2) past_only model on 2070-2099            [stage A]
    (3) future_period model on 2070-2099        [existing test_preds.npz]
and season-block bootstrap (B=1000) 95% intervals for
    same model, future - past      : (2) - (1)
    same data, past model - future model : (2) - (3)   (paired seasons)
    -> outputs/historical_model_on_future/summary_past_on_future.csv

Usage:  python historical_model_on_future_past_on_future.py            # both stages
        python historical_model_on_future_past_on_future.py --stage B  # analysis only
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from spectra import paths


BASE = paths.OUTPUT_DIR
OUT = BASE / 'historical_model_on_future'
FUTURE_YEARS = list(range(2070, 2100))
N_BOOT = 1000
SEED = 42


# ----------------------------------------------------------------------------
# Stage A
# ----------------------------------------------------------------------------
def build_model_and_data(gcm):
    import torch
    from torch.utils.data import DataLoader
    from spectra.config import paths_for, BASE_DIR
    from spectra.datasets_gcm import (SpectraHybridDataset,
                                            load_static_metadata, load_static_features)
    from spectra.backbone import build_norm_adjacency, build_norm_adjacency_dense
    from spectra.emulator import SpectraHybridProbEmulator
    from spectra.train_gcm import HP, DEVICE

    assert HP['use_heteroscedastic'] is False
    p = paths_for(gcm, 'past_only')
    h5_hist, h5_future, norm_path = p['h5_hist_hybrid'], p['h5_future_hybrid'], p['norm_path']
    static_path = BASE_DIR / 'static_features.npz'

    # --- verbatim from train_gcm.train_one -------------
    meta = load_static_metadata(str(h5_hist))
    static = load_static_features(str(static_path))
    n_forc_nodes, n_input_T = meta['n_nodes_roi'], meta['n_snapshots']
    n_horizons, n_gauges = meta['forecast_horizon_h'], meta['n_gauges']
    forc_A = build_norm_adjacency_dense(torch.from_numpy(meta['edge_index']).long(),
                                        n_forc_nodes).to(DEVICE)
    stat_A = build_norm_adjacency(torch.from_numpy(static['edge_index']).long(),
                                  len(static['node_lat'])).to(DEVICE)
    g = meta['gauge']
    lat_n = (g['lat'] - g['lat'].mean()) / (np.ptp(g['lat']) / 2 + 1e-6)
    lon_n = (g['lon'] - g['lon'].mean()) / (np.ptp(g['lon']) / 2 + 1e-6)
    M2_A = g['M2_amplitude']
    M2_A_n = (M2_A - np.nanmean(M2_A)) / (np.nanstd(M2_A) + 1e-6)
    station_meta = np.stack([lat_n, lon_n, np.nan_to_num(M2_A_n)], axis=1).astype(np.float32)
    s_lat, s_lon = static['node_lat'], static['node_lon']
    s_dep, s_cd = static['node_depth'], static['node_coast_dist']
    s_sh, s_gr = static['node_shelf50_dist'], static['node_depth_grad']
    s_lat_n = (s_lat - s_lat.mean()) / (np.ptp(s_lat) / 2 + 1e-6)
    s_lon_n = (s_lon - s_lon.mean()) / (np.ptp(s_lon) / 2 + 1e-6)
    s_logd = np.log1p(np.maximum(s_dep, 0))
    s_logd_n = (s_logd - s_logd.mean()) / (s_logd.std() + 1e-6)
    s_cd_n = (s_cd - s_cd.mean()) / (s_cd.std() + 1e-6)
    s_sh_imp = np.where(np.isnan(s_sh), np.nanmean(s_sh), s_sh)
    s_sh_n = (s_sh_imp - s_sh_imp.mean()) / (s_sh_imp.std() + 1e-6)
    s_gr_n = (s_gr - s_gr.mean()) / (s_gr.std() + 1e-6)
    static_feat = np.stack([s_lat_n, s_lon_n, s_logd_n, s_cd_n, s_sh_n, s_gr_n],
                           axis=1).astype(np.float32)

    test_ds = SpectraHybridDataset('test', h5_path=h5_future, norm_path=norm_path,
                                   years=FUTURE_YEARS,
                                   node_lat=meta['node_lat'], node_lon=meta['node_lon'])
    loader = DataLoader(test_ds, batch_size=HP['batch_size'], shuffle=False, num_workers=0)

    model = SpectraHybridProbEmulator(
        d_forc_in=5, d_stat_in=static_feat.shape[1], d_station=station_meta.shape[1],
        d_model=HP['d_model'], n_sage_layers_f=HP['n_sage_layers_f'],
        n_sage_layers_s=HP['n_sage_layers_s'], n_heads=HP['n_heads'],
        n_trf_layers=HP['n_trf_layers'], n_stat_attn=HP['n_stat_attn'], d_z=HP['d_z'],
        n_input_times=n_input_T, n_horizons=n_horizons, n_gauges=n_gauges,
        dropout=HP['dropout'], prior_mix_prob=HP['prior_mix_prob'],
        use_heteroscedastic=HP['use_heteroscedastic'],
    ).to(DEVICE)
    model.set_static(forc_A, stat_A, torch.from_numpy(station_meta).to(DEVICE),
                     torch.from_numpy(static_feat).to(DEVICE))
    # -------------------------------------------------------------------------

    ckpt = torch.load(p['run_dir'] / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])
    model.eval()
    sig = float(torch.exp(model.log_sigma_const).item())
    norm = np.load(str(norm_path))
    return model, loader, meta, norm, sig, ckpt.get('epoch', -1), HP, DEVICE, p


def stage_a(gcms):
    import torch
    from spectra.training import collect_samples
    for gcm in gcms:
        out_dir = OUT / f'spectra_{gcm}_past_only_on_future'
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(SEED); np.random.seed(SEED)
        model, loader, meta, norm, sig, ep, HP, DEVICE, p = build_model_and_data(gcm)
        print(f'[{gcm}] past_only ckpt epoch={ep} sigma_y={sig:.5f} '
              f'norm={p["norm_path"].name} N_test={len(loader.dataset)}', flush=True)
        P, O, T, S = collect_samples(model, loader, DEVICE, n_samples=HP['n_samples_eval'])
        np.savez_compressed(out_dir / 'test_preds.npz',
                            P_median=np.median(P, axis=0), P_samples=P.astype(np.float32),
                            O=O, T=T, S=S,
                            tail_threshold=norm['tail_threshold'].astype(np.float64),
                            gauge_ids=meta['gauge']['gauge_id'].astype(str),
                            gauge_names=meta['gauge']['name'].astype(str))
        print(f'[{gcm}] wrote {out_dir / "test_preds.npz"}', flush=True)
        del model, P, O, T, S
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Stage B
# ----------------------------------------------------------------------------
def season_sums(npz_path):
    """Per (gauge, season) sums so metrics can be recomputed for any season
    resample. Definitions match spectra.training (Tables 2-3)."""
    d = np.load(npz_path)
    P, O, S = d['P_samples'], d['O'], d['S']
    K, N, G, H = P.shape
    seasons = np.unique(S)
    sidx = np.searchsorted(seasons, S)
    med = np.median(P, axis=0)
    se = ((med - O) ** 2).sum(axis=2)                         # [N, G]
    cnt = np.full((N, G), H, dtype=np.float64)
    crps = np.zeros((N, G)); cov = np.zeros((N, G)); shp = np.zeros((N, G))
    ranks = np.arange(1, K + 1) - (K + 1) / 2.0
    for g in range(G):
        s = P[:, :, g, :].astype(np.float64); o = O[:, g, :].astype(np.float64)
        t1 = np.abs(s - o[None]).mean(axis=0)
        fair = 2.0 * np.einsum('i,i...->...', ranks, np.sort(s, axis=0)) / (K * (K - 1))
        crps[:, g] = (t1 - 0.5 * fair).sum(axis=1)
        lo, hi = np.quantile(s, 0.05, axis=0), np.quantile(s, 0.95, axis=0)
        cov[:, g] = ((o >= lo) & (o <= hi)).sum(axis=1)
        shp[:, g] = (hi - lo).sum(axis=1)
    agg = lambda x: np.stack([x[sidx == k].sum(axis=0) for k in range(len(seasons))])  # [nS, G]
    return dict(seasons=seasons, se=agg(se), n=agg(cnt), crps=agg(crps),
                cov=agg(cov), shp=agg(shp))


def metrics(ss, w=None):
    """w: weights (resample counts) per season; None = all seasons once."""
    if w is None:
        w = np.ones(len(ss['seasons']))
    n = (w[:, None] * ss['n']).sum(axis=0)
    f = lambda k: (w[:, None] * ss[k]).sum(axis=0) / n
    return dict(rmse=float(np.sqrt(f('se')).mean()), crps=float(f('crps').mean()),
                cov90=float(f('cov').mean()), sharp90=float(f('shp').mean()))


def boot_weights(n_seasons, rng):
    return np.bincount(rng.integers(0, n_seasons, n_seasons), minlength=n_seasons).astype(float)


def stage_b(gcms):
    rng = np.random.default_rng(SEED)
    rows = []
    keys = ('rmse', 'crps', 'cov90', 'sharp90')
    for gcm in gcms:
        print(f'[{gcm}] stage B', flush=True)
        a = season_sums(BASE / f'spectra_{gcm}_past_only' / 'test_preds.npz')               # (1)
        b = season_sums(OUT / f'spectra_{gcm}_past_only_on_future' / 'test_preds.npz')      # (2)
        c = season_sums(BASE / f'spectra_{gcm}_future_period' / 'test_preds.npz')           # (3)
        assert np.array_equal(b['seasons'], c['seasons'])
        ma, mb, mc = metrics(a), metrics(b), metrics(c)
        d_same_model, d_same_data = {k: [] for k in keys}, {k: [] for k in keys}
        for _ in range(N_BOOT):
            wa = boot_weights(len(a['seasons']), rng)
            wb = boot_weights(len(b['seasons']), rng)
            xa, xb, xc = metrics(a, wa), metrics(b, wb), metrics(c, wb)     # (2),(3) paired
            for k in keys:
                d_same_model[k].append(xb[k] - xa[k])
                d_same_data[k].append(xb[k] - xc[k])
        row = dict(gcm=gcm, n_seasons_past=len(a['seasons']), n_seasons_future=len(b['seasons']))
        for k in keys:
            row[f'{k}_pastmodel_2008_2014'] = ma[k]
            row[f'{k}_pastmodel_2070_2099'] = mb[k]
            row[f'{k}_futuremodel_2070_2099'] = mc[k]
            row[f'd_{k}_samemodel_future_minus_past'] = mb[k] - ma[k]
            lo, hi = np.percentile(d_same_model[k], [2.5, 97.5])
            row[f'd_{k}_samemodel_ci_lo'], row[f'd_{k}_samemodel_ci_hi'] = lo, hi
            row[f'd_{k}_samedata_pastmodel_minus_futuremodel'] = mb[k] - mc[k]
            lo, hi = np.percentile(d_same_data[k], [2.5, 97.5])
            row[f'd_{k}_samedata_ci_lo'], row[f'd_{k}_samedata_ci_hi'] = lo, hi
        rows.append(row)
    path = OUT / 'summary_past_on_future.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['A', 'B', 'AB'], default='AB')
    ap.add_argument('--gcms', nargs='+', default=['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI'])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if 'A' in args.stage:
        stage_a(args.gcms)
    if 'B' in args.stage:
        stage_b(args.gcms)


if __name__ == '__main__':
    main()
