#!/usr/bin/env python3
"""
Model-free regeneration of the per-run evaluation CSVs that figures/gauge_maps.py
and 05_make_tables.py consume:

    {split}_per_gauge.csv                  (deterministic per-gauge skill, all H)
    {split}_peak_metrics_pact_table3.csv   (PACT Table-3 peak: H_EVAL=6, top-5%)

It reads each run's {split}_preds.npz (keys: P_median, O, T, tail_threshold,
gauge_ids, gauge_names) and writes both CSVs into the same run dir. No model is
built and no checkpoint is loaded, so architecture (final vs final) is
irrelevant here.

Definitions (matched to train_spectra_ncep.py
_peak_and_tail_metrics):
  * per-gauge deterministic metrics: P_median vs O over all finite elements,
    all 12 horizons (total water level / storm tide).
  * peak (per sample): value at the horizon where the ADCIRC target O is
    maximal;  peak_rmse = RMSE of (P_peak - O_peak).
  * tail / top-5%: samples whose ADCIRC peak O_peak >= the per-gauge 95th
    percentile of O_peak.  The pact_table3 file restricts the peak search to
    the first H_EVAL_PACT horizons (PACT Table 3 uses H_EVAL=6).

Config is at the top; no CLI args.  Atomic writes; skip-if-complete optional.
"""

import os, csv
from pathlib import Path
import numpy as np
from spectra import paths

# ---------------------------------------------------------------- config -----
BASE = paths.OUTPUT_DIR

GCMS   = []
SPLITS_GCM = ['past_only', 'future_period']

# (label, run_dir_name)
RUNS = [('ncep', 'spectra_ncep')]
for _g in GCMS:
    for _s in SPLITS_GCM:
        RUNS.append((f'{_g}_{_s}', f'spectra_{_g}_{_s}'))

DATA_SPLITS   = ['val', 'test']   # which {split}_preds.npz to process
H_EVAL_PACT   = 6                 # PACT Table 3 peak window (first 6 horizons)
TOP_PCTS      = [5.0, 100.0]      # 5.0 = top-5% tail; 100.0 = all peaks
OVERWRITE     = True             # re-write even if the CSVs already exist

# --------------------------------------------------------------- helpers -----
def _decode(x):
    if isinstance(x, bytes):
        return x.decode('utf-8', 'replace')
    return str(x)

def _peak_index_values(O_g, P_g, hmax):
    """
    O_g, P_g : [N, H]  for one gauge.  Peak = horizon of max ADCIRC target,
    searched over the first `hmax` horizons.  Returns o_peak, p_peak for the
    samples that have a finite peak (rows with all-NaN in the window dropped).
    """
    H = min(hmax, O_g.shape[1])
    Ow = O_g[:, :H].copy()
    Pw = P_g[:, :H]
    # rows with at least one finite target in the window
    finite_row = np.isfinite(Ow).any(axis=1)
    if not finite_row.any():
        return np.array([]), np.array([])
    Ow_f = Ow[finite_row]
    Pw_f = Pw[finite_row]
    # argmax ignoring NaN
    Ow_masked = np.where(np.isfinite(Ow_f), Ow_f, -np.inf)
    idx = np.argmax(Ow_masked, axis=1)
    rows = np.arange(Ow_f.shape[0])
    o_peak = Ow_f[rows, idx]
    p_peak = Pw_f[rows, idx]
    good = np.isfinite(o_peak) & np.isfinite(p_peak)
    return o_peak[good], p_peak[good]

def _det_metrics(P_g, O_g):
    """All-horizon deterministic metrics for one gauge (P vs O)."""
    m = np.isfinite(P_g) & np.isfinite(O_g)
    p = P_g[m]; o = O_g[m]
    n = p.size
    if n == 0:
        return dict(rmse=np.nan, mae=np.nan, bias=np.nan, nse=np.nan,
                    crmse=np.nan, nrmse_range=np.nan, willmott_d=np.nan,
                    n_samples=0)
    res = p - o
    rmse = float(np.sqrt(np.mean(res**2)))
    mae  = float(np.mean(np.abs(res)))
    bias = float(np.mean(res))
    o_mean = float(np.mean(o))
    denom_nse = float(np.sum((o - o_mean)**2))
    nse = float(1.0 - np.sum(res**2) / denom_nse) if denom_nse > 0 else np.nan
    p_mean = float(np.mean(p))
    crmse = float(np.sqrt(np.mean(((p - p_mean) - (o - o_mean))**2)))
    rng = float(np.max(o) - np.min(o))
    nrmse_range = float(rmse / rng) if rng > 0 else np.nan
    denom_wd = float(np.sum((np.abs(p - o_mean) + np.abs(o - o_mean))**2))
    willmott_d = float(1.0 - np.sum(res**2) / denom_wd) if denom_wd > 0 else np.nan
    return dict(rmse=rmse, mae=mae, bias=bias, nse=nse, crmse=crmse,
                nrmse_range=nrmse_range, willmott_d=willmott_d, n_samples=int(n))

def _peak_tail(P_g, O_g, hmax, tau=None):
    """peak_rmse/peak_bias over the window, plus top-5% tail_rmse/n_tail.
    If tau is None, tau = per-gauge 95th percentile of O_peak (top 5%)."""
    o_peak, p_peak = _peak_index_values(O_g, P_g, hmax)
    if o_peak.size == 0:
        return dict(peak_rmse=np.nan, peak_bias=np.nan, n_tail=0,
                    tail_rmse=np.nan, tau=np.nan)
    res = p_peak - o_peak
    peak_rmse = float(np.sqrt(np.mean(res**2)))
    peak_bias = float(np.mean(res))
    if tau is None or not np.isfinite(tau):
        tau = float(np.percentile(o_peak, 95.0))
    tail_mask = o_peak >= tau
    n_tail = int(tail_mask.sum())
    tail_rmse = (float(np.sqrt(np.mean(res[tail_mask]**2)))
                 if n_tail > 0 else np.nan)
    return dict(peak_rmse=peak_rmse, peak_bias=peak_bias, n_tail=n_tail,
                tail_rmse=tail_rmse, tau=float(tau))

def _atomic_write_csv(path, header, rows):
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)

def _fmt(x):
    if isinstance(x, float) and not np.isfinite(x):
        return ''
    return x

# ---------------------------------------------------------------- process ----
def process_run(label, run_dir):
    if not run_dir.is_dir():
        print(f'  SKIP {label}: run dir not found ({run_dir})')
        return
    for split in DATA_SPLITS:
        npz = run_dir / f'{split}_preds.npz'
        if not npz.exists():
            print(f'  {label}/{split}: no {split}_preds.npz — skipping split')
            continue

        pg_path   = run_dir / f'{split}_per_gauge.csv'
        peak_path = run_dir / f'{split}_peak_metrics_pact_table3.csv'
        if (not OVERWRITE) and pg_path.exists() and peak_path.exists():
            print(f'  {label}/{split}: already present — skip')
            continue

        d = np.load(npz, allow_pickle=True)
        if 'P_median' not in d or 'O' not in d:
            print(f'  {label}/{split}: npz missing P_median/O '
                  f'(has {list(d.files)}) — skipping')
            continue
        P = np.asarray(d['P_median'], dtype=np.float64)   # [N,49,12]
        O = np.asarray(d['O'],        dtype=np.float64)   # [N,49,12]
        if P.shape != O.shape or P.ndim != 3:
            print(f'  {label}/{split}: bad shapes P{P.shape} O{O.shape}')
            continue
        G = P.shape[1]

        gauge_ids   = ([_decode(x) for x in d['gauge_ids']]
                       if 'gauge_ids' in d.files else [str(g) for g in range(G)])
        gauge_names = ([_decode(x) for x in d['gauge_names']]
                       if 'gauge_names' in d.files else gauge_ids)
        tail_thr    = (np.asarray(d['tail_threshold'], dtype=np.float64)
                       if 'tail_threshold' in d.files else np.full(G, np.nan))

        # ---- per-gauge deterministic (all horizons) ----
        pg_header = ['gauge_id', 'name', 'rmse', 'mae', 'bias', 'nse', 'crmse',
                     'nrmse_range', 'willmott_d', 'n_samples',
                     'peak_rmse', 'peak_bias', 'n_tail', 'tail_rmse']
        pg_rows = []
        # ---- pact table-3 peak (H_EVAL_PACT, top-pct) ----
        peak_header = ['gauge_id', 'name', 'target', 'top_pct',
                       'peak_rmse', 'peak_bias', 'n_tail']
        peak_rows = []

        for g in range(G):
            gid = gauge_ids[g]; gname = gauge_names[g]
            det = _det_metrics(P[:, g, :], O[:, g, :])
            # full-window peak/tail for the per_gauge file (uses npz tau if present)
            pk_full = _peak_tail(P[:, g, :], O[:, g, :], P.shape[2],
                                 tau=tail_thr[g])
            pg_rows.append([
                gid, gname,
                _fmt(det['rmse']), _fmt(det['mae']), _fmt(det['bias']),
                _fmt(det['nse']), _fmt(det['crmse']), _fmt(det['nrmse_range']),
                _fmt(det['willmott_d']), det['n_samples'],
                _fmt(pk_full['peak_rmse']), _fmt(pk_full['peak_bias']),
                pk_full['n_tail'], _fmt(pk_full['tail_rmse']),
            ])

            # PACT peak: first H_EVAL_PACT horizons
            for tp in TOP_PCTS:
                if tp >= 100.0:
                    pk = _peak_tail(P[:, g, :], O[:, g, :], H_EVAL_PACT,
                                    tau=-np.inf)  # all peaks
                    peak_rmse = pk['peak_rmse']; n_tail = 0
                    o_pk, p_pk = _peak_index_values(O[:, g, :], P[:, g, :],
                                                    H_EVAL_PACT)
                    n_tail = int(o_pk.size)
                else:
                    o_pk, p_pk = _peak_index_values(O[:, g, :], P[:, g, :],
                                                    H_EVAL_PACT)
                    if o_pk.size == 0:
                        peak_rmse = np.nan; n_tail = 0
                    else:
                        thr = np.percentile(o_pk, 100.0 - tp)
                        mask = o_pk >= thr
                        n_tail = int(mask.sum())
                        res = (p_pk - o_pk)[mask]
                        peak_rmse = (float(np.sqrt(np.mean(res**2)))
                                     if n_tail > 0 else np.nan)
                peak_rows.append([gid, gname, 'storm_tide', tp,
                                  _fmt(peak_rmse), '', n_tail])

        _atomic_write_csv(pg_path,   pg_header,   pg_rows)
        _atomic_write_csv(peak_path, peak_header, peak_rows)
        nvalid = sum(1 for r in pg_rows if r[2] != '')
        print(f'  {label}/{split}: wrote per_gauge ({nvalid}/{G} gauges) + '
              f'pact_table3 peak  ->  {pg_path.name}, {peak_path.name}')

def main():
    print(f'Base: {BASE}')
    print(f'Runs: {len(RUNS)}   splits: {DATA_SPLITS}   '
          f'H_EVAL_PACT={H_EVAL_PACT}   top_pct={TOP_PCTS}')
    for label, rd_name in RUNS:
        print(f'\n=== {label}  ({rd_name}) ===')
        process_run(label, BASE / rd_name)
    print('\nDone.')

if __name__ == '__main__':
    main()
