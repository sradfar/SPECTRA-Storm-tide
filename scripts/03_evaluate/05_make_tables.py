"""
05_make_tables.py — assemble SPECTRA manuscript Tables 2, 3, 4 as CSV.

Reads each trained SPECTRA instance's test-set outputs and writes:
    tables/table2_deterministic.csv    Model, Split, RMSE, MAE, Bias, Willmott_d
    tables/table3_persistence.csv      GCM, rho_all, rho_tail, dU99_pct, dU2_99_pct
    tables/table4_probabilistic.csv    Model, Split, CRPS, Cov90, Sharp90, RMSE_med

All metrics are 49-gauge test-set means on total water level (Tables 2/4).
Missing runs -> blank cells (flexible, as requested).

Run directory layout (BASE_DIR):
    NCEP:  spectra_ncep/   (or NCEP_RUN_DIR below)
           test_per_gauge.csv, test_probabilistic.csv
    GCM:   spectra_{GCM}_{past_only|future_period}/
           test_per_gauge.csv, test_probabilistic.csv
    Spatial coherence (RMSE_med), if present:
           {run}/test_spatial_coherence_summary*.json  ->
               correlation.median_err.<mean|rmse>   (see COHERENCE_KEY)

Table 3:
    rho_all  = Spearman corr between per-gauge past RMSE and future RMSE
    rho_tail = Spearman corr between per-gauge past PEAK RMSE and future PEAK RMSE
               (gauge-specific upper-5% storm-tide, from peak_rmse column)
    dU99_pct, dU2_99_pct = wind-forcing diagnostic — NOT in these outputs;
               left blank for manual entry.

Edit CONFIG then run on a login node:
    python 05_make_tables.py
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = paths.OUTPUT_DIR

# NCEP run directory name (final). Adjust if different.
NCEP_RUN_DIR = 'spectra_ncep'

# GCMs and the two splits, in manuscript order.
GCMS   = ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']
SPLITS = [('Past', 'past_only'), ('Future', 'future_period')]

# Which scalar inside the spatial-coherence JSON is RMSE_med.
# test_spatial_coherence.py writes correlation.median_rmse (RMSE over the
# 1,176 gauge-pair correlations between ADCIRC and ensemble median).
COHERENCE_CANDIDATES = [
    ('correlation', 'median_rmse'),
    ('correlation', 'median_err', 'rmse'),
    ('correlation', 'median_err', 'mean'),
]

# Spatial-coherence summary filename inside each run dir (test split).
COHERENCE_GLOBS = ['test_spatial_coherence_summary*.json',
                   'test_spatial_coherence_summary.json']

# Forcing diagnostic summary that holds the Table-3 wind columns
# (from 04_tail_forcing_diagnostics.py). Percent-change
# columns are mean_pct_delta_wind_max_q99 and mean_pct_delta_wind2_max_q99.
FORCING_SUMMARY = (BASE_DIR / '..' / 'scripts'
                   / 'upper_tail_conditioned_forcing_diagnostics'
                   / '08_gcm_mean_upper_tail_forcing_error_summary.csv')
FORCING_DU99_COL  = 'mean_pct_delta_wind_max_q99'
FORCING_DU299_COL = 'mean_pct_delta_wind2_max_q99'

OUT_DIR = BASE_DIR / 'tables'
BLANK = ''


# =============================================================================
def read_csv(path):
    if not path.exists():
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def col_mean(rows, key):
    if rows is None:
        return None
    vals = []
    for r in rows:
        v = r.get(key, '')
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            vals.append(f)
    return float(np.mean(vals)) if vals else None


def col_array(rows, key):
    if rows is None:
        return None
    out = []
    for r in rows:
        try:
            out.append((r['gauge_id'], float(r[key])))
        except (KeyError, ValueError, TypeError):
            pass
    return out


def spearman(x, y):
    """Spearman rho on paired (gauge-aligned) arrays; None if insufficient."""
    if x is None or y is None:
        return None
    dx, dy = dict(x), dict(y)
    common = [g for g in dx if g in dy
              and np.isfinite(dx[g]) and np.isfinite(dy[g])]
    if len(common) < 3:
        return None
    a = np.array([dx[g] for g in common])
    b = np.array([dy[g] for g in common])
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else None


def coherence_rmse_med(run_dir):
    files = []
    for pat in COHERENCE_GLOBS:
        files = sorted(run_dir.glob(pat))
        if files:
            break
    if not files:
        return None
    try:
        d = json.load(open(files[0]))
    except Exception:
        return None
    for path in COHERENCE_CANDIDATES:
        node = d
        ok = True
        for k in path:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                ok = False
                break
        if ok and isinstance(node, (int, float)) and np.isfinite(node):
            return float(node)
    return None


def fmt(v, nd):
    return f'{v:.{nd}f}' if v is not None else BLANK


def run_dir_for(model, split_key):
    if model == 'NCEP':
        return BASE_DIR / NCEP_RUN_DIR
    return BASE_DIR / f'spectra_{model}_{split_key}'


def load_instance(model, split_key):
    d = run_dir_for(model, split_key)
    return dict(
        per_gauge=read_csv(d / 'test_per_gauge.csv'),
        prob=read_csv(d / 'test_probabilistic.csv'),
        run_dir=d,
    )


# =============================================================================
def table2(instances):
    rows = []
    order = [('NCEP', '-', 'past_only')] + [
        (g, lbl, key) for g in GCMS for lbl, key in SPLITS]
    for model, split_label, split_key in order:
        inst = instances[(model, split_key)]
        pg = inst['per_gauge']
        rows.append([
            model if split_label in ('-', 'Past') or model == 'NCEP' else '',
            '' if model == 'NCEP' else split_label,
            fmt(col_mean(pg, 'rmse'), 3),
            fmt(col_mean(pg, 'mae'), 3),
            fmt(col_mean(pg, 'bias'), 3),
            fmt(col_mean(pg, 'willmott_d'), 3),
        ])
    _write(OUT_DIR / 'table2_deterministic.csv',
           ['Model', 'Split', 'RMSE_m', 'MAE_m', 'Bias_m', 'Willmott_d'], rows)


def load_forcing_deltas():
    """Return {GCM: (dU99_pct, dU2_99_pct)} from the forcing-diagnostic
    summary CSV, or {} if the file isn't present."""
    if not FORCING_SUMMARY.exists():
        return {}
    out = {}
    with open(FORCING_SUMMARY) as fh:
        for r in csv.DictReader(fh):
            g = r.get('gcm') or r.get('GCM')
            if not g:
                continue
            def _f(col):
                try:
                    return float(r[col])
                except (KeyError, ValueError, TypeError):
                    return None
            out[g] = (_f(FORCING_DU99_COL), _f(FORCING_DU299_COL))
    return out


def table3(instances):
    forcing = load_forcing_deltas()
    rows = []
    for g in GCMS:
        past = instances[(g, 'past_only')]
        fut = instances[(g, 'future_period')]
        rho_all = spearman(col_array(past['per_gauge'], 'rmse'),
                           col_array(fut['per_gauge'], 'rmse'))
        rho_tail = spearman(col_array(past['per_gauge'], 'peak_rmse'),
                            col_array(fut['per_gauge'], 'peak_rmse'))
        du99, du299 = forcing.get(g, (None, None))
        rows.append([g, fmt(rho_all, 3), fmt(rho_tail, 3),
                     fmt(du99, 1), fmt(du299, 1)])

    def med(ci):
        vals = [float(r[ci]) for r in rows if r[ci] != BLANK]
        return f'{np.median(vals):.3f}' if vals else BLANK

    def med1(ci):
        vals = [float(r[ci]) for r in rows if r[ci] != BLANK]
        return f'{np.median(vals):.1f}' if vals else BLANK

    rows.append(['Median', med(1), med(2), med1(3), med1(4)])
    _write(OUT_DIR / 'table3_persistence.csv',
           ['GCM', 'rho_all', 'rho_tail', 'dU99_pct', 'dU2_99_pct'], rows)


def table4(instances):
    rows = []
    order = [('NCEP', '-', 'past_only')] + [
        (g, lbl, key) for g in GCMS for lbl, key in SPLITS]
    for model, split_label, split_key in order:
        inst = instances[(model, split_key)]
        pr = inst['prob']
        rmse_med = (BLANK if model == 'NCEP'
                    else fmt(coherence_rmse_med(inst['run_dir']), 3))
        rows.append([
            model if model == 'NCEP' or split_label == 'Past' else '',
            '' if model == 'NCEP' else split_label,
            fmt(col_mean(pr, 'crps'), 4),
            fmt(col_mean(pr, 'coverage_90'), 3),
            fmt(col_mean(pr, 'sharpness_90'), 4),
            rmse_med,
        ])
    _write(OUT_DIR / 'table4_probabilistic.csv',
           ['Model', 'Split', 'CRPS_m', 'Cov90', 'Sharp90_m', 'RMSE_med'], rows)


def _write(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    n_full = sum(1 for r in rows if all(c != BLANK for c in r[2:]))
    print(f'  wrote {path.name}  ({len(rows)} rows, {n_full} fully populated)')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keys = {('NCEP', 'past_only')}
    for g in GCMS:
        for _, sk in SPLITS:
            keys.add((g, sk))
    instances = {k: load_instance(*k) for k in keys}

    missing = [k for k, v in instances.items()
               if v['per_gauge'] is None and v['prob'] is None]
    if missing:
        print('No outputs found for (left blank):',
              ', '.join(f'{m}/{s}' for m, s in sorted(missing)))

    print('Writing manuscript tables to', OUT_DIR)
    table2(instances)
    table3(instances)
    table4(instances)
    print('\nNOTE: Table 3 dU99/dU2_99 come from the forcing diagnostic '
          f'({FORCING_SUMMARY.name}); left blank if that file is absent. '
          'rho_all/rho_tail computed from per-gauge past/future RMSE and '
          'peak_rmse. Table 4 RMSE_med read from correlation.median_rmse in '
          'each run\'s test spatial-coherence summary.')


if __name__ == '__main__':
    main()
