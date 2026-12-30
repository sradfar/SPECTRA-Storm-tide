"""
make_ablation_tables.py — aggregate ablations run outputs into the manuscript
appendix tables (Tables 7-11) as CSV files.

Reads, for each ablation in {RUN_ROOT}/{name}/:
    val_per_gauge.csv        (storm-tide; columns incl. gauge_id, rmse,
                              peak_rmse)
    val_probabilistic.csv    (columns incl. gauge_id, crps, coverage_90)
All table metrics are VALIDATION-set (2006-2010), matching the appendices.

Writes to {RUN_ROOT}/tables/:
    table7_single_component.csv   config, 49g mean RMSE, delta_pct vs
                                  reference, sensitivity bucket, Battery
                                  RMSE, Battery peak RMSE
    table8_lambda_tail.csv        lambda_tail sweep: 49g RMSE, 49g CRPS
                                  (mean and median), Battery RMSE / peak /
                                  CRPS / cov90
    table9_predictive_scale.csv   input-dependent vs shared scalar sigma_y
    table10_aux_losses.csv        aux-loss sensitivity under both scales
    table11_decoder_components.csv  scalar-scale component comparison
    table_batch_size.csv          batch 384 vs 256 paragraph numbers
    all_runs_flat.csv             one row per ablation, every metric

Run on a login node after the array finishes:
    python make_tables.py
Missing runs are reported and skipped, so partial aggregation works.
"""
import csv
import json
from pathlib import Path

import numpy as np
from spectra import paths

RUN_ROOT = paths.OUTPUT_DIR / 'ablations'
BATTERY = '8518750'

TABLE7_ROWS = [
    ('baseline',          'Reference configuration'),
    ('no_hybrid_tide',    'Direct storm-tide prediction'),
    ('single_snapshot',   'Present-time forcing only'),
    ('no_prior_mixing',   'No prior mixing'),
    ('no_m2_phasor',      'No M2 tidal-phase input'),
    ('no_static_encoder', 'No static morphology encoder'),
    ('n_stat_attn_2',     'Two station self-attention layers'),
    ('n_trf_layers_1',    'One temporal Transformer layer'),
    ('n_trf_layers_3',    'Three temporal Transformer layers'),
    ('d_z_8',             'Latent dimension d_z = 8'),
    ('d_z_64',            'Latent dimension d_z = 64'),
    ('no_slope_loss',     'No slope loss'),
    ('prior_mix_0.5',     'Prior-mixing probability 0.5'),
    ('prior_mix_0.7',     'Prior-mixing probability 0.7'),
    ('no_tail_loss',      'No tail loss'),
    ('d_model_128',       'Model width d_model = 128'),
]
TABLE8_ROWS = [('no_tail_loss', 0.0), ('lambda_tail_0.5', 0.5),
               ('lambda_tail_1.0', 1.0), ('baseline', 1.5),
               ('lambda_tail_3.0', 3.0)]
TABLE10_ROWS = [
    ('baseline',                  'Input-dependent scale; lt=1.5, ls=0.5'),
    ('no_tail_loss',              'Input-dependent scale; no tail loss'),
    ('no_slope_loss',             'Input-dependent scale; no slope loss'),
    ('no_heteroscedastic',        'Shared scalar scale; lt=1.5, ls=0.5'),
    ('no_heteros_lambda_tail_1.0','Shared scalar scale; lt=1.0, ls=0.5'),
    ('no_heteros_no_slope_loss',  'Shared scalar scale; no slope loss'),
]
TABLE11_ROWS = [
    # (run, latent_z, station_self_attn, station_descriptor, n_trf, lt, ls)
    ('final',  'yes*', 'yes*', '8-D*', 2, 1.0, 0.5),
    ('combo01',  'yes',  'yes',  '3-D',  2, 1.0, 0.5),
    ('combo03',  'no',   'yes',  '8-D',  2, 1.0, 0.5),
    ('final',   'no',   'no',   '3-D',  2, 1.0, 0.5),
    ('combo04',  'yes',  'yes',  '3-D',  2, 3.0, 0.0),
    ('combo05',  'yes',  'yes',  '8-D',  2, 3.0, 0.0),
    ('final',  'yes',  'yes',  '3-D',  1, 3.0, 0.0),
    ('combo07',  'yes',  'yes',  '8-D',  1, 3.0, 0.0),
    ('combo08',  'yes',  '2-layer', '3-D', 2, 3.0, 0.0),
    ('combo09',  'yes',  '2-layer', '8-D', 2, 3.0, 0.0),
    ('combo10', 'yes',  '2-layer', '3-D', 1, 3.0, 0.0),
    ('combo11', 'yes',  '2-layer', '8-D', 1, 3.0, 0.0),
]


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def load_run(name):
    d = RUN_ROOT / name
    pg_p = d / 'val_per_gauge.csv'
    pr_p = d / 'val_probabilistic.csv'
    if not pg_p.exists() or not pr_p.exists():
        return None
    pg = read_csv(pg_p)
    pr = read_csv(pr_p)
    rmse = np.array([float(r['rmse']) for r in pg])
    crps = np.array([float(r['crps']) for r in pr])
    cov90 = np.array([float(r['coverage_90']) for r in pr])
    bat_pg = next(r for r in pg if r['gauge_id'] == BATTERY)
    bat_pr = next(r for r in pr if r['gauge_id'] == BATTERY)
    out = dict(
        rmse49_mean=float(np.nanmean(rmse)),
        rmse49_median=float(np.nanmedian(rmse)),
        crps49_mean=float(np.nanmean(crps)),
        crps49_median=float(np.nanmedian(crps)),
        cov90_median=float(np.nanmedian(cov90)),
        battery_rmse=float(bat_pg['rmse']),
        battery_peak_rmse=float(bat_pg['peak_rmse']),
        battery_crps=float(bat_pr['crps']),
        battery_cov90=float(bat_pr['coverage_90']),
    )
    fm = d / 'final_metrics.json'
    if fm.exists():
        with open(fm) as fh:
            out['best_epoch'] = json.load(fh).get('best_epoch')
    return out


def write(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f'  wrote {path.name}  ({len(rows)} rows)')


def bucket(delta_pct):
    a = abs(delta_pct)
    if a < 2.5:
        return 'Low'
    if a < 15.0:
        return 'Moderate'
    return 'Large'


def main():
    out_dir = RUN_ROOT / 'tables'
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {}
    missing = []
    all_names = sorted({n for n, _ in TABLE7_ROWS}
                       | {n for n, _ in TABLE8_ROWS}
                       | {n for n, _ in TABLE10_ROWS}
                       | {n for n, *_ in TABLE11_ROWS}
                       | {'batch_size_256', 'batch_size_384',
                          'no_heteroscedastic'})
    for n in all_names:
        r = load_run(n)
        if r is None:
            missing.append(n)
        else:
            runs[n] = r
    if missing:
        print('MISSING (skipped):', ', '.join(missing))
    ref = runs.get('baseline')

    # flat dump
    header = ['ablation'] + list(next(iter(runs.values())).keys())
    write(out_dir / 'all_runs_flat.csv', header,
          [[n] + [runs[n].get(k) for k in header[1:]] for n in sorted(runs)])

    # Table 7
    rows = []
    for name, label in TABLE7_ROWS:
        if name not in runs:
            continue
        r = runs[name]
        if name == 'baseline' or ref is None:
            dpct, b = ('', 'Reference')
        else:
            dpct = 100.0 * (r['rmse49_mean'] - ref['rmse49_mean']) \
                   / ref['rmse49_mean']
            b = bucket(dpct)
        rows.append([label, f"{r['rmse49_mean']:.4f}",
                     ('' if dpct == '' else f'{dpct:+.1f}'), b,
                     f"{r['battery_rmse']:.4f}",
                     f"{r['battery_peak_rmse']:.4f}"])
    write(out_dir / 'table7_single_component.csv',
          ['configuration', 'rmse49_mean_m', 'delta_pct',
           'sensitivity', 'battery_rmse_m', 'battery_peak_rmse_m'], rows)

    # Table 8
    rows = []
    for name, lt in TABLE8_ROWS:
        if name not in runs:
            continue
        r = runs[name]
        rows.append([lt, f"{r['rmse49_mean']:.4f}",
                     f"{r['crps49_mean']:.4f}", f"{r['crps49_median']:.4f}",
                     f"{r['battery_rmse']:.4f}",
                     f"{r['battery_peak_rmse']:.4f}",
                     f"{r['battery_crps']:.4f}",
                     f"{r['battery_cov90']:.3f}"])
    write(out_dir / 'table8_lambda_tail.csv',
          ['lambda_tail', 'rmse49_mean_m', 'crps49_mean_m',
           'crps49_median_m', 'battery_rmse_m', 'battery_peak_rmse_m',
           'battery_crps_m', 'battery_cov90'], rows)

    # Table 9
    if 'baseline' in runs and 'no_heteroscedastic' in runs:
        a, b = runs['baseline'], runs['no_heteroscedastic']
        rows = [
            ['49-gauge RMSE (m)', f"{a['rmse49_mean']:.4f}",
             f"{b['rmse49_mean']:.4f}",
             f"{b['rmse49_mean'] - a['rmse49_mean']:+.4f}"],
            ['Battery peak RMSE (m)', f"{a['battery_peak_rmse']:.4f}",
             f"{b['battery_peak_rmse']:.4f}",
             f"{b['battery_peak_rmse'] - a['battery_peak_rmse']:+.4f}"],
            ['49-gauge CRPS median (m)', f"{a['crps49_median']:.4f}",
             f"{b['crps49_median']:.4f}",
             f"{b['crps49_median'] - a['crps49_median']:+.4f}"],
            ['49-gauge 90% coverage median', f"{a['cov90_median']:.3f}",
             f"{b['cov90_median']:.3f}",
             f"{b['cov90_median'] - a['cov90_median']:+.3f}"],
        ]
        write(out_dir / 'table9_predictive_scale.csv',
              ['metric', 'input_dependent_sigma', 'shared_scalar_sigma',
               'difference_scalar_minus_inputdep'], rows)

    # Table 10
    rows = []
    for name, label in TABLE10_ROWS:
        if name not in runs:
            continue
        r = runs[name]
        rows.append([label, f"{r['rmse49_mean']:.4f}",
                     f"{r['crps49_median']:.4f}",
                     f"{r['cov90_median']:.3f}"])
    write(out_dir / 'table10_aux_losses.csv',
          ['configuration', 'rmse49_mean_m', 'crps49_median_m',
           'cov90_median'], rows)

    # Table 11
    rows = []
    for name, z, sa, sd, ntrf, lt, ls in TABLE11_ROWS:
        if name not in runs:
            continue
        r = runs[name]
        rows.append([name, z, sa, sd, ntrf, lt, ls,
                     f"{r['rmse49_mean']:.4f}",
                     f"{r['crps49_median']:.4f}",
                     f"{r['cov90_median']:.3f}",
                     f"{r['battery_rmse']:.4f}",
                     f"{r['battery_peak_rmse']:.4f}"])
    write(out_dir / 'table11_decoder_components.csv',
          ['run', 'latent_z', 'station_self_attention', 'station_descriptor',
           'n_trf_layers', 'lambda_tail', 'lambda_slope',
           'rmse49_mean_m', 'crps49_median_m', 'cov90_median',
           'battery_rmse_m', 'battery_peak_rmse_m'], rows)

    # batch-size paragraph
    rows = []
    for name in ('batch_size_384', 'batch_size_256'):
        if name not in runs:
            continue
        r = runs[name]
        rows.append([name.split('_')[-1], f"{r['rmse49_mean']:.4f}",
                     f"{r['battery_rmse']:.4f}",
                     f"{r['battery_peak_rmse']:.4f}",
                     f"{r['crps49_median']:.4f}"])
    write(out_dir / 'table_batch_size.csv',
          ['batch_size', 'rmse49_mean_m', 'battery_rmse_m',
           'battery_peak_rmse_m', 'crps49_median_m'], rows)

    print('\nAll tables in', out_dir)
    print('NOTE: patched (Nov-1-trimmed) H5, 300-epoch budget; all metrics '
          'are validation-set (2006-2010).')


if __name__ == '__main__':
    main()
