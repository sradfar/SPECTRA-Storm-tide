"""Export one CSV per manuscript figure with the final plotted numbers, so every
panel can be redrawn without the model or the analysis pipeline.

Reads exactly the files the plotting scripts read:
  Fig 1   adcirc_noaa_reconciliation/events_all_seasons.csv (panel C), gauge metadata (panel A)
  Fig 3-4 {run}/test_per_gauge.csv ('rmse') and
          {run}/test_peak_metrics_pact_table3.csv (storm_tide, top_pct=5)
          -> figures/make_figures.py
  Fig 5, S1-S13
          {run}/test_spatial_coherence.csv, {run}/test_spatial_coherence_summary.json
          -> figures/make_figures.py
  Fig 6   observation_correction/correction_comparison_per_gauge.csv
          -> figures/make_figures.py
Writes outputs/figure_data/*.csv and README.md.
Figure 2 (architecture schematic) has no data. Panels 1A/1B also show the
ADCIRC mesh and bathymetry, which come from the mesh file, not a CSV.
"""
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from spectra import paths

BASE = paths.OUTPUT_DIR
NCEP_RUN = 'spectra_ncep'
META_H5 = BASE / 'pact_dataset_ncep_hybrid.h5'
OUT = BASE / 'figure_data'
GCMS = ['MPI', 'AWI', 'MRI', 'BCC', 'MIROC', 'CNRM', 'IPSL']
SI_ORDER = ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI']          # S2-S13
PERIOD = {'past_only': 'historical 2008-2014', 'future_period': 'future 2070-2099'}
METHOD_ADCIRC = 'adcirc_probabilistic_discrepancy'
METHOD_SPECTRA = 'spectra_frozen_context_final_prob'
README = []


def gauge_meta():
    with h5py.File(META_H5, 'r') as f:
        g = f['gauge_metadata']
        return pd.DataFrame(dict(gauge_id=g['gauge_id'][:].astype(str),
                                 gauge_name=g['name'][:].astype(str),
                                 state=g['state'][:].astype(str),
                                 lat=g['lat'][:], lon=g['lon'][:]))


def write(df, name, doc):
    df.to_csv(OUT / name, index=False, float_format='%.6g')
    README.append(f'## {name}\n{doc}\nRows: {len(df)}\n')
    print(f'wrote {name:34s} rows={len(df)}')


def run_dir(gcm, split):
    return BASE / (NCEP_RUN if gcm == 'NCEP' else f'spectra_{gcm}_{split}')


# ---------------------------------------------------------------- Figure 1
def fig01(meta):
    a = meta.assign(panel='A')
    ev = pd.read_csv(BASE / 'adcirc_noaa_reconciliation' / 'events_all_seasons.csv', dtype={'gauge_id': str})
    c = ev.merge(meta, on='gauge_id', how='left').assign(panel='C')
    c = c.rename(columns={'obs_peak': 'noaa_peak_m', 'adcirc_peak': 'adcirc_peak_m',
                          'dt_h': 'adcirc_minus_noaa_peak_time_h'})
    cols = ['panel', 'gauge_id', 'gauge_name', 'state', 'lat', 'lon', 'year',
            'noaa_peak_m', 'adcirc_peak_m', 'adcirc_minus_noaa_peak_time_h']
    df = pd.concat([a, c], ignore_index=True).reindex(columns=cols)
    write(df, 'fig01_adcirc_domain_validation.csv',
          'Panel A: gauge locations (lat, lon in degrees). Panel C: paired storm-tide '
          'event peaks, ADCIRC vs NOAA (m, MSL datum), one row per paired event. '
          'Bathymetry and mesh (panels A, B) are drawn from the ADCIRC mesh file.')


# ------------------------------------------------------------ Figures 3-4
def gauge_skill(gcm, split, meta):
    rd = run_dir(gcm, split)
    r = pd.read_csv(rd / 'test_per_gauge.csv', dtype={'gauge_id': str})[['gauge_id', 'rmse']]
    p = pd.read_csv(rd / 'test_peak_metrics_pact_table3.csv', dtype={'gauge_id': str})
    p = p[(p['target'] == 'storm_tide') & np.isclose(p['top_pct'].astype(float), 5.0)]
    df = meta.merge(r, on='gauge_id', how='left').merge(
        p[['gauge_id', 'peak_rmse']], on='gauge_id', how='left')
    label = 'NCEP reanalysis 2011-2014' if gcm == 'NCEP' else f'{gcm} {PERIOD[split]}'
    return df.rename(columns={'rmse': 'rmse_all_m', 'peak_rmse': 'rmse_top5pct_m'}).assign(
        configuration=label, forcing=gcm, split=split or 'ncep')


def fig03_04(meta):
    cols = ['configuration', 'forcing', 'split', 'gauge_id', 'gauge_name', 'state',
            'lat', 'lon', 'rmse_all_m', 'rmse_top5pct_m']
    past = pd.concat([gauge_skill('NCEP', None, meta)] +
                     [gauge_skill(g, 'past_only', meta) for g in GCMS], ignore_index=True)
    fut = pd.concat([gauge_skill(g, 'future_period', meta) for g in GCMS], ignore_index=True)
    doc = ('Per-gauge test-set RMSE of the ensemble median against ADCIRC (m). One map '
           'pair per configuration: left map rmse_all_m (all hours, all 12 horizons), '
           'right map rmse_top5pct_m (gauge-specific upper 5% of ADCIRC storm-tide peaks, '
           'peak searched over horizons 1-6).')
    write(past[cols], 'fig03_per_gauge_rmse_historical.csv', doc)
    write(fut[cols], 'fig04_per_gauge_rmse_future.csv', doc)


# ------------------------------------------------------- Figure 5, S1-S13
def pairs(gcm, split):
    rd = run_dir(gcm, split)
    p = pd.read_csv(rd / 'test_spatial_coherence.csv')
    gid = np.load(rd / 'test_preds.npz')['gauge_ids'].astype(str)
    p.insert(2, 'gauge_id_i', gid[p['i'].astype(int)])
    p.insert(3, 'gauge_id_j', gid[p['j'].astype(int)])
    return p


PAIR_DOC = ('Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix '
            'axes of the heatmaps, gauge order as in the test predictions). Heatmaps: '
            'obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean '
            '(mean of per-member correlations); matrices are symmetric with unit '
            'diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean '
            'vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the '
            'gauge-specific 95th percentile). indep_joint_prob = product of marginal '
            'exceedance probabilities.')


def fig05_si():
    a = pairs('MRI', 'past_only').assign(panels='A-F', configuration='MRI historical 2008-2014')
    g = pairs('MRI', 'future_period').assign(panels='G-L', configuration='MRI future 2070-2099')
    m = []
    for gcm in GCMS:
        for split in ('past_only', 'future_period'):
            with open(run_dir(gcm, split) / 'test_spatial_coherence_summary.json') as f:
                d = json.load(f)['dependence']
            m.append(dict(panels='M', configuration=f'{gcm} {PERIOD[split]}',
                          excess_joint_adcirc=d['obs_mean'],
                          excess_joint_ensemble_median=d['pred_median_mean'],
                          excess_joint_per_sample_mean=d['pred_samp_mean_mean']))
    df = pd.concat([a, g, pd.DataFrame(m)], ignore_index=True)
    lead = ['panels', 'configuration']
    df = df[lead + [c for c in df.columns if c not in lead]]
    write(df, 'fig05_spatial_coherence_MRI.csv',
          PAIR_DOC + ' Panel M rows: network-mean excess joint exceedance probability '
          'above independence for each of the 14 GCM configurations.')
    si = [('NCEP', None, 'NCEP reanalysis 2011-2014')]
    for gcm in SI_ORDER:
        si += [(gcm, 'past_only', f'{gcm} historical 2008-2014'),
               (gcm, 'future_period', f'{gcm} future 2070-2099')]
    for k, (gcm, split, label) in enumerate(si, start=1):
        tag = 'NCEP' if gcm == 'NCEP' else f'{gcm}_{"PAST" if split == "past_only" else "FUTURE"}'
        df = pairs(gcm, split).assign(configuration=label)
        df = df[['configuration'] + [c for c in df.columns if c != 'configuration']]
        write(df, f'figS{k:02d}_spatial_coherence_{tag}.csv', PAIR_DOC)


# ---------------------------------------------------------------- Figure 6
def fig06(meta):
    c = pd.read_csv(BASE / 'observation_correction' / 'correction_comparison_per_gauge.csv',
                    dtype={'gauge_id': str})
    a = c[c['method_id'] == METHOD_ADCIRC][['gauge_id', 'rmse', 'peak_rmse']]
    s = c[c['method_id'] == METHOD_SPECTRA][['gauge_id', 'rmse', 'peak_rmse']]
    df = meta.merge(a, on='gauge_id').merge(s, on='gauge_id', suffixes=('_adcirc', '_spectra'))
    df = df.dropna(subset=['rmse_adcirc', 'peak_rmse_adcirc', 'rmse_spectra', 'peak_rmse_spectra'])
    df['improvement_rmse_pct'] = (df['rmse_adcirc'] - df['rmse_spectra']) / df['rmse_adcirc'] * 100
    df['improvement_peak_rmse_pct'] = ((df['peak_rmse_adcirc'] - df['peak_rmse_spectra'])
                                       / df['peak_rmse_adcirc'] * 100)
    df = df.rename(columns={'rmse_adcirc': 'rmse_adcirc_corrected_m',
                            'peak_rmse_adcirc': 'rmse_top5pct_adcirc_corrected_m',
                            'rmse_spectra': 'rmse_spectra_frozen_context_m',
                            'peak_rmse_spectra': 'rmse_top5pct_spectra_frozen_context_m'})
    write(df, 'fig06_per_gauge_error_vs_noaa.csv',
          'Per-gauge error against NOAA observations, 2011-2014 (m). Top row: ADCIRC with '
          'the matched correction; middle: SPECTRA with the frozen-context correction; '
          'bottom: percent improvement of SPECTRA over corrected ADCIRC (positive = '
          'SPECTRA lower error). Left column all-time RMSE, right column RMSE for the '
          'gauge-specific upper 5% of observed storm tide.')


def main():
    OUT.mkdir(exist_ok=True)
    meta = gauge_meta()
    for f in (fig01, fig03_04, fig06):
        try:
            f(meta)
        except FileNotFoundError as e:
            print(f'SKIP {f.__name__}: missing {e.filename}')
    fig05_si()
    with open(OUT / 'README.md', 'w') as f:
        f.write('# Figure data for "Deep Learning of Spatially Coherent Probabilistic '
                'Coastal Water Level Dynamics"\n\nOne CSV per figure; water levels and '
                'errors in metres. Figure 2 is a schematic and has no data.\n\n')
        f.write('\n'.join(README))
    print('wrote README.md')


if __name__ == '__main__':
    main()
