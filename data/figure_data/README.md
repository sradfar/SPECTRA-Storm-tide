# Figure data for "Deep Learning of Spatially Coherent Probabilistic Coastal Water Level Dynamics"

One CSV per figure; water levels and errors in metres. Figure 2 is a schematic and has no data.

## fig01_adcirc_domain_validation.csv
Panel A: gauge locations (lat, lon in degrees). Panel C: paired storm-tide event peaks, ADCIRC vs NOAA (m, MSL datum), one row per paired event. Bathymetry and mesh (panels A, B) are drawn from the ADCIRC mesh file.
Rows: 2771

## fig03_per_gauge_rmse_historical.csv
Per-gauge test-set RMSE of the ensemble median against ADCIRC (m). One map pair per configuration: left map rmse_all_m (all hours, all 12 horizons), right map rmse_top5pct_m (gauge-specific upper 5% of ADCIRC storm-tide peaks, peak searched over horizons 1-6).
Rows: 392

## fig04_per_gauge_rmse_future.csv
Per-gauge test-set RMSE of the ensemble median against ADCIRC (m). One map pair per configuration: left map rmse_all_m (all hours, all 12 horizons), right map rmse_top5pct_m (gauge-specific upper 5% of ADCIRC storm-tide peaks, peak searched over horizons 1-6).
Rows: 343

## fig06_per_gauge_error_vs_noaa.csv
Per-gauge error against NOAA observations, 2011-2014 (m). Top row: ADCIRC with the matched correction; middle: SPECTRA with the frozen-context correction; bottom: percent improvement of SPECTRA over corrected ADCIRC (positive = SPECTRA lower error). Left column all-time RMSE, right column RMSE for the gauge-specific upper 5% of observed storm tide.
Rows: 43

## fig05_spatial_coherence_MRI.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities. Panel M rows: network-mean excess joint exceedance probability above independence for each of the 14 GCM configurations.
Rows: 2366

## figS01_spatial_coherence_NCEP.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS02_spatial_coherence_AWI_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS03_spatial_coherence_AWI_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS04_spatial_coherence_BCC_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS05_spatial_coherence_BCC_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS06_spatial_coherence_CNRM_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS07_spatial_coherence_CNRM_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS08_spatial_coherence_IPSL_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS09_spatial_coherence_IPSL_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS10_spatial_coherence_MIROC_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS11_spatial_coherence_MIROC_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS12_spatial_coherence_MPI_PAST.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176

## figS13_spatial_coherence_MPI_FUTURE.csv
Pairwise statistics for the 1,176 gauge pairs (i<j; i, j are the matrix axes of the heatmaps, gauge order as in the test predictions). Heatmaps: obs_corr (ADCIRC), pred_corr_median (ensemble median), pred_corr_samp_mean (mean of per-member correlations); matrices are symmetric with unit diagonal. Scatter panels: pred_corr_median vs obs_corr, pred_corr_samp_mean vs obs_corr, pred_joint_samp_mean vs obs_joint_prob (joint exceedance of the gauge-specific 95th percentile). indep_joint_prob = product of marginal exceedance probabilities.
Rows: 1176
