# SPECTRA-Storm-tide

Code and figure data for

> Radfar, S., Lin, N., & Rahnemoonfar, M. *Deep Learning of Spatially Coherent Probabilistic Coastal Water Level Dynamics.* Water Resources Research.

SPECTRA is a probabilistic deep-learning emulator of ADCIRC storm tide at 49 NOAA tide gauges along the US East Coast. It maps multi-step atmospheric forcing to 12-hour storm-tide trajectories at all gauges jointly. The model combines graph encoders of the forcing field and the static coastal mesh, station-conditioned cross-attention, a temporal Transformer and a conditional variational decoder with a peak-aware tail head. It returns a 50-member ensemble whose members keep the cross-gauge dependence of the ADCIRC target. The model is trained on NCEP/NCAR reanalysis and seven CMIP6 GCMs (historical and future periods), and an observation-informed correction maps the ensemble to NOAA observations.

## Repository layout

```
spectra/                     model, datasets, losses, training and correction code (importable package)
  paths.py                   all filesystem locations, set by environment variables
  config.py                  GCMs, splits and per-run paths
  backbone.py, emulator.py   SPECTRA architecture (deterministic backbone, probabilistic emulator)
  datasets_ncep.py, datasets_gcm.py, losses.py, m2_phasor.py
  training.py, train_gcm.py  training loops (NCEP reference and per-GCM)
  observations.py, events.py comparison with NOAA observations
  correction/                observation-informed correction (output-level mapping, frozen-context ridge)
scripts/                     pipeline, in run order
  01_data/                   dataset construction from ADCIRC output and NOAA records
  02_train/                  model training
  03_evaluate/               skill, spatial coherence, tables
  04_observational_correction/
  05_analysis/               supporting analyses and figure-data export
  06_ablations/              architecture, loss and decoder ablations
  07_pact_split_benchmark/   self-contained SPECTRA run on the PACT data split
figures/                     scripts that draw the manuscript figures from data/figure_data/
data/figure_data/            one CSV per figure with the plotted numbers (see its README.md)
slurm/                       job templates
```

## Installation

```bash
conda env create -f environment.yml      # or: pip install -e .
conda activate spectra
```

Install the PyTorch build that matches your CUDA version (https://pytorch.org/get-started/locally/). Scripts are run from the repository root, with the package installed (`pip install -e .`).

## Redrawing the figures

No model or simulation output is needed:

```bash
python figures/make_figures.py           # writes figures/output/*.png
```

This draws Figures 3–6 and S1–S13. Figure 1 panels A–B show the ADCIRC mesh and bathymetry, which come from the mesh file; the gauge locations and event peaks plotted in Figure 1 are in `data/figure_data/fig01_adcirc_domain_validation.csv`. Figure 2 is a schematic; its TikZ source is `figures/fig02_architecture.tex` (`pdflatex fig02_architecture.tex`). Figure S14 is drawn by `scripts/05_analysis/member_coherence_and_horizons.py` from the model outputs.

## Input data

The full pipeline needs data that are not distributed here:

* **ADCIRC simulations** of storm tide and tide-only water levels (`fort.63.nc`, with forcing `fort.22` and run settings `fort.15`) for the NCEP/NCAR reanalysis (1979–2014 cold seasons) and the CMIP6 historical (1979–2014) and future (2070–2099) periods, described in Liu et al. (2026, PACT).
* **NOAA CO-OPS** hourly water levels and predicted tides at the 49 gauges, downloaded with `scripts/01_data/noaa/download_noaa_observations.m`.
* The **ADCIRC mesh** (`fort.14`) and **Natural Earth** coastlines for maps.

Locations are set in `spectra/paths.py` through environment variables:

| Variable | Contents | Default |
|---|---|---|
| `SPECTRA_WORK_DIR` | working directory | current directory |
| `SPECTRA_OUTPUT_DIR` | datasets, trained runs, results | `$SPECTRA_WORK_DIR/outputs` |
| `SPECTRA_ADCIRC_DIR` | ADCIRC runs, with `NCEP_NCARV2/`, `CMIP6_ETC/`, `Tidal/` | `$SPECTRA_WORK_DIR/adcirc` |
| `SPECTRA_NOAA_DIR` | NOAA hourly records | `$SPECTRA_WORK_DIR/noaa_obs` |
| `SPECTRA_MESH_FILE` | ADCIRC `fort.14` | `$SPECTRA_ADCIRC_DIR/Tidal/2006_2007/fort.14` |
| `SPECTRA_NATURAL_EARTH_DIR` | Natural Earth shapefiles | `$SPECTRA_WORK_DIR/natural_earth` |

The gauge-to-mesh-node table `gauge_node_map.csv` is read from `$SPECTRA_WORK_DIR/adcirc_surge/`.

## Pipeline

Each script holds its settings in a block at the top; run it from the repository root, e.g. `python scripts/01_data/03_build_ncep_dataset.py`. GPU steps are marked; `slurm/` has job templates.

| Step | Scripts | Produces | Paper |
|---|---|---|---|
| Data | `01_data/01`–`08` | NCEP training HDF5 with tide and surge, static coastal graph, normalization | Section 2 |
| | `01_data/09`–`14` | the same for each GCM, historical and future | Table 1 |
| Train (GPU) | `02_train/train_ncep.py` | NCEP-forced SPECTRA | Table 2, 3 |
| | `02_train/train_gcm.py` | 14 GCM-forced runs (array task per GCM and split) | Tables 2, 3, Figures 3–4 |
| Evaluate | `03_evaluate/01_spatial_coherence_*.py` | pairwise correlation and joint exceedance | Table 3, Figures 5, S1–S13 |
| | `03_evaluate/02_per_gauge_metrics.py` | per-gauge skill CSVs | Figures 3–4 |
| | `03_evaluate/03_spatial_error_persistence.py`, `04_tail_forcing_diagnostics.py` | past–future persistence and tail forcing | Table S2 |
| | `03_evaluate/05_make_tables.py` | deterministic, probabilistic and persistence tables | Tables 2, 3, S2 |
| | `03_evaluate/06_inference_timing.py` (GPU) | inference time | Table 4 |
| | `03_evaluate/raw_skill_vs_noaa.py` | raw skill against NOAA | Table 5 |
| Observation-informed correction | `04_observational_correction/01`–`07` | observation dataset, matched ADCIRC correction, frozen-context ridge correction of SPECTRA, comparison | Table 5, Figure 6 |
| | `04_observational_correction/05`, `08`, `09` | hyperparameter search, correction-limit and boundary sensitivity | Tables D1, D2 |
| Analysis | `05_analysis/adcirc_vs_noaa_event_peaks.py`, `adcirc_noaa_reconciliation.py` | ADCIRC event peaks against NOAA | Section 2.1, Figure 1C |
| | `05_analysis/event_counts.py` | independent events per partition | Table S3 |
| | `05_analysis/compute_cost.py` | training and inference cost | Table S4 |
| | `05_analysis/member_coherence_and_horizons.py` | per-member coherence, skill by horizon, event trajectories | Table S5, Figure S14 |
| | `05_analysis/historical_model_on_future_forcing.py` (GPU, stage A) | historical-trained model evaluated on future forcing | Section 3 |
| | `05_analysis/export_figure_data.py` | `figure_data/*.csv` | all figures |
| Ablations (GPU) | `06_ablations/run_ablation.py`, `make_ablation_tables.py` | ablation runs and tables | Tables B1–B2, C1–C3 |
| PACT split | `07_pact_split_benchmark/train_spectra_pact_split.py` (GPU) | SPECTRA trained and tested on the PACT split | Table S1 |

`07_pact_split_benchmark/` is self-contained: edit its `config.py`, then run `train_spectra_pact_split.py`.

## License

MIT (see `LICENSE`). The figure data in `data/figure_data/` are released under the same terms.
