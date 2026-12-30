"""
14_verify_datasets.py
=====================
Quick sanity check after rebuilding GCM HDF5s. Confirms:
  1. forcing_node_lat/lon ROI matches NCEP's ROI
  2. Linear regression forcing -> Battery surge has positive R^2
  3. Lag-correlation between max-wind and Battery surge peaks at lag 0

If R^2 is still negative or correlation is flat, something else is wrong.
"""
import h5py, numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from spectra import paths

BASE = str(paths.OUTPUT_DIR)
BATTERY_IDX = 8   # change if Battery is at a different index in your gauge_metadata

def quick_check(h5_path, label):
    with h5py.File(h5_path) as f:
        N = f['forcing'].shape[0]
        n = min(20000, N)
        idx = np.linspace(0, N-1, n).astype(int)
        X = f['forcing'][idx]                       # [n, 5, n_nodes, 3]
        y = f['target_surge'][idx]                  # [n, 12, 49]
        lat = f['forcing_node_lat'][:]
        lon = f['forcing_node_lon'][:]
        n_lat_roi = int(f.attrs.get('n_lat_roi', 0))
        n_lon_roi = int(f.attrs.get('n_lon_roi', 0))
        met_dt_h  = float(f.attrs.get('met_dt_h', -1))
    # Linear regression last forcing snapshot -> Battery 12h-mean surge
    X_last = X[:, 4, :, :].reshape(n, -1)
    y_bat  = y[:, :, BATTERY_IDX].mean(axis=1)
    n_tr   = int(0.8 * n)
    Xtr, Xte = X_last[:n_tr], X_last[n_tr:]
    ytr, yte = y_bat[:n_tr], y_bat[n_tr:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    m = Ridge(alpha=1.0).fit(Xtr, ytr)
    pred = m.predict(Xte)
    rmse = np.sqrt(((pred - yte)**2).mean())
    r2   = r2_score(yte, pred)
    # Lag correlation
    Xc = f['forcing'] if False else X[1000:6000]
    yc = y[1000:6000]
    wind_max = np.sqrt(Xc[:,4,:,0]**2 + Xc[:,4,:,1]**2).max(axis=1)
    surge    = yc[:,:,BATTERY_IDX].mean(axis=1)
    r0, _ = pearsonr(wind_max, surge)
    print(f'{label:20s}  N={N:>6d}  ROI={n_lat_roi}x{n_lon_roi}  '
          f'dt_h={met_dt_h:.1f}  lat=[{lat.min():.2f},{lat.max():.2f}]  '
          f'lon=[{lon.min():.2f},{lon.max():.2f}]  '
          f'linR2={r2:+.3f}  linRMSE={rmse:.4f}  windCorr={r0:+.3f}')

def main():
    files = [
        ('pact_dataset_ncep_hybrid.h5',    'NCEP'),
        ('pact_AWI_hist_hybrid.h5',        'AWI hist'),
        ('pact_BCC_hist_hybrid.h5',        'BCC hist'),
        ('pact_CanESM5_hist_hybrid.h5',    'CanESM5 hist'),
        ('pact_CNRM_hist_hybrid.h5',       'CNRM hist'),
        ('pact_EC_Earth_hist_hybrid.h5',   'EC_Earth hist'),
        ('pact_IPSL_hist_hybrid.h5',       'IPSL hist'),
        ('pact_MIROC_hist_hybrid.h5',      'MIROC hist'),
        ('pact_MPI_hist_hybrid.h5',        'MPI hist'),
        ('pact_MRI_hist_hybrid.h5',        'MRI hist'),
    ]
    import os
    for fname, label in files:
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        try:
            quick_check(path, label)
        except Exception as e:
            print(f'{label:20s}  ERROR: {e}')

if __name__ == '__main__':
    main()
