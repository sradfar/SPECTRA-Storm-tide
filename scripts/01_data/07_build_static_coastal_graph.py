"""
07_build_static_coastal_graph.py  
==================================
Extracts time-invariant coastal morphology features from the ADCIRC mesh for
SPECTRA-Hybrid.

Features per static-graph node:
  node_depth         : ADCIRC depth (m, positive = below MSL)
  node_coast_dist    : km to nearest land-boundary node (parsed from fort.14 footer)
  node_shelf50_dist  : km to nearest mesh node with depth ≈ 50 m (shelf-width proxy)
  node_depth_grad    : mean |depth gradient| over k-NN neighborhood (m / km)

Per-gauge: same features at the gauge's anchor mesh node.

Output: static_features.npz

Runs CPU-only, ~3-5 min.
"""
import os
import numpy as np
import h5py
from sklearn.neighbors import BallTree, NearestNeighbors
from spectra import paths

# =============================================================================
# CONFIG
# =============================================================================
FORT14_PATH = str(paths.ADCIRC_TIDE_DIR / '2006_2007/fort.14')
H5_PATH     = str(paths.OUTPUT_DIR / 'pact_dataset_ncep.h5')
OUT_PATH    = str(paths.OUTPUT_DIR / 'static_features.npz')

# Static graph ROI — coastal shelf in the forcing domain
ROI_LAT_MIN = 35.0
ROI_LAT_MAX = 47.0
ROI_LON_MIN = -78.0
ROI_LON_MAX = -65.0
MAX_DEPTH   = 200.0     # shelf cutoff for static graph membership
SHELF_DEPTH = 50.0      # define "shelf-50m" isobath
SHELF_BAND  = 10.0      # nodes with depth in [40, 60] m count as shelf-50m
K_NEIGHBORS = 8
EARTH_R_KM  = 6371.0088


# =============================================================================
# FORT.14 PARSER (nodes + land boundaries from footer)
# =============================================================================
def read_fort14(path):
    """
    Parse fort.14:
      lat[N], lon[N], depth[N]  : all mesh node positions and depths
      land_node_ids             : 0-indexed mesh node IDs on land boundaries
                                   (excludes open ocean boundary)
    """
    with open(path) as f:
        f.readline()                                       # AGRID
        n_elem, n_node = map(int, f.readline().split())
        lon = np.empty(n_node, dtype=np.float64)
        lat = np.empty(n_node, dtype=np.float64)
        dep = np.empty(n_node, dtype=np.float32)
        for i in range(n_node):
            parts = f.readline().split()
            lon[i] = float(parts[1])
            lat[i] = float(parts[2])
            dep[i] = float(parts[3])
        # Skip elements
        for _ in range(n_elem):
            f.readline()
        # ── Open boundaries (skip — these are the ocean edge, not coast) ────
        nope = int(f.readline().split()[0])
        neta = int(f.readline().split()[0])
        skipped = 0
        for _ in range(nope):
            cnt = int(f.readline().split()[0])
            for _ in range(cnt):
                f.readline()
                skipped += 1
        assert skipped == neta, f'open boundary node count mismatch: {skipped} vs {neta}'

        # ── Land boundaries — these ARE the coastline ───────────────────────
        nbou = int(f.readline().split()[0])
        nvel = int(f.readline().split()[0])
        land_ids = []
        for _ in range(nbou):
            header = f.readline().split()
            cnt    = int(header[0])
            # IBTYPE (header[1]) distinguishes mainland vs island vs internal barrier.
            # We take all land boundaries for coast-distance purposes.
            for _ in range(cnt):
                node_id = int(f.readline().split()[0])
                land_ids.append(node_id - 1)               # 1-indexed → 0-indexed
        assert len(land_ids) == nvel, f'land boundary count mismatch: {len(land_ids)} vs {nvel}'
    return lat, lon, dep, np.array(land_ids, dtype=np.int64)


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(f'Reading fort.14: {FORT14_PATH}')
    lat_all, lon_all, dep_all, land_ids = read_fort14(FORT14_PATH)
    n_all = len(lat_all)
    print(f'  {n_all} mesh nodes')
    print(f'  {len(land_ids)} land-boundary (coastline) nodes')

    # ── Subset to coastal shelf in ROI ──────────────────────────────────────
    mask = (
        (lat_all >= ROI_LAT_MIN) & (lat_all <= ROI_LAT_MAX) &
        (lon_all >= ROI_LON_MIN) & (lon_all <= ROI_LON_MAX) &
        (dep_all <  MAX_DEPTH)   & (dep_all > -10.0)
    )
    static_idx_in_mesh = np.where(mask)[0]
    lat = lat_all[static_idx_in_mesh].astype(np.float32)
    lon = lon_all[static_idx_in_mesh].astype(np.float32)
    dep = dep_all[static_idx_in_mesh].astype(np.float32)
    n_static = len(lat)
    print(f'\n  {n_static} static-graph nodes in ROI '
          f'(lat∈[{ROI_LAT_MIN},{ROI_LAT_MAX}], depth<{MAX_DEPTH}m)')

    all_pts = np.deg2rad(np.stack([lat, lon], axis=1))

    # ── Coast distance: to nearest mesh land-boundary node ──────────────────
    land_in_roi = land_ids[
        (lat_all[land_ids] >= ROI_LAT_MIN - 2) & (lat_all[land_ids] <= ROI_LAT_MAX + 2) &
        (lon_all[land_ids] >= ROI_LON_MIN - 2) & (lon_all[land_ids] <= ROI_LON_MAX + 2)
    ]
    print(f'\n  Land-boundary nodes in ROI: {len(land_in_roi)}')
    land_pts = np.deg2rad(np.stack([lat_all[land_in_roi], lon_all[land_in_roi]], axis=1))
    tree = BallTree(land_pts, metric='haversine')
    d_rad, _ = tree.query(all_pts, k=1)
    coast_dist = (d_rad[:, 0] * EARTH_R_KM).astype(np.float32)
    print(f'  coast_dist (km): min={coast_dist.min():.2f}  '
          f'med={np.median(coast_dist):.2f}  max={coast_dist.max():.2f}')

    # ── Shelf-50m distance: to nearest static-graph node with depth ≈ 50m ──
    shelf_mask = (dep > SHELF_DEPTH - SHELF_BAND) & (dep < SHELF_DEPTH + SHELF_BAND)
    n_shelf = int(shelf_mask.sum())
    print(f'\n  Shelf-50m band nodes ({SHELF_DEPTH}±{SHELF_BAND}m): {n_shelf}')
    if n_shelf < 10:
        print(f'  WARNING: very few shelf-band nodes, distances will be unreliable')
        shelf50_dist = np.full(n_static, np.nan, dtype=np.float32)
    else:
        shelf_pts = np.deg2rad(np.stack([lat[shelf_mask], lon[shelf_mask]], axis=1))
        tree_s = BallTree(shelf_pts, metric='haversine')
        d_rad_s, _ = tree_s.query(all_pts, k=1)
        shelf50_dist = (d_rad_s[:, 0] * EARTH_R_KM).astype(np.float32)
    print(f'  shelf50_dist (km): min={np.nanmin(shelf50_dist):.2f}  '
          f'med={np.nanmedian(shelf50_dist):.2f}  max={np.nanmax(shelf50_dist):.2f}')

    # ── k-NN graph (k=8) over static nodes ──────────────────────────────────
    print(f'\n  Building k-NN graph (k={K_NEIGHBORS}) on static nodes...')
    nbrs = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1, metric='haversine')
    nbrs.fit(all_pts)
    knn_dist_rad, knn_idx = nbrs.kneighbors(all_pts)
    knn_dist_rad = knn_dist_rad[:, 1:]                           # drop self
    knn_idx      = knn_idx[:, 1:]
    knn_dist_km  = knn_dist_rad * EARTH_R_KM

    # ── Depth gradient: mean |Δdepth / Δdistance| over k-NN ─────────────────
    depth_diff = np.abs(dep[knn_idx] - dep[:, None])             # [N, k]
    dist_safe  = np.maximum(knn_dist_km, 0.05)                    # avoid div-by-zero
    grad       = (depth_diff / dist_safe).mean(axis=1).astype(np.float32)
    print(f'  depth_gradient (m/km): min={grad.min():.2f}  '
          f'med={np.median(grad):.2f}  max={grad.max():.2f}')

    # ── Undirected edge_index for static graph ──────────────────────────────
    src = np.repeat(np.arange(n_static), K_NEIGHBORS)
    dst = knn_idx.ravel()
    edge_index = np.stack([
        np.concatenate([src, dst]),
        np.concatenate([dst, src]),
    ], axis=0).astype(np.int32)
    edge_index = np.unique(edge_index.T, axis=0).T.astype(np.int32)
    print(f'  edge_index shape: {edge_index.shape}')

    # ── Gauges → nearest static node + per-gauge features ───────────────────
    print(f'\nLoading gauge metadata from HDF5...')
    with h5py.File(H5_PATH, 'r') as f:
        g_lat    = f['gauge_metadata/lat'][:]
        g_lon    = f['gauge_metadata/lon'][:]
        g_name   = f['gauge_metadata/name'][:].astype(str)
        g_id     = f['gauge_metadata/gauge_id'][:].astype(str)
        g_anchor = f['gauge_metadata/anchor_mesh_idx'][:]
    n_gauges = len(g_lat)

    gauge_pts = np.deg2rad(np.stack([g_lat, g_lon], axis=1))
    tree_all = BallTree(all_pts, metric='haversine')
    _, gauge_nn = tree_all.query(gauge_pts, k=1)
    gauge_static_idx = gauge_nn[:, 0].astype(np.int32)

    # Per-gauge features (use anchor-mesh-node depth, static-node coast/shelf/grad)
    gauge_depth        = dep_all[g_anchor].astype(np.float32)
    gauge_coast_dist   = coast_dist[gauge_static_idx]
    gauge_shelf50_dist = shelf50_dist[gauge_static_idx]
    gauge_depth_grad   = grad[gauge_static_idx]

    print(f'\nPer-gauge static features (all {n_gauges} gauges):')
    print(f'  {"gauge_id":>9s} {"name":28s}  {"depth":>8s} {"coast":>7s} '
          f'{"shelf50":>8s} {"|grad|":>7s}')
    print(f'  {"":>9s} {"":28s}  {"(m)":>8s} {"(km)":>7s} {"(km)":>8s} {"(m/km)":>7s}')
    for i in range(n_gauges):
        print(f'  {g_id[i]:>9s} {g_name[i][:28]:28s}  '
              f'{gauge_depth[i]:>8.2f} {gauge_coast_dist[i]:>7.2f} '
              f'{gauge_shelf50_dist[i]:>8.2f} {gauge_depth_grad[i]:>7.3f}')

    # ── Save ────────────────────────────────────────────────────────────────
    np.savez_compressed(
        OUT_PATH,
        node_lat=lat,
        node_lon=lon,
        node_depth=dep,
        node_coast_dist=coast_dist,
        node_shelf50_dist=shelf50_dist,
        node_depth_grad=grad,
        edge_index=edge_index,
        gauge_static_idx=gauge_static_idx,
        gauge_depth=gauge_depth,
        gauge_coast_dist=gauge_coast_dist,
        gauge_shelf50_dist=gauge_shelf50_dist,
        gauge_depth_grad=gauge_depth_grad,
        roi=np.array([ROI_LAT_MIN, ROI_LAT_MAX, ROI_LON_MIN, ROI_LON_MAX], dtype=np.float32),
    )
    print(f'\nWrote {OUT_PATH}')
    print(f'  n_static={n_static}  n_edges={edge_index.shape[1]}  n_gauges={n_gauges}')
    print(f'  per-node features: depth, coast_dist, shelf50_dist, depth_grad  (4)')
    print(f'  per-gauge features: same 4 + lat + lon + M2_amp + M2_sin + M2_cos  (9)')


if __name__ == '__main__':
    main()
