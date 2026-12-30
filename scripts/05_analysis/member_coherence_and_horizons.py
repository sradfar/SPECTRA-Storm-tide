"""
member_coherence_and_horizons.py
================================
Per-member spatial coherence, forecast-horizon skill and window continuity. CPU only; reads existing
{run}/test_preds.npz (P_samples [K,N,G,H] storm tide, P_median, O, T, S)
and {run}/best_model.pt (scalar log_sigma_const).

Part 1  Per-member spatial dependence and joint exceedance
      - per member k: pairwise-correlation RMSE vs ADCIRC, joint-exceedance
        (ADCIRC 95th pct per gauge) RMSE vs ADCIRC, mean excess dependence
      - spread across members (median, 5th, 95th pct)
      - noise-corrected per-member correlation: members are
        mu(c, z_k) + sigma_y * eps (eps i.i.d. per gauge/horizon), so
        cov is unchanged and var is inflated by sigma_y^2; the corrected
        correlation uses var - sigma_y^2.
Part 2  Temporal behaviour of the 12-h windows (6-h origin stride)
      - RMSE / CRPS / Cov90 by forecast horizon
      - consecutive origins identified by target overlap
        (O[n, :, 6:] == O[n+1, :, :6]); overlap disagreement between the two
        forecasts of the same hour
      - stitched continuous series (h = 1..6 of each origin): hourly
        increment error at window seams vs inside windows (median and
        members)
      - multi-day event figure (top ADCIRC events, 4 benchmark gauges)

Usage:
  python member_coherence_and_horizons_coherence_temporal.py                 # 14 GCM runs
  python member_coherence_and_horizons_coherence_temporal.py --runs spectra_ncep
Outputs: outputs/member_coherence_and_horizons/{run}/ and outputs/member_coherence_and_horizons/summary_*.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from spectra import paths

BASE = paths.OUTPUT_DIR
GCMS = ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI', 'MRI']
DEFAULT_RUNS = ([f'spectra_{g}_past_only' for g in GCMS]
                + [f'spectra_{g}_future_period' for g in GCMS])
EVENT_RUNS = {'spectra_MRI_past_only', 'spectra_MRI_future_period',
              'spectra_ncep'}
EVENT_GAUGES = ['8518750', '8443970', '8557380', '8638901']   # Battery, Boston, Lewes, CBBT
Q_EXC = 0.95
STRIDE = 6


# ----------------------------------------------------------------------------
def load_sigma_y(run_dir):
    import torch
    try:
        ck = torch.load(run_dir / 'best_model.pt', map_location='cpu', weights_only=False)
    except TypeError:
        ck = torch.load(run_dir / 'best_model.pt', map_location='cpu')
    st = ck.get('state', ck.get('model_state_dict', ck))
    return float(np.exp(st['log_sigma_const'].item())), int(ck.get('epoch', -1))


def corr_matrix(x):                       # x [M, G]
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    cov = x.T @ x / x.shape[0]
    var = np.diag(cov).copy()
    return cov, var


def to_corr(cov, var):
    d = np.sqrt(np.outer(var, var))
    with np.errstate(invalid='ignore', divide='ignore'):
        return cov / d


def joint_exc(x, thr):                    # x [M, G]
    e = (x > thr[None, :]).astype(np.float64)
    return e.T @ e / e.shape[0]


def flat(a):                              # [N, G, H] -> [N*H, G]
    return a.transpose(0, 2, 1).reshape(-1, a.shape[1])


def crps_ens(samples, y):                 # samples [K, ...], y [...]
    K = samples.shape[0]
    t1 = np.abs(samples - y[None]).mean(axis=0)
    s = np.sort(samples, axis=0)
    w = (2 * np.arange(1, K + 1) - K - 1).reshape((K,) + (1,) * (samples.ndim - 1))
    t2 = (w * s).sum(axis=0) / (K * K)    # = 0.5 * E|X - X'|
    return t1 - t2


def pct(v):
    v = np.asarray(v, dtype=np.float64)
    return dict(median=float(np.median(v)), p05=float(np.percentile(v, 5)),
                p95=float(np.percentile(v, 95)))


# ----------------------------------------------------------------------------
def r11(P, O, T, sigma_y, off):
    K, N, G, H = P.shape
    Os = flat(O - T)
    cov_o, var_o = corr_matrix(Os)
    rho_o = to_corr(cov_o, var_o)
    thr = np.quantile(Os, Q_EXC, axis=0)
    J_o = joint_exc(Os, thr)
    marg_o = np.diag(J_o)
    D_o = (J_o - np.outer(marg_o, marg_o))[off]

    Pmed = np.median(P, axis=0)
    Ms = flat(Pmed - T)
    cov_m, var_m = corr_matrix(Ms)
    rho_med = to_corr(cov_m, var_m)
    J_med = joint_exc(Ms, thr)

    rec = dict(corr_rmse=[], corr_rmse_noise_corrected=[], joint_rmse=[],
               excess_dep_mean=[], noise_share_mean=[])
    rho_k_sum = np.zeros((G, G))
    J_k_sum = np.zeros((G, G))
    for k in range(K):
        X = flat(P[k] - T)
        cov_k, var_k = corr_matrix(X)
        rho_k = to_corr(cov_k, var_k)
        var_dn = np.clip(var_k - sigma_y ** 2, 1e-12, None)
        rho_dn = to_corr(cov_k, var_dn)
        J_k = joint_exc(X, thr)
        mk = np.diag(J_k)
        rec['corr_rmse'].append(np.sqrt(np.nanmean((rho_k - rho_o)[off] ** 2)))
        rec['corr_rmse_noise_corrected'].append(np.sqrt(np.nanmean((rho_dn - rho_o)[off] ** 2)))
        rec['joint_rmse'].append(np.sqrt(np.mean((J_k - J_o)[off] ** 2)))
        rec['excess_dep_mean'].append(float(np.mean((J_k - np.outer(mk, mk))[off])))
        rec['noise_share_mean'].append(float(np.mean(sigma_y ** 2 / var_k)))
        rho_k_sum += rho_k
        J_k_sum += J_k

    rho_mean = rho_k_sum / K
    out = dict(
        K=K, sigma_y=sigma_y,
        adcirc_corr_mean=float(np.nanmean(rho_o[off])),
        median_corr_rmse=float(np.sqrt(np.nanmean((rho_med - rho_o)[off] ** 2))),
        median_joint_rmse=float(np.sqrt(np.mean((J_med - J_o)[off] ** 2))),
        member_mean_corr_rmse=float(np.sqrt(np.nanmean((rho_mean - rho_o)[off] ** 2))),
        member_mean_joint_rmse=float(np.sqrt(np.mean((J_k_sum / K - J_o)[off] ** 2))),
        adcirc_excess_dep_mean=float(D_o.mean()),
        median_excess_dep_mean=float(np.mean((J_med - np.outer(np.diag(J_med), np.diag(J_med)))[off])),
    )
    for key, v in rec.items():
        out[f'member_{key}'] = pct(v)
    return out


def consecutive_mask(O, S):
    same_season = S[1:] == S[:-1]
    overlap = np.all(np.isclose(O[:-1, :, STRIDE:], O[1:, :, :O.shape[2] - STRIDE],
                                atol=1e-4), axis=(1, 2))
    return same_season & overlap                      # [N-1]: n and n+1 are 6 h apart


def segments(cons):
    segs, start = [], 0
    for n, c in enumerate(cons):
        if not c:
            segs.append((start, n)); start = n + 1
    segs.append((start, len(cons)))
    return [(a, b) for a, b in segs if b > a]          # inclusive index ranges, >= 2 origins


def stitch(A, a, b):                                    # A [N, G, H] -> [G, (b-a+1)*6]
    return np.concatenate([A[n, :, :STRIDE] for n in range(a, b + 1)], axis=1)


def r13(P, O):
    Pmed = np.median(P, axis=0)
    # by horizon
    err = Pmed - O
    rmse_h = np.sqrt(np.mean(err ** 2, axis=0)).mean(axis=0)            # 49-gauge mean RMSE per h
    crps_h = crps_ens(P, O).mean(axis=(0, 1))
    q05, q95 = np.quantile(P, [0.05, 0.95], axis=0)
    cov_h = ((O >= q05) & (O <= q95)).mean(axis=(0, 1))
    return dict(rmse_by_h=rmse_h.tolist(), crps_by_h=crps_h.tolist(), cov90_by_h=cov_h.tolist())


def r13_seams(P, O, T, S, sigma_y, gauge_ids, gauge_names, outdir, make_fig):
    K, N, G, H = P.shape
    Pmed = np.median(P, axis=0)
    cons = consecutive_mask(O, S)
    n_pairs = int(cons.sum())
    idx = np.where(cons)[0]
    # overlap disagreement: forecasts of the same hour from origins n (h=7..12) and n+1 (h=1..6)
    d_ov = Pmed[idx][:, :, STRIDE:] - Pmed[idx + 1][:, :, :H - STRIDE]
    e_old = Pmed[idx][:, :, STRIDE:] - O[idx][:, :, STRIDE:]
    e_new = Pmed[idx + 1][:, :, :H - STRIDE] - O[idx + 1][:, :, :H - STRIDE]
    ov = dict(n_consecutive_pairs=n_pairs, n_origins=N,
              overlap_disagreement_rmse=float(np.sqrt(np.mean(d_ov ** 2))),
              rmse_older_forecast=float(np.sqrt(np.mean(e_old ** 2))),
              rmse_newer_forecast=float(np.sqrt(np.mean(e_new ** 2))))

    # stitched increments
    segs = segments(cons)
    seam_m, int_m, seam_k, int_k = [], [], [], []
    n_hours = 0
    for a, b in segs:
        yo = stitch(O, a, b)
        ym = stitch(Pmed, a, b)
        L = yo.shape[1]
        n_hours += L
        seam = np.zeros(L - 1, bool)
        seam[STRIDE - 1::STRIDE] = True                 # step from h=6 of n to h=1 of n+1
        dm = np.diff(ym, axis=1) - np.diff(yo, axis=1)
        seam_m.append(dm[:, seam]); int_m.append(dm[:, ~seam])
        for k in range(0, K, 5):                        # 10 of 50 members is enough for the statistic
            dk = np.diff(stitch(P[k], a, b), axis=1) - np.diff(yo, axis=1)
            seam_k.append(dk[:, seam]); int_k.append(dk[:, ~seam])
    cat = lambda L: np.concatenate(L, axis=1)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    st = dict(n_segments=len(segs), stitched_hours=int(n_hours),
              median_increment_err_rmse_seam=rms(cat(seam_m)),
              median_increment_err_rmse_interior=rms(cat(int_m)),
              member_increment_err_rmse_seam=rms(cat(seam_k)),
              member_increment_err_rmse_interior=rms(cat(int_k)),
              white_noise_floor_sqrt2_sigma=float(np.sqrt(2) * sigma_y))

    if make_fig:
        event_figure(P, O, T, segs, gauge_ids, gauge_names, outdir)
    return dict(overlap=ov, stitched=st)


def event_figure(P, O, T, segs, gauge_ids, gauge_names, outdir, n_events=3, half_days=3):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gidx = [int(np.where(gauge_ids == g)[0][0]) for g in EVENT_GAUGES if g in gauge_ids]
    # top events by ADCIRC network-mean surge (O - T), one per continuous segment
    cands = []
    for a, b in segs:
        yo = stitch(O, a, b)
        m = (yo - stitch(T, a, b)).mean(axis=0)
        cands.append((a, b, yo, m))
    picks = []
    for a, b, yo, m in cands:
        for t in np.argsort(m)[::-1]:
            picks.append((m[t], a, b, int(t)))
            break
    picks = sorted(picks, reverse=True)[:n_events]
    hw = half_days * 24
    fig, axes = plt.subplots(len(picks), len(gidx), figsize=(3.2 * len(gidx), 2.4 * len(picks)),
                             squeeze=False, sharex='row')
    saved = {}
    for r, (_, a, b, t) in enumerate(picks):
        yo = stitch(O, a, b)
        mem = np.stack([stitch(P[k], a, b) for k in range(P.shape[0])], 0)
        lo, md, hi = np.quantile(mem, [0.05, 0.5, 0.95], axis=0)
        s0, s1 = max(0, t - hw), min(yo.shape[1], t + hw)
        x = np.arange(s0, s1) - t
        for c, g in enumerate(gidx):
            ax = axes[r, c]
            ax.fill_between(x, lo[g, s0:s1], hi[g, s0:s1], alpha=0.3, lw=0, label='SPECTRA 90% interval')
            ax.plot(x, md[g, s0:s1], lw=1.2, label='SPECTRA median')
            ax.plot(x, yo[g, s0:s1], 'k', lw=1.0, label='ADCIRC')
            if r == 0:
                ax.set_title(f'{gauge_names[g]} ({gauge_ids[g]})', fontsize=9)
            if c == 0:
                ax.set_ylabel('Storm tide (m)')
            if r == len(picks) - 1:
                ax.set_xlabel('Hours from event peak')
        saved[f'event{r}'] = dict(seg=(a, b), peak_hour=t, adcirc=yo[gidx, s0:s1],
                                  median=md[gidx, s0:s1], q05=lo[gidx, s0:s1], q95=hi[gidx, s0:s1])
    axes[0, 0].legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    fig.savefig(outdir / 'event_trajectories.png', dpi=200)
    plt.close(fig)
    np.save(outdir / 'event_trajectories.npy', saved, allow_pickle=True)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--base', default=str(BASE))
    args = ap.parse_args()
    base = Path(args.base)
    root = base / 'member_coherence_and_horizons'
    root.mkdir(exist_ok=True)

    rows11, rows13 = [], []
    for run in args.runs:
        rd = base / run
        out = root / run
        out.mkdir(exist_ok=True)
        print(f'=== {run}', flush=True)
        d = np.load(rd / 'test_preds.npz')
        P, O, T, S = d['P_samples'], d['O'], d['T'], d['S']
        gauge_ids = d['gauge_ids']
        gauge_names = d['gauge_names'] if 'gauge_names' in d.files else gauge_ids
        sigma_y, epoch = load_sigma_y(rd)
        G = O.shape[1]
        off = np.triu_indices(G, k=1)

        res11 = r11(P, O, T, sigma_y, off)
        res13 = r13(P, O)
        res13.update(r13_seams(P, O, T, S, sigma_y, gauge_ids, gauge_names, out, run in EVENT_RUNS))
        res = dict(run=run, best_epoch=epoch, N=int(O.shape[0]), member_coherence=res11, horizons=res13)
        with open(out / 'summary.json', 'w') as f:
            json.dump(res, f, indent=2)

        rows11.append(dict(run=run, K=res11['K'], sigma_y=round(sigma_y, 5),
                           median_corr_rmse=res11['median_corr_rmse'],
                           member_corr_rmse_med=res11['member_corr_rmse']['median'],
                           member_corr_rmse_p05=res11['member_corr_rmse']['p05'],
                           member_corr_rmse_p95=res11['member_corr_rmse']['p95'],
                           member_corr_rmse_noisecorr_med=res11['member_corr_rmse_noise_corrected']['median'],
                           median_joint_rmse=res11['median_joint_rmse'],
                           member_joint_rmse_med=res11['member_joint_rmse']['median'],
                           member_joint_rmse_p05=res11['member_joint_rmse']['p05'],
                           member_joint_rmse_p95=res11['member_joint_rmse']['p95'],
                           adcirc_excess_dep=res11['adcirc_excess_dep_mean'],
                           member_excess_dep_med=res11['member_excess_dep_mean']['median'],
                           noise_share_med=res11['member_noise_share_mean']['median']))
        ov, st = res13['overlap'], res13['stitched']
        rows13.append(dict(run=run, n_origins=ov['n_origins'], n_consecutive=ov['n_consecutive_pairs'],
                           n_segments=st['n_segments'],
                           rmse_h1=res13['rmse_by_h'][0], rmse_h6=res13['rmse_by_h'][5],
                           rmse_h12=res13['rmse_by_h'][11],
                           crps_h1=res13['crps_by_h'][0], crps_h12=res13['crps_by_h'][11],
                           cov90_h1=res13['cov90_by_h'][0], cov90_h12=res13['cov90_by_h'][11],
                           overlap_disagreement=ov['overlap_disagreement_rmse'],
                           med_incr_seam=st['median_increment_err_rmse_seam'],
                           med_incr_interior=st['median_increment_err_rmse_interior'],
                           mem_incr_seam=st['member_increment_err_rmse_seam'],
                           mem_incr_interior=st['member_increment_err_rmse_interior'],
                           sqrt2_sigma=st['white_noise_floor_sqrt2_sigma']))
        del P, O, T, S, d

    tag = 'ncep' if all('ncep' in r for r in args.runs) else 'gcm'
    for name, rows in (('member_coherence', rows11), ('horizons', rows13)):
        p = root / f'summary_{name}_{tag}.csv'
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f'{v:.5f}' if isinstance(v, float) else v) for k, v in r.items()})
        print(f'wrote {p}')


if __name__ == '__main__':
    main()
