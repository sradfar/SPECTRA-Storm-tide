"""
train_spectra_pact_split.py — SPECTRA on the PACT protocol, two variants.

Standalone; edit config.py, no CLI. Run from a GPU allocation:
    python train_spectra_pact_split.py

Variants (config.MODEL_VARIANT):
  'probabilistic' : final probabilistic SPECTRA (latent z, scalar sigma_y,
                  prior mixing). Selection and evaluation via median of
                  prior draws (K_SELECT during training, N_SAMPLES_EVAL at
                  the end). Also reports CRPS / cov90 at the PACT gauges.
  'deterministic'   : deterministic (no latent z), MSE+tail+slope loss,
                  direct-mu evaluation.

Both: PACT split, 49 gauges jointly, surge target, 6 horizons, checkpoint
selection on PACT-4 validation surge RMSE, physical-meter metrics (targets
de-normalized if TARGET_NORMALIZE), published-number comparison in
final_summary.json and the closing table.
"""
import os
import time
import csv
import json
import math

import numpy as np
import torch
import torch.optim as optim

import config as C
from dataset import load_all, batches
from model_spectra import SpectraMatched
from losses import ProbLoss, DetLoss
from blocks import build_norm_adjacency, build_norm_adjacency_dense

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def lr_factor(epoch, hp):
    if epoch < hp['warmup']:
        return (epoch + 1) / hp['warmup']
    t = (epoch - hp['warmup']) / max(1, hp['epochs'] - hp['warmup'])
    floor = C.MIN_LR / hp['lr']
    return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * t))


def kl_anneal(epoch):
    return C.BETA_KL * min(1.0, (epoch + 1) / max(1, C.KL_WARMUP))


def predict_point(model, data, split, batch, t_mu, t_sd, k_draws):
    """Point prediction in PHYSICAL meters: median of k prior draws for the
    prob variant (k>1), direct mu for the det variant (k==1)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for xb, m2b, _ in batches(data, split, batch, shuffle=False):
            xb, m2b = xb.to(DEVICE), m2b.to(DEVICE)
            if k_draws > 1:
                s = model.sample(xb, m2b, k_draws)          # [K,b,G,H]
                p = s.median(dim=0).values
            else:
                p = model(xb, m2b, use_posterior=False)['surge_mu']
            p = p.cpu().numpy()
            outs.append(p * t_sd[None, :, None] + t_mu[None, :, None])
    return np.concatenate(outs, axis=0)                     # [n, G, H]


def collect_samples(model, data, split, batch, t_mu, t_sd, k):
    model.eval()
    outs = []
    with torch.no_grad():
        for xb, m2b, _ in batches(data, split, batch, shuffle=False):
            xb, m2b = xb.to(DEVICE), m2b.to(DEVICE)
            s = model.sample(xb, m2b, k)                    # [K,b,G,H]
            s = s.cpu().numpy()
            outs.append(s * t_sd[None, None, :, None]
                        + t_mu[None, None, :, None])
    return np.concatenate(outs, axis=1)                     # [K, n, G, H]


def gauge_metrics(pred, target, g):
    p, o = pred[:, g, :], target[:, g, :]
    err = p - o
    out = dict(rmse=float(np.sqrt(np.mean(err ** 2))),
               mae=float(np.mean(np.abs(err))),
               bias=float(np.mean(err)))
    pb = o.max(axis=1)
    k = max(int(np.ceil(len(pb) * C.TAIL_FRACTION)), 1)
    top = np.argpartition(-pb, k - 1)[:k]
    e = (p[top] - o[top]).ravel()
    out['top5_window_rmse'] = float(np.sqrt(np.mean(e ** 2)))
    out['top5_window_mae'] = float(np.mean(np.abs(e)))
    fo, fp = o.ravel(), p.ravel()
    kv = max(int(np.ceil(len(fo) * C.TAIL_FRACTION)), 1)
    tv = np.argpartition(-fo, kv - 1)[:kv]
    out['top5_pointwise_rmse'] = float(np.sqrt(np.mean((fp[tv] - fo[tv]) ** 2)))
    return out


def prob_metrics(samples, target, g):
    s, o = samples[:, :, g, :], target[:, g, :]             # [K,n,H],[n,H]
    K = s.shape[0]
    med = np.median(s, axis=0)
    # fair CRPS (sample-based)
    t1 = np.abs(s - o[None]).mean()
    idx = np.random.default_rng(0).permutation(K)
    t2 = np.abs(s - s[idx]).mean()
    lo, hi = np.quantile(s, 0.05, axis=0), np.quantile(s, 0.95, axis=0)
    return dict(crps=float(t1 - 0.5 * t2),
                cov90=float(np.mean((o >= lo) & (o <= hi))),
                sharp90=float(np.mean(hi - lo)),
                median_rmse=float(np.sqrt(np.mean((med - o) ** 2))))


def train_one(seed, data, gidx):
    hp = C.VARIANT_HP[C.MODEL_VARIANT]
    prob = C.MODEL_VARIANT == 'probabilistic'
    tag = C.MODEL_VARIANT + ('_tnorm' if C.TARGET_NORMALIZE else '')
    run_dir = C.RUN_ROOT / f'{tag}_seed{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n===== {tag} seed={seed} -> {run_dir}')

    torch.manual_seed(seed); np.random.seed(seed)

    t_mu = torch.from_numpy(data['t_mu']).to(DEVICE)
    t_sd = torch.from_numpy(data['t_sd']).to(DEVICE)
    tail_thr_norm = torch.from_numpy(
        (data['tail_thr'] - data['t_mu']) / data['t_sd']).to(DEVICE)

    model = SpectraMatched(use_latent_z=prob).to(DEVICE)
    forc_A = build_norm_adjacency_dense(
        torch.from_numpy(data['forc_edge']).long(),
        data['n_forc_nodes']).to(DEVICE)
    stat_A = build_norm_adjacency(
        torch.from_numpy(data['static_edge']).long(),
        data['n_static_nodes']).to(DEVICE)
    model.set_static(forc_A, stat_A,
                     torch.from_numpy(data['station_meta']).to(DEVICE),
                     torch.from_numpy(data['static_feat']).to(DEVICE))
    print(f'  model parameters: {model.count_parameters():,}  '
          f'(latent_z={prob})')

    criterion = (ProbLoss(tail_thr_norm) if prob
                 else DetLoss(tail_thr_norm)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=hp['lr'],
                            weight_decay=C.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: lr_factor(e, hp))

    tmu_np, tsd_np = t_mu.cpu().numpy(), t_sd.cpu().numpy()
    val_target = data['surge'][data['idx']['val']].transpose(0, 2, 1)
    test_target = data['surge'][data['idx']['test']].transpose(0, 2, 1)
    sel_g = [gidx[gid] for gid in C.PACT_GAUGES]

    def val_selection_rmse():
        k = C.K_SELECT if prob else 1
        pred = predict_point(model, data, 'val', hp['batch'],
                             tmu_np, tsd_np, k)
        e = pred[:, sel_g, :] - val_target[:, sel_g, :]
        return float(np.sqrt(np.mean(e ** 2)))

    log_path = run_dir / 'epoch_log.csv'
    with open(log_path, 'w', newline='') as fh:
        csv.writer(fh).writerow(['epoch', 'lr', 'train_loss',
                                 'val_pact4_rmse', 'best', 'seconds'])

    best = float('inf')
    for epoch in range(hp['epochs']):
        t0 = time.time()
        model.train()
        criterion.beta_kl = kl_anneal(epoch) if prob else 0.0
        tot, nb = 0.0, 0
        for xb, m2b, yb in batches(data, 'train', hp['batch'],
                                   shuffle=True, seed=seed + epoch):
            xb, m2b = xb.to(DEVICE), m2b.to(DEVICE)
            yb = yb.to(DEVICE)
            yb_n = (yb - t_mu[None, :, None]) / t_sd[None, :, None]
            out = model(xb, m2b, y_gh=yb_n, use_posterior=True)
            loss = criterion(out, yb_n)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            optimizer.step()
            tot += float(loss.detach()); nb += 1
        scheduler.step()
        va = val_selection_rmse()
        if va < best:
            best = va
            tmp = run_dir / 'best_model.pt.tmp'
            torch.save({'epoch': epoch + 1, 'state': model.state_dict(),
                        'val_pact4_rmse': va}, tmp)
            os.replace(tmp, run_dir / 'best_model.pt')
        lr_now = optimizer.param_groups[0]['lr']
        dt = time.time() - t0
        print(f'  epoch {epoch + 1:3d}/{hp["epochs"]} lr={lr_now:.3e} '
              f'loss={tot / max(nb, 1):.5f} val_pact4={va:.5f} '
              f'best={best:.5f} ({dt:.1f}s)')
        with open(log_path, 'a', newline='') as fh:
            csv.writer(fh).writerow(
                [epoch + 1, f'{lr_now:.6e}', f'{tot / max(nb, 1):.6f}',
                 f'{va:.6f}', f'{best:.6f}', f'{dt:.1f}'])

    ckpt = torch.load(run_dir / 'best_model.pt', map_location=DEVICE)
    model.load_state_dict(ckpt['state'])
    print(f'  best epoch {ckpt["epoch"]} '
          f'val_pact4={ckpt["val_pact4_rmse"]:.5f}')

    summary = {'variant': tag, 'seed': seed,
               'best_epoch': int(ckpt['epoch']),
               'best_val_pact4_rmse': float(ckpt['val_pact4_rmse']),
               'n_parameters': int(model.count_parameters())}
    for split, target in (('val', val_target), ('test', test_target)):
        k = C.N_SAMPLES_EVAL if prob else 1
        pred = predict_point(model, data, split, hp['batch'],
                             tmu_np, tsd_np, k)
        np.savez(run_dir / f'{split}_preds.npz', pred=pred, target=target,
                 gauge_ids=data['gauge']['gauge_id'])
        block = {}
        for gid, name in C.PACT_GAUGES.items():
            block[name] = gauge_metrics(pred, target, gidx[gid])
        rms_all = [gauge_metrics(pred, target, g)['rmse'] for g in range(49)]
        block['mean_49gauge_rmse'] = float(np.mean(rms_all))
        if prob:
            samples = collect_samples(model, data, split, hp['batch'],
                                      tmu_np, tsd_np, C.N_SAMPLES_EVAL)
            for gid, name in C.PACT_GAUGES.items():
                block[name].update(prob_metrics(samples, target, gidx[gid]))
        summary[split] = block

    comp = {}
    for gid, name in C.PACT_GAUGES.items():
        pub = C.PUBLISHED[gid]
        t = summary['test'][name]
        comp[name] = dict(
            replica_rmse=t['rmse'], published_rmse=pub['rmse'],
            rmse_diff_pct=100 * (t['rmse'] - pub['rmse']) / pub['rmse'],
            replica_top5=t['top5_window_rmse'],
            published_top5=pub['top5_rmse'],
            top5_diff_pct=100 * (t['top5_window_rmse'] - pub['top5_rmse'])
                          / pub['top5_rmse'],
            baseline_anchor=C.BASELINE_ANCHOR[gid])
    summary['published_comparison'] = comp
    with open(run_dir / 'final_summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main():
    C.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    print(f'SPECTRA matched — device {DEVICE}  variant={C.MODEL_VARIANT}  '
          f'tnorm={C.TARGET_NORMALIZE}  seeds={C.SEEDS}')
    print(f'Split: train {C.TRAIN_YEARS[0]}-{C.TRAIN_YEARS[-1]} | '
          f'val {C.VAL_YEARS[0]}-{C.VAL_YEARS[-1]} | '
          f'test {C.TEST_YEARS[0]}-{C.TEST_YEARS[-1]}')
    data = load_all()
    gid_arr = data['gauge']['gauge_id']
    gidx = {gid: int(np.where(gid_arr == gid)[0][0]) for gid in C.PACT_GAUGES}

    rows = [train_one(seed, data, gidx) for seed in C.SEEDS]

    print(f'\n===== SUMMARY vs PUBLISHED PACT-best '
          f'({C.MODEL_VARIANT}) =====')
    for gid, name in C.PACT_GAUGES.items():
        rmses = [r['test'][name]['rmse'] for r in rows]
        top5s = [r['test'][name]['top5_window_rmse'] for r in rows]
        pub = C.PUBLISHED[gid]
        print(f'  {name:8s} rmse {np.mean(rmses):.4f} vs {pub["rmse"]:.4f} '
              f'({100 * (np.mean(rmses) - pub["rmse"]) / pub["rmse"]:+.1f}%)  '
              f'top5 {np.mean(top5s):.4f} vs {pub["top5_rmse"]:.4f} '
              f'({100 * (np.mean(top5s) - pub["top5_rmse"]) / pub["top5_rmse"]:+.1f}%)  '
              f'[baseline anchor {C.BASELINE_ANCHOR[gid]:.4f}]')
    m49 = [r['test']['mean_49gauge_rmse'] for r in rows]
    print(f'  49-gauge mean surge RMSE: {np.mean(m49):.4f}')


if __name__ == '__main__':
    main()
