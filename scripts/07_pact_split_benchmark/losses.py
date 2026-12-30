"""losses.py — final probabilistic loss and deterministic counterpart.

Prob (final): L = NLL(mu, sigma_y; y) + lt*L_tail(mu) + ls*L_slope(mu)
               + beta_kl*KL(q||N(0,I)); tail = per-gauge fixed train
               thresholds on per-sample window peaks.
Det: L = MSE + lt*L_tail + ls*L_slope (no NLL/KL).
"""
import torch
import torch.nn as nn

import config as C


def _tail_slope(mu, y, tail_thr):
    sq = (mu - y) ** 2
    peaks = y.max(dim=2).values                       # [B, G]
    tm = peaks >= tail_thr[None, :]
    sqh = sq.mean(dim=2)
    cnt = tm.sum(0).clamp(min=1)
    per_g = (sqh * tm.float()).sum(0) / cnt
    any_t = (tm.sum(0) > 0).float()
    if any_t.sum() > 0:
        L_tail = (per_g * any_t).sum() / any_t.sum()
    else:
        L_tail = torch.zeros((), device=mu.device, dtype=mu.dtype)
    dmu = mu[:, :, 1:] - mu[:, :, :-1]
    dy = y[:, :, 1:] - y[:, :, :-1]
    L_slope = torch.sqrt((dmu - dy) ** 2 + C.CHARBONNIER_EPS ** 2).mean()
    return sq, L_tail, L_slope


class ProbLoss(nn.Module):
    def __init__(self, tail_threshold):
        super().__init__()
        self.register_buffer('tail_thr', tail_threshold.float())
        self.beta_kl = C.BETA_KL

    def forward(self, out, y):
        mu, ls = out['surge_mu'], out['surge_log_sigma']
        sq, L_tail, L_slope = _tail_slope(mu, y, self.tail_thr)
        L_nll = (ls + 0.5 * sq / torch.exp(2.0 * ls)).mean()
        mq, lq = out['mu'], out['log_sigma']
        kl = (-0.5 * (1 + 2 * lq - mq.pow(2)
                      - torch.exp(2 * lq))).sum(-1).mean()
        total = (L_nll + C.LAMBDA_TAIL * L_tail + C.LAMBDA_SLOPE * L_slope
                 + self.beta_kl * kl)
        return total


class DetLoss(nn.Module):
    def __init__(self, tail_threshold):
        super().__init__()
        self.register_buffer('tail_thr', tail_threshold.float())
        self.beta_kl = 0.0

    def forward(self, out, y):
        mu = out['surge_mu']
        sq, L_tail, L_slope = _tail_slope(mu, y, self.tail_thr)
        return sq.mean() + C.LAMBDA_TAIL * L_tail + C.LAMBDA_SLOPE * L_slope
