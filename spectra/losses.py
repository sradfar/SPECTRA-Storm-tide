"""
losses.py
=========
Heteroscedastic probabilistic loss for SPECTRA-Hybrid.

L_total = L_nll(μ_y, σ_y; y)
        + λ_tail  · L_tail(μ_y; y)         (peak-aware, on the mean only)
        + λ_slope · L_slope(μ_y; y)        (temporal coherence, on the mean only)
        + β_kl    · KL(q(z|x,y) || N(0,I))

L_nll : 0.5 * (log σ² + (y − μ)² / σ²),  averaged over (B, G, H)
        Gaussian NLL on STORM TIDE (so σ_y is calibrated against the same
        quantity used in headline metrics). Since storm_tide_pred = μ_surge +
        tide and the tide term is deterministic, σ_y is equivalently a
        surge-residual scale.

All terms in physical units (meters). The peak-aware and slope terms only
see μ — σ_y handles the residual spread, μ handles the location.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_2PI = 1.8378770664093453        # log(2π) — included for diagnostics; constant in optimizer's eyes


class SpectraHetProbLoss(nn.Module):
    """
    Parameters
    ----------
    tail_threshold : Tensor [G]   per-gauge peak thresholds (m)
    lambda_tail    : float        weight on tail term (on μ)
    lambda_slope   : float        weight on slope term (on μ)
    charbonnier_eps: float        slope regularizer ε
    beta_kl        : float        KL weight (set externally per-epoch in train script)
    """
    def __init__(
        self,
        tail_threshold,
        lambda_tail     = 1.0,
        lambda_slope    = 0.5,
        charbonnier_eps = 1e-3,
        beta_kl         = 1e-3,
    ):
        super().__init__()
        self.register_buffer('tail_threshold', tail_threshold.float())
        self.lambda_tail    = lambda_tail
        self.lambda_slope   = lambda_slope
        self.charbonnier_eps = charbonnier_eps
        self.beta_kl        = beta_kl

    # -------------------------------------------------------------------------
    def forward(self, model_out, storm_tide_true):
        """
        Parameters
        ----------
        model_out        : dict from SpectraHybridProbEmulator.forward
                           Required keys: storm_tide_pred, surge_log_sigma,
                                          mu, log_sigma
        storm_tide_true  : [B, G, H]   ground truth storm tide (m)

        Returns
        -------
        total : scalar tensor
        info  : dict of detached scalars for logging
        """
        mu_y        = model_out['storm_tide_pred']                   # [B, G, H]
        log_sigma_y = model_out['surge_log_sigma']                   # [B, G, H]
        mu_q        = model_out['mu']                                # [B, d_z]
        log_sigma_q = model_out['log_sigma']                         # [B, d_z]

        # ── Gaussian NLL on storm tide ──────────────────────────────────────
        # 0.5 * (log σ² + (y - μ)² / σ²)  =  log σ + 0.5 (y - μ)² / σ²
        # (constant 0.5 log 2π omitted from optimizer; reported in info)
        sigma2  = torch.exp(2.0 * log_sigma_y)
        sq_err  = (mu_y - storm_tide_true) ** 2                      # [B, G, H]
        L_nll   = (log_sigma_y + 0.5 * sq_err / sigma2).mean()

        # ── L_tail: per-gauge subset, on μ_y only ───────────────────────────
        peaks   = storm_tide_true.max(dim=2).values                  # [B, G]
        tail_m  = peaks >= self.tail_threshold[None, :]              # [B, G]
        sq_err_mean_h = sq_err.mean(dim=2)                           # [B, G]
        tail_count_per_g = tail_m.sum(dim=0).clamp(min=1)            # [G]
        tail_per_g  = (sq_err_mean_h * tail_m.float()).sum(dim=0) / tail_count_per_g
        any_tail    = (tail_m.sum(dim=0) > 0).float()
        if any_tail.sum() > 0:
            L_tail = (tail_per_g * any_tail).sum() / any_tail.sum()
        else:
            L_tail = torch.zeros((), device=mu_y.device, dtype=mu_y.dtype)

        # ── L_slope: Charbonnier on Δμ vs Δy ────────────────────────────────
        dmu = mu_y[:, :, 1:] - mu_y[:, :, :-1]
        dyt = storm_tide_true[:, :, 1:] - storm_tide_true[:, :, :-1]
        slope_err = dmu - dyt
        L_slope = torch.sqrt(slope_err ** 2 + self.charbonnier_eps ** 2).mean()

        # ── KL(q || N(0,I)) — z latent ──────────────────────────────────────
        sigma2_q = torch.exp(2.0 * log_sigma_q)
        kl_per   = -0.5 * (1.0 + 2.0 * log_sigma_q - mu_q.pow(2) - sigma2_q)
        L_kl     = kl_per.sum(dim=-1).mean()

        # ── Total ───────────────────────────────────────────────────────────
        total = (L_nll
                 + self.lambda_tail  * L_tail
                 + self.lambda_slope * L_slope
                 + self.beta_kl      * L_kl)

        # Diagnostics: MSE-equivalent + mean σ_y for monitoring
        with torch.no_grad():
            L_mse_equiv = sq_err.mean()
            sigma_y_mean = torch.exp(log_sigma_y).mean()

        info = {
            'L_nll'        : float(L_nll.detach()),
            'L_mse'        : float(L_mse_equiv.detach()),    # for comparison w/ deterministic
            'L_tail'       : float(L_tail.detach()),
            'L_slope'      : float(L_slope.detach()),
            'L_kl'         : float(L_kl.detach()),
            'L_total'      : float(total.detach()),
            'sigma_y_mean' : float(sigma_y_mean.detach()),
            'beta_kl'      : float(self.beta_kl),
        }
        return total, info
