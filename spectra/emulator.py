"""
emulator.py
===========
SPECTRA-Hybrid probabilistic emulator with:
  - Station-self-attention coupling 49 gauges (joint coherence; novelty over PACT)
  - Latent z ~ q(z|x,y) during training, z ~ N(0,I) at inference (joint state)
  - Heteroscedastic Gaussian decoder: outputs (μ_y, σ_y) per (gauge, horizon)

Why heteroscedastic
-------------------
A pure CVAE on this architecture collapses (β too low → underspread; β too
high → z ignored entirely). The conditioning context (forcing graph + static
graph + temporal transformer) is too informative — the decoder can fit
without using z, so the latent never carries enough variance to reach the
empirical residual scale.

The fix decouples the two sources of uncertainty:
  - z         → joint, cross-gauge "storm-state" uncertainty (epistemic-like)
  - σ_y(ctx)  → per-element aleatoric residual variance

Gaussian NLL trains σ_y directly against the empirical residual, so coverage
is essentially guaranteed regardless of how the latent behaves.

Sample at inference
-------------------
For each prior draw z ~ N(0, I):
    y_sample = μ(ctx, z)  +  σ_y(ctx) · ε,   ε ~ N(0, I) per (G, H)

z gives joint cross-gauge coherence in the mean; σ_y handles unstructured
per-element residuals.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectra.backbone import (
    build_norm_adjacency,
    build_norm_adjacency_dense,
    GraphSAGEEncoder,
    GraphSAGEEncoderDense,
    StationCrossAttn,
)


# =============================================================================
# Station self-attention (gauges attend to gauges per horizon)
# =============================================================================
class StationSelfAttn(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                         batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff  = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout),
        )

    def forward(self, ctx):
        B, G, H, d = ctx.shape
        x = ctx.permute(0, 2, 1, 3).reshape(B * H, G, d)
        h = self.ln1(x)
        a, _ = self.mha(h, h, h)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x.reshape(B, H, G, d).permute(0, 2, 1, 3).contiguous()


# =============================================================================
# Posterior encoder q(z | ctx_summary, y_true)
# =============================================================================
class PosteriorEncoder(nn.Module):
    def __init__(self, d_model, n_gauges, n_horizons, d_z, hidden=128, dropout=0.1):
        super().__init__()
        self.y_enc = nn.Sequential(
            nn.Linear(n_gauges * n_horizons, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.ctx_proj = nn.Linear(d_model, hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 * d_z),
        )
        self.d_z = d_z

    def forward(self, ctx_pooled, y_target):
        B = y_target.shape[0]
        y_flat = y_target.reshape(B, -1)
        h = torch.cat([self.ctx_proj(ctx_pooled), self.y_enc(y_flat)], dim=-1)
        out = self.head(h)
        mu, log_sigma = out.chunk(2, dim=-1)
        log_sigma = log_sigma.clamp(-6.0, 2.0)
        return mu, log_sigma


# =============================================================================
# MAIN MODEL
# =============================================================================
class SpectraHybridProbEmulator(nn.Module):
    """
    Heteroscedastic CVAE-style probabilistic SPECTRA-Hybrid.

    Forward output dict (training):
        storm_tide_pred    : [B, G, H]   μ_y(ctx, z) + tide   (POINT prediction)
        surge_pred         : [B, G, H]   μ_y(ctx, z)
        surge_log_sigma    : [B, G, H]   log σ_y(ctx)  (z-independent)
        mu, log_sigma, z   : posterior latent stats
        surge_base, gate   : diagnostics

    Sample (inference): storm_tide_samples, surge_samples — each
    [n_samples, B, G, H], drawn as μ + σ_y · ε.
    """
    def __init__(
        self,
        d_forc_in       = 5,
        d_stat_in       = 6,
        d_station       = 8,
        d_model         = 64,
        n_sage_layers_f = 2,
        n_sage_layers_s = 2,
        n_heads         = 4,
        n_trf_layers    = 2,
        n_stat_attn     = 1,
        d_z             = 32,
        n_input_times   = 5,
        n_horizons      = 12,
        n_gauges        = 49,
        dropout         = 0.1,
        log_sigma_min   = -4.0,        # σ_y floor ≈ 0.018 m
        log_sigma_max   = 1.0,         # σ_y ceiling ≈ 2.72 m
        prior_mix_prob  = 0.3,         # P(replace posterior z with prior z) during training
        # ── ABLATION FLAGS (defaults preserve baseline behavior) ─────────────
        use_tide_reattach    = True,   # if False: μ predicts storm tide directly (no + tide)
        use_static_encoder   = True,   # if False: skip static graph encoder path
        use_latent_z         = True,   # if False: z=0 always, no posterior, KL=0
        use_heteroscedastic  = True,   # if False: log σ_y is a single learned scalar
    ):
        super().__init__()
        self.d_model           = d_model
        self.n_input_times     = n_input_times
        self.n_horizons        = n_horizons
        self.n_gauges          = n_gauges
        self.d_z               = d_z
        self.log_sigma_min     = log_sigma_min
        self.log_sigma_max     = log_sigma_max
        self.prior_mix_prob    = prior_mix_prob
        self.use_tide_reattach   = use_tide_reattach
        self.use_static_encoder  = use_static_encoder
        self.use_latent_z        = use_latent_z
        self.use_heteroscedastic = use_heteroscedastic

        # Stages 1-4 (unchanged) ------------------------------------------------
        self.forc_enc     = GraphSAGEEncoderDense(d_forc_in, d_model, n_sage_layers_f, dropout)
        self.forc_readout = StationCrossAttn(d_model, d_station, n_heads, dropout)
        self.stat_enc     = GraphSAGEEncoder(d_stat_in, d_model, n_sage_layers_s, dropout)
        self.stat_readout = StationCrossAttn(d_model, d_station, n_heads, dropout)
        self.combine      = nn.Linear(2 * d_model, d_model)
        # Ablation: when use_static_encoder=False, use this single-input projection instead
        self.forc_only_proj = nn.Linear(d_model, d_model)
        self.time_pos     = nn.Parameter(torch.zeros(n_input_times, d_model))
        nn.init.normal_(self.time_pos, std=0.02)
        self.m2_proj      = nn.Linear(2, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation='gelu',
        )
        self.temporal     = nn.TransformerEncoder(enc_layer, num_layers=n_trf_layers)
        self.horizon_q    = nn.Parameter(torch.zeros(n_horizons, d_model))
        nn.init.normal_(self.horizon_q, std=0.02)
        self.horizon_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                  batch_first=True)

        # Station-self-attention -----------------------------------------------
        self.station_self_attn = nn.ModuleList([
            StationSelfAttn(d_model, n_heads, dropout) for _ in range(n_stat_attn)
        ])

        # Posterior + z projection ---------------------------------------------
        self.posterior = PosteriorEncoder(d_model, n_gauges, n_horizons, d_z, dropout=dropout)
        self.z_proj    = nn.Linear(d_z, d_model)

        # μ_y head (z-conditional): base + gated tail --------------------------
        self.base_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.tail_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.tail_alpha = nn.Parameter(torch.tensor(-2.0))
        self.tail_clip  = 0.5
        self.gate_mlp   = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # ── NEW: σ_y(ctx) — z-independent aleatoric head ─────────────────────
        # Takes ctx_sa (post station-self-attn, BEFORE z) so σ_y is purely
        # data-side residual uncertainty conditional on the input.
        self.sigma_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # Init last layer so log σ ≈ -2.3 (σ ≈ 0.1 m), and shrink output weights
        with torch.no_grad():
            self.sigma_head[-1].bias.fill_(-2.3)
            self.sigma_head[-1].weight.mul_(0.1)
        # Ablation: when use_heteroscedastic=False, use this single learned scalar
        self.log_sigma_const = nn.Parameter(torch.tensor(-2.3))

        # Buffers --------------------------------------------------------------
        self.register_buffer('_forc_A',           torch.empty(0), persistent=False)
        self.register_buffer('_stat_A',           torch.empty(0), persistent=False)
        self.register_buffer('_station_meta',     torch.empty(0), persistent=False)
        self.register_buffer('_static_node_feat', torch.empty(0), persistent=False)

    # -------------------------------------------------------------------------
    def set_static(self, forc_A_norm, stat_A_norm, station_meta, static_node_feat):
        self._forc_A           = forc_A_norm
        self._stat_A           = stat_A_norm
        self._station_meta     = station_meta
        self._static_node_feat = static_node_feat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -------------------------------------------------------------------------
    def _encode_to_ctx_sa(self, batch):
        forcing   = batch['forcing']
        m2_phasor = batch['m2_phasor']
        B, T, N_forc, _ = forcing.shape
        G = self._station_meta.shape[0]
        H = self.n_horizons

        x = forcing.reshape(B * T, N_forc, -1)
        forc_node_emb = self.forc_enc(x, self._forc_A)
        forc_tokens   = self.forc_readout(forc_node_emb, self._station_meta)
        forc_tokens   = forc_tokens.reshape(B, T, G, self.d_model)

        if self.use_static_encoder:
            stat_node_emb = self.stat_enc(self._static_node_feat, self._stat_A)
            stat_tokens   = self.stat_readout(stat_node_emb.unsqueeze(0), self._station_meta)
            stat_tokens   = stat_tokens.expand(B, -1, -1).unsqueeze(1).expand(-1, T, -1, -1)
            combined      = self.combine(torch.cat([forc_tokens, stat_tokens], dim=-1))
        else:
            # Ablation: drop static graph encoder entirely
            combined      = self.forc_only_proj(forc_tokens)

        m2_emb   = self.m2_proj(m2_phasor)
        pos      = self.time_pos.unsqueeze(0) + m2_emb.unsqueeze(1)
        combined = combined + pos.unsqueeze(2)

        seq    = combined.permute(0, 2, 1, 3).reshape(B * G, T, self.d_model)
        memory = self.temporal(seq)

        hq     = self.horizon_q.unsqueeze(0).expand(B * G, -1, -1)
        ctx, _ = self.horizon_attn(hq, memory, memory)
        ctx    = ctx.reshape(B, G, H, self.d_model)

        ctx_sa = ctx
        for layer in self.station_self_attn:
            ctx_sa = layer(ctx_sa)
        return ctx_sa

    # -------------------------------------------------------------------------
    def _compute_log_sigma_y(self, ctx_sa):
        if self.use_heteroscedastic:
            log_sy = self.sigma_head(ctx_sa).squeeze(-1)                 # [B, G, H]
        else:
            # Ablation: single learned scalar broadcast over (B, G, H)
            B, G, H, _ = ctx_sa.shape
            log_sy = self.log_sigma_const.expand(B, G, H).clone()
        return log_sy.clamp(self.log_sigma_min, self.log_sigma_max)

    # -------------------------------------------------------------------------
    def _mean_decoder(self, ctx_sa, z):
        z_emb = self.z_proj(z)                                       # [B, d]
        ctx_z = ctx_sa + z_emb[:, None, None, :]                     # [B, G, H, d]

        surge_base = self.base_head(ctx_z).squeeze(-1)
        r_tail     = self.tail_head(ctx_z).squeeze(-1)
        r_tail     = self.tail_clip * torch.tanh(r_tail / self.tail_clip)

        pooled = ctx_z.mean(dim=(1, 2))
        gate   = torch.sigmoid(self.gate_mlp(pooled)).unsqueeze(-1)
        alpha  = torch.sigmoid(self.tail_alpha)
        surge_mu = surge_base + gate * alpha * r_tail
        return surge_mu, surge_base, gate.squeeze(-1).squeeze(-1)

    # -------------------------------------------------------------------------
    def forward(self, batch, use_posterior=True):
        ctx_sa = self._encode_to_ctx_sa(batch)
        B = ctx_sa.shape[0]
        dev = ctx_sa.device

        if not self.use_latent_z:
            # Ablation: z always zero, no posterior, KL term auto-vanishes (mu=σ=0)
            mu        = torch.zeros(B, self.d_z, device=dev)
            log_sigma = torch.zeros(B, self.d_z, device=dev)
            z         = torch.zeros(B, self.d_z, device=dev)
        elif use_posterior and ('target_surge' in batch):
            y_surge = batch['target_surge']                          # [B, H, G]
            y_gh    = y_surge.transpose(1, 2)                        # [B, G, H]
            ctx_pooled = ctx_sa.mean(dim=(1, 2))
            mu, log_sigma = self.posterior(ctx_pooled, y_gh)
            eps    = torch.randn_like(mu)
            sigma  = torch.exp(log_sigma)
            z_post = mu + sigma * eps                                # posterior draw

            # ── PRIOR MIXING (closes the posterior-prior gap) ────────────────
            if self.training and self.prior_mix_prob > 0:
                z_prior  = torch.randn_like(z_post)
                mix_mask = (torch.rand(B, 1, device=dev) < self.prior_mix_prob).float()
                z = mix_mask * z_prior + (1.0 - mix_mask) * z_post
            else:
                z = z_post
        else:
            mu        = torch.zeros(B, self.d_z, device=dev)
            log_sigma = torch.zeros(B, self.d_z, device=dev)
            z         = torch.randn(B, self.d_z, device=dev)

        surge_mu, surge_base, gate = self._mean_decoder(ctx_sa, z)
        log_sigma_y = self._compute_log_sigma_y(ctx_sa)

        tide_gh = batch['tide_at_gauges'].transpose(1, 2)
        if self.use_tide_reattach:
            storm_tide = surge_mu + tide_gh
        else:
            # Ablation: μ_y directly predicts storm tide; tide reattachment dropped.
            # In this mode surge_pred is no longer "surge" — it's storm tide.
            storm_tide = surge_mu

        return {
            'storm_tide_pred' : storm_tide,
            'surge_pred'      : surge_mu,
            'surge_log_sigma' : log_sigma_y,
            'surge_base'      : surge_base,
            'gate'            : gate,
            'mu'              : mu,
            'log_sigma'       : log_sigma,
            'z'               : z,
        }

    # -------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, batch, n_samples=50):
        """y = μ(ctx, z) + σ_y(ctx) · ε,  z ~ N(0,I) per sample, ε per element."""
        ctx_sa = self._encode_to_ctx_sa(batch)
        B = ctx_sa.shape[0]
        G, H = self.n_gauges, self.n_horizons
        dev = ctx_sa.device

        log_sigma_y = self._compute_log_sigma_y(ctx_sa)              # [B, G, H]
        sigma_y     = torch.exp(log_sigma_y)
        tide_gh     = batch['tide_at_gauges'].transpose(1, 2)        # [B, G, H]

        storm_list, surge_list = [], []
        for _ in range(n_samples):
            if self.use_latent_z:
                z = torch.randn(B, self.d_z, device=dev)
            else:
                z = torch.zeros(B, self.d_z, device=dev)
            surge_mu, _, _ = self._mean_decoder(ctx_sa, z)
            eps   = torch.randn(B, G, H, device=dev)
            surge = surge_mu + sigma_y * eps
            storm = surge + tide_gh if self.use_tide_reattach else surge
            storm_list.append(storm)
            surge_list.append(surge)
        return (torch.stack(storm_list, dim=0),
                torch.stack(surge_list, dim=0))

    @staticmethod
    def quantiles(samples, qs=(0.05, 0.25, 0.50, 0.75, 0.95)):
        q_tensor = torch.tensor(qs, device=samples.device, dtype=samples.dtype)
        out = torch.quantile(samples, q_tensor, dim=0)
        return {float(q): out[i] for i, q in enumerate(qs)}
