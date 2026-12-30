"""
model_spectra.py — final SPECTRA architecture, surge-direct, standalone port.

Encoder stack (identical to final): 5-snapshot forcing GraphSAGE (dense) ->
station-conditioned cross-attention readout; static coastal GraphSAGE
(sparse) -> station readout; combine; M2-phasor + temporal position
embeddings; temporal Transformer per gauge; horizon cross-attention;
station self-attention over the 49 gauges.

Head (final): CVAE latent z (posterior q(z|ctx,y), prior mixing during
training), gated base+tail mean decoder, scalar log sigma_y
(use_heteroscedastic=False in final). Deterministic variant: latent_z off,
z = 0 always.

Predicts SURGE directly; n_horizons from config (6).
"""
import torch
import torch.nn as nn

import config as C
from blocks import (GraphSAGEEncoder, GraphSAGEEncoderDense, StationCrossAttn)


class StationSelfAttn(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                         batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, ctx):                       # [B, G, H, d]
        B, G, H, d = ctx.shape
        x = ctx.permute(0, 2, 1, 3).reshape(B * H, G, d)
        h = self.ln1(x)
        a, _ = self.mha(h, h, h)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x.reshape(B, H, G, d).permute(0, 2, 1, 3).contiguous()


class PosteriorEncoder(nn.Module):
    def __init__(self, d_model, n_gauges, n_horizons, d_z, hidden=128,
                 dropout=0.1):
        super().__init__()
        self.y_enc = nn.Sequential(
            nn.Linear(n_gauges * n_horizons, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.ctx_proj = nn.Linear(d_model, hidden)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2 * d_z))
        self.d_z = d_z

    def forward(self, ctx_pooled, y_gh):
        B = y_gh.shape[0]
        h = torch.cat([self.ctx_proj(ctx_pooled),
                       self.y_enc(y_gh.reshape(B, -1))], -1)
        mu, log_sigma = self.head(h).chunk(2, -1)
        return mu, log_sigma.clamp(-6.0, 2.0)


class SpectraMatched(nn.Module):
    def __init__(self, use_latent_z=True):
        super().__init__()
        d = C.D_MODEL
        self.d_model = d
        self.n_horizons = C.N_HORIZONS
        self.d_z = C.D_Z
        self.use_latent_z = use_latent_z
        self.prior_mix_prob = C.PRIOR_MIX_PROB

        self.forc_enc = GraphSAGEEncoderDense(5, d, C.N_SAGE_LAYERS_F,
                                              C.DROPOUT)
        smd = getattr(C, 'STATION_META_DIMS', 8)
        self.forc_readout = StationCrossAttn(d, smd, C.N_HEADS, C.DROPOUT)
        self.stat_enc = GraphSAGEEncoder(6, d, C.N_SAGE_LAYERS_S, C.DROPOUT)
        self.stat_readout = StationCrossAttn(d, smd, C.N_HEADS, C.DROPOUT)
        self.combine = nn.Linear(2 * d, d)
        self.forc_only_proj = nn.Linear(d, d)
        self.time_pos = nn.Parameter(torch.zeros(5, d))
        nn.init.normal_(self.time_pos, std=0.02)
        self.m2_proj = nn.Linear(2, d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=C.N_HEADS, dim_feedforward=4 * d,
            dropout=C.DROPOUT, batch_first=True, activation='gelu')
        self.temporal = nn.TransformerEncoder(enc_layer, C.N_TRF_LAYERS)
        self.horizon_q = nn.Parameter(torch.zeros(C.N_HORIZONS, d))
        nn.init.normal_(self.horizon_q, std=0.02)
        self.horizon_attn = nn.MultiheadAttention(d, C.N_HEADS,
                                                  dropout=C.DROPOUT,
                                                  batch_first=True)
        self.station_self_attn = nn.ModuleList(
            [StationSelfAttn(d, C.N_HEADS, C.DROPOUT)
             for _ in range(C.N_STAT_ATTN)])

        self.posterior = PosteriorEncoder(d, 49, C.N_HORIZONS, C.D_Z,
                                          dropout=C.DROPOUT)
        self.z_proj = nn.Linear(C.D_Z, d)

        self.base_head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                       nn.Linear(d, 1))
        self.tail_head = nn.Sequential(nn.Linear(d, d), nn.GELU(),
                                       nn.Linear(d, 1))
        self.tail_alpha = nn.Parameter(torch.tensor(-2.0))
        self.gate_mlp = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(),
                                      nn.Linear(d // 2, 1))
        # scalar log sigma_y
        self.log_sigma_const = nn.Parameter(torch.tensor(-2.3))

        self.register_buffer('_forc_A', torch.empty(0), persistent=False)
        self.register_buffer('_stat_A', torch.empty(0), persistent=False)
        self.register_buffer('_station_meta', torch.empty(0), persistent=False)
        self.register_buffer('_static_feat', torch.empty(0), persistent=False)

    def set_static(self, forc_A, stat_A, station_meta, static_feat):
        self._forc_A = forc_A
        self._stat_A = stat_A
        self._station_meta = station_meta
        self._static_feat = static_feat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _encode(self, forcing, m2):
        B, T, N, _ = forcing.shape
        G = self._station_meta.shape[0]
        x = forcing.reshape(B * T, N, -1)
        forc_tokens = self.forc_readout(self.forc_enc(x, self._forc_A),
                                        self._station_meta)
        forc_tokens = forc_tokens.reshape(B, T, G, self.d_model)
        if C.USE_STATIC_ENCODER:
            st = self.stat_enc(self._static_feat, self._stat_A)
            st_tok = self.stat_readout(st.unsqueeze(0), self._station_meta)
            st_tok = st_tok.expand(B, -1, -1).unsqueeze(1).expand(-1, T, -1, -1)
            comb = self.combine(torch.cat([forc_tokens, st_tok], -1))
        else:
            comb = self.forc_only_proj(forc_tokens)
        pos = self.time_pos.unsqueeze(0) + self.m2_proj(m2).unsqueeze(1)
        comb = comb + pos.unsqueeze(2)
        seq = comb.permute(0, 2, 1, 3).reshape(B * G, T, self.d_model)
        mem = self.temporal(seq)
        hq = self.horizon_q.unsqueeze(0).expand(B * G, -1, -1)
        ctx, _ = self.horizon_attn(hq, mem, mem)
        ctx = ctx.reshape(B, G, self.n_horizons, self.d_model)
        for layer in self.station_self_attn:
            ctx = layer(ctx)
        return ctx

    def _log_sigma_y(self, ctx):
        B, G, H, _ = ctx.shape
        return self.log_sigma_const.expand(B, G, H).clone().clamp(
            C.LOG_SIGMA_MIN, C.LOG_SIGMA_MAX)

    def _mean_decoder(self, ctx, z):
        ctx_z = ctx + self.z_proj(z)[:, None, None, :]
        base = self.base_head(ctx_z).squeeze(-1)
        r = self.tail_head(ctx_z).squeeze(-1)
        r = C.TAIL_CLIP * torch.tanh(r / C.TAIL_CLIP)
        gate = torch.sigmoid(self.gate_mlp(ctx_z.mean((1, 2)))).unsqueeze(-1)
        return base + gate * torch.sigmoid(self.tail_alpha) * r

    def forward(self, forcing, m2, y_gh=None, use_posterior=True):
        """Returns dict: surge_mu [B,G,H], surge_log_sigma, mu, log_sigma."""
        ctx = self._encode(forcing, m2)
        B, dev = ctx.shape[0], ctx.device
        if not self.use_latent_z:
            mu = log_sigma = z = torch.zeros(B, self.d_z, device=dev)
        elif use_posterior and y_gh is not None:
            mu, log_sigma = self.posterior(ctx.mean((1, 2)), y_gh)
            z_post = mu + torch.exp(log_sigma) * torch.randn_like(mu)
            if self.training and self.prior_mix_prob > 0:
                zp = torch.randn_like(z_post)
                mm = (torch.rand(B, 1, device=dev)
                      < self.prior_mix_prob).float()
                z = mm * zp + (1.0 - mm) * z_post
            else:
                z = z_post
        else:
            mu = log_sigma = torch.zeros(B, self.d_z, device=dev)
            z = torch.randn(B, self.d_z, device=dev)
        return dict(surge_mu=self._mean_decoder(ctx, z),
                    surge_log_sigma=self._log_sigma_y(ctx),
                    mu=mu, log_sigma=log_sigma)

    @torch.no_grad()
    def sample(self, forcing, m2, n_samples):
        ctx = self._encode(forcing, m2)
        B, dev = ctx.shape[0], ctx.device
        sig = torch.exp(self._log_sigma_y(ctx))
        out = []
        for _ in range(n_samples):
            z = (torch.randn(B, self.d_z, device=dev) if self.use_latent_z
                 else torch.zeros(B, self.d_z, device=dev))
            mu = self._mean_decoder(ctx, z)
            out.append(mu + sig * torch.randn_like(mu))
        return torch.stack(out, 0)                 # [K, B, G, H]
