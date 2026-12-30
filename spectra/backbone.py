"""
backbone.py
===========
SPECTRA-Hybrid: PACT-style architecture with two graph encoders.

    Forcing graph  ──> GraphSAGE_F ──> station cross-attn ─┐
                                                            ├─> temporal Trans. ─> horizon decoder ─> surge head
    Static graph   ──> GraphSAGE_S ──> station cross-attn ─┘                                                  │
                                                                                                              │
                                                                            storm_tide = surge + tide_input  ─┘

Output: storm tide [B, H, G] reconstructed inside the model.
Loss in train_spectra_hybrid.py is computed on storm tide (peak-aware).

Forward signature:
    out = model(batch)  → dict with:
        storm_tide_pred [B, H, G]
        surge_pred      [B, H, G]
        surge_base      [B, H, G]   (pre-tail base prediction, for diagnostics)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# UTILS
# =============================================================================
def build_norm_adjacency(edge_index, n_nodes):
    """Symmetric normalized adjacency D^-1/2 (A+I) D^-1/2 as sparse tensor."""
    src, dst = edge_index[0], edge_index[1]
    n = n_nodes
    # Add self-loops
    self_idx = torch.arange(n, device=edge_index.device)
    src = torch.cat([src, self_idx])
    dst = torch.cat([dst, self_idx])
    vals = torch.ones(src.size(0), device=edge_index.device, dtype=torch.float32)
    # Degree
    deg = torch.zeros(n, device=edge_index.device, dtype=torch.float32)
    deg.scatter_add_(0, src, vals)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    norm_vals = d_inv_sqrt[src] * vals * d_inv_sqrt[dst]
    indices = torch.stack([src, dst], dim=0)
    return torch.sparse_coo_tensor(indices, norm_vals, (n, n)).coalesce()


def build_norm_adjacency_dense(edge_index, n_nodes):
    """Same as build_norm_adjacency but returns DENSE tensor.
    Use for small graphs (e.g. forcing grid with N~200) where dense matmul
    is much faster than sparse on CPU due to BLAS parallelism + zero kernel overhead.
    """
    return build_norm_adjacency(edge_index, n_nodes).to_dense()


# =============================================================================
# GRAPH ENCODERS
# =============================================================================
class GraphSAGELayer(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)
        self.act = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_norm):
        agg = torch.sparse.mm(A_norm, x)
        h = self.lin(torch.cat([x, agg], dim=-1))
        return self.dropout(self.act(h))


class GraphSAGEEncoder(nn.Module):
    def __init__(self, d_in, d_model, n_layers, dropout=0.1):
        super().__init__()
        dims = [d_in] + [d_model] * n_layers
        self.layers = nn.ModuleList([
            GraphSAGELayer(dims[i], dims[i+1], dropout) for i in range(n_layers)
        ])

    def forward(self, x, A_norm):
        for layer in self.layers:
            x = layer(x, A_norm)
        return x


# ─── Dense versions for small graphs (forcing) ──────────────────────────────
class GraphSAGELayerDense(nn.Module):
    """Dense-adjacency GraphSAGE layer. Accepts batched input [B, N, d_in]
    so all (B*T) snapshots are processed in one matmul instead of a Python loop."""
    def __init__(self, d_in, d_out, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)
        self.act = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_dense):
        # x: [B, N, d_in], A_dense: [N, N]
        agg = torch.matmul(A_dense, x)                   # [B, N, d_in]
        h = self.lin(torch.cat([x, agg], dim=-1))        # [B, N, d_out]
        return self.dropout(self.act(h))


class GraphSAGEEncoderDense(nn.Module):
    def __init__(self, d_in, d_model, n_layers, dropout=0.1):
        super().__init__()
        dims = [d_in] + [d_model] * n_layers
        self.layers = nn.ModuleList([
            GraphSAGELayerDense(dims[i], dims[i+1], dropout) for i in range(n_layers)
        ])

    def forward(self, x, A_dense):
        for layer in self.layers:
            x = layer(x, A_dense)
        return x


# =============================================================================
# STATION-CONDITIONED CROSS-ATTENTION READOUT
# =============================================================================
class StationCrossAttn(nn.Module):
    """Each gauge gets a query that attends over graph node embeddings."""
    def __init__(self, d_model, d_station, n_heads, dropout=0.1):
        super().__init__()
        self.station_enc = nn.Sequential(
            nn.Linear(d_station, d_model), nn.LeakyReLU(0.1),
            nn.Linear(d_model, d_model),
        )
        self.q_base = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.q_base, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, node_emb, station_meta):
        """
        node_emb     : [B, N, d_model]   (B = batch * time, treat each forcing snapshot independently)
        station_meta : [G, d_station]
        Returns      : [B, G, d_model]   station-conditioned token per gauge
        """
        G = station_meta.shape[0]
        q = self.q_base[None, :] + self.station_enc(station_meta)        # [G, d]
        q = q.unsqueeze(0).expand(node_emb.size(0), -1, -1)               # [B, G, d]
        out, _ = self.attn(q, node_emb, node_emb)
        return out                                                         # [B, G, d]


# =============================================================================
# MAIN MODEL
# =============================================================================
class SpectraHybridEmulator(nn.Module):
    def __init__(
        self,
        d_forc_in       = 5,           # lat, lon, u, v, P
        d_stat_in       = 6,           # lat_n, lon_n, log_depth, coast_dist_n, shelf50_n, grad_n
        d_station       = 8,           # lat, lon, M2_amp, M2_sin, M2_cos, depth, shelf50, grad
        d_model         = 64,
        n_sage_layers_f = 2,
        n_sage_layers_s = 2,
        n_heads         = 4,
        n_trf_layers    = 2,
        n_input_times   = 5,
        n_horizons      = 12,
        n_gauges        = 49,
        dropout         = 0.1,
    ):
        super().__init__()
        self.d_model        = d_model
        self.n_input_times  = n_input_times
        self.n_horizons     = n_horizons
        self.n_gauges       = n_gauges

        # Forcing encoder + readout (DENSE — small graph, much faster on CPU)
        self.forc_enc      = GraphSAGEEncoderDense(d_forc_in, d_model, n_sage_layers_f, dropout)
        self.forc_readout  = StationCrossAttn(d_model, d_station, n_heads, dropout)

        # Static encoder + readout (SPARSE — 67k nodes, dense would be 17GB)
        self.stat_enc      = GraphSAGEEncoder(d_stat_in, d_model, n_sage_layers_s, dropout)
        self.stat_readout  = StationCrossAttn(d_model, d_station, n_heads, dropout)

        # Combine forcing token + static token per gauge (concat → project)
        self.combine = nn.Linear(2 * d_model, d_model)

        # Temporal positional encodings for input times
        self.time_pos = nn.Parameter(torch.zeros(n_input_times, d_model))
        nn.init.normal_(self.time_pos, std=0.02)
        # M2 phasor projection to add as additional positional info
        self.m2_proj = nn.Linear(2, d_model)

        # Temporal transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation='gelu',
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=n_trf_layers)

        # Horizon-query decoder
        self.horizon_q = nn.Parameter(torch.zeros(n_horizons, d_model))
        nn.init.normal_(self.horizon_q, std=0.02)
        self.horizon_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        # Dual-head surge predictor (base + gated tail residual)
        self.base_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.tail_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.tail_alpha = nn.Parameter(torch.tensor(-2.0))                # sigmoid → ~0.12 init
        self.tail_clip  = 0.5
        self.gate_mlp   = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Placeholders set via set_static()
        self.register_buffer('_forc_A',          torch.empty(0), persistent=False)
        self.register_buffer('_stat_A',          torch.empty(0), persistent=False)
        self.register_buffer('_station_meta',    torch.empty(0), persistent=False)
        self.register_buffer('_static_node_feat',torch.empty(0), persistent=False)

    def set_static(self, forc_A_norm, stat_A_norm, station_meta, static_node_feat):
        """
        forc_A_norm      : sparse [N_forc, N_forc]
        stat_A_norm      : sparse [N_stat, N_stat]
        station_meta     : [G, d_station] dense tensor
        static_node_feat : [N_stat, d_stat_in] dense tensor
        """
        self._forc_A           = forc_A_norm
        self._stat_A           = stat_A_norm
        self._station_meta     = station_meta
        self._static_node_feat = static_node_feat

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -------------------------------------------------------------------------
    def forward(self, batch):
        forcing       = batch['forcing']                # [B, T, N_forc, d_forc_in]
        m2_phasor     = batch['m2_phasor']              # [B, 2]
        tide_at_gauge = batch['tide_at_gauges']         # [B, H, G]
        B, T, N_forc, _ = forcing.shape
        G   = self._station_meta.shape[0]
        H   = self.n_horizons
        dev = forcing.device

        # ── Encode forcing per snapshot, then station readout ───────────────
        x = forcing.reshape(B * T, N_forc, -1)                       # [B*T, N, d_in]
        # SINGLE batched dense matmul instead of 320 sequential sparse calls
        forc_node_emb = self.forc_enc(x, self._forc_A)               # [B*T, N, d]

        forc_tokens = self.forc_readout(forc_node_emb, self._station_meta)
        forc_tokens = forc_tokens.reshape(B, T, G, self.d_model)    # [B, T, G, d]

        # ── Encode static features (one-shot, batch-shared) ─────────────────
        stat_node_emb = self.stat_enc(self._static_node_feat, self._stat_A)  # [N_stat, d]
        stat_tokens   = self.stat_readout(
            stat_node_emb.unsqueeze(0), self._station_meta
        )                                                                     # [1, G, d]
        stat_tokens   = stat_tokens.expand(B, -1, -1).unsqueeze(1).expand(-1, T, -1, -1)
        # shape [B, T, G, d]

        # ── Combine per (b, t, g): concat forcing + static token, project ───
        combined = self.combine(torch.cat([forc_tokens, stat_tokens], dim=-1))
        # shape [B, T, G, d]

        # ── Add time + M2 phasor positional info ────────────────────────────
        m2_emb = self.m2_proj(m2_phasor)                            # [B, d]
        # Broadcast: time_pos [T, d], m2 [B, d] → [B, T, d]
        pos = self.time_pos.unsqueeze(0) + m2_emb.unsqueeze(1)      # [B, T, d]
        # Add per (gauge) → broadcast over G
        combined = combined + pos.unsqueeze(2)                       # [B, T, G, d]

        # ── Temporal transformer per gauge ──────────────────────────────────
        # Reshape to (B*G, T, d) so each gauge gets its own temporal sequence
        seq = combined.permute(0, 2, 1, 3).reshape(B * G, T, self.d_model)
        memory = self.temporal(seq)                                  # [B*G, T, d]

        # ── Horizon-query decoder ───────────────────────────────────────────
        hq = self.horizon_q.unsqueeze(0).expand(B * G, -1, -1)      # [B*G, H, d]
        ctx, _ = self.horizon_attn(hq, memory, memory)               # [B*G, H, d]
        ctx = ctx.reshape(B, G, H, self.d_model)                     # [B, G, H, d]

        # ── Surge head (base + gated tail) ──────────────────────────────────
        surge_base = self.base_head(ctx).squeeze(-1)                 # [B, G, H]
        r_tail     = self.tail_head(ctx).squeeze(-1)                 # [B, G, H]
        r_tail     = self.tail_clip * torch.tanh(r_tail / self.tail_clip)
        # Per-sample gate from pooled context (mean over G, H)
        pooled  = ctx.mean(dim=(1, 2))                               # [B, d]
        gate    = torch.sigmoid(self.gate_mlp(pooled)).unsqueeze(-1) # [B, 1, 1]
        alpha   = torch.sigmoid(self.tail_alpha)
        surge   = surge_base + gate * alpha * r_tail                 # [B, G, H]

        # tide_at_gauge from dataset is [B, H, G]; transpose to [B, G, H]
        tide_gh    = tide_at_gauge.transpose(1, 2)                   # [B, G, H]
        storm_tide = surge + tide_gh                                  # [B, G, H]

        return {
            'storm_tide_pred': storm_tide,
            'surge_pred'     : surge,
            'surge_base'     : surge_base,
            'gate'           : gate.squeeze(-1).squeeze(-1),  # [B]
        }
