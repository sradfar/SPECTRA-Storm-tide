"""blocks.py — graph encoders and station cross-attention (final port)."""
import torch
import torch.nn as nn


def build_norm_adjacency(edge_index, n_nodes):
    """Symmetric normalized adjacency D^-1/2 (A+I) D^-1/2, sparse."""
    src, dst = edge_index[0], edge_index[1]
    self_idx = torch.arange(n_nodes, device=edge_index.device)
    src = torch.cat([src, self_idx]); dst = torch.cat([dst, self_idx])
    vals = torch.ones(src.size(0), dtype=torch.float32,
                      device=edge_index.device)
    deg = torch.zeros(n_nodes, dtype=torch.float32, device=edge_index.device)
    deg.scatter_add_(0, src, vals)
    dis = deg.pow(-0.5); dis[torch.isinf(dis)] = 0.0
    nv = dis[src] * vals * dis[dst]
    return torch.sparse_coo_tensor(torch.stack([src, dst]), nv,
                                   (n_nodes, n_nodes)).coalesce()


def build_norm_adjacency_dense(edge_index, n_nodes):
    return build_norm_adjacency(edge_index, n_nodes).to_dense()


class GraphSAGELayer(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)
        self.act = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_norm):
        agg = torch.sparse.mm(A_norm, x)
        return self.dropout(self.act(self.lin(torch.cat([x, agg], -1))))


class GraphSAGEEncoder(nn.Module):
    def __init__(self, d_in, d_model, n_layers, dropout=0.1):
        super().__init__()
        dims = [d_in] + [d_model] * n_layers
        self.layers = nn.ModuleList(
            [GraphSAGELayer(dims[i], dims[i + 1], dropout)
             for i in range(n_layers)])

    def forward(self, x, A_norm):
        for layer in self.layers:
            x = layer(x, A_norm)
        return x


class GraphSAGELayerDense(nn.Module):
    """Batched dense-adjacency layer: x [B, N, d_in], A [N, N]."""
    def __init__(self, d_in, d_out, dropout=0.1):
        super().__init__()
        self.lin = nn.Linear(2 * d_in, d_out)
        self.act = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_dense):
        agg = torch.matmul(A_dense, x)
        return self.dropout(self.act(self.lin(torch.cat([x, agg], -1))))


class GraphSAGEEncoderDense(nn.Module):
    def __init__(self, d_in, d_model, n_layers, dropout=0.1):
        super().__init__()
        dims = [d_in] + [d_model] * n_layers
        self.layers = nn.ModuleList(
            [GraphSAGELayerDense(dims[i], dims[i + 1], dropout)
             for i in range(n_layers)])

    def forward(self, x, A_dense):
        for layer in self.layers:
            x = layer(x, A_dense)
        return x


class StationCrossAttn(nn.Module):
    """Each gauge gets a query attending over graph node embeddings."""
    def __init__(self, d_model, d_station, n_heads, dropout=0.1):
        super().__init__()
        self.station_enc = nn.Sequential(
            nn.Linear(d_station, d_model), nn.LeakyReLU(0.1),
            nn.Linear(d_model, d_model))
        self.q_base = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.q_base, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)

    def forward(self, node_emb, station_meta):
        q = self.q_base[None, :] + self.station_enc(station_meta)   # [G, d]
        q = q.unsqueeze(0).expand(node_emb.size(0), -1, -1)
        out, _ = self.attn(q, node_emb, node_emb)
        return out                                                  # [B, G, d]
