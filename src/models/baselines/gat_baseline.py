"""
gat_baseline.py — Graph Attention Network + LSTM Baseline (B7)
==============================================================
Implements a Graph Attention Network (GAT, Veličković et al., 2018) with a
pre-LSTM temporal encoder over a static Euclidean proximity adjacency matrix.

Design intent: GAT sits architecturally between B5 (GCN — symmetric
normalisation, no learned attention) and GIFT (HGT — heterogeneous graph
transformer with type-specific attention). Including B7 isolates the exact
gain from (a) learned attention weights vs. fixed normalisation, and (b)
heterogeneous typing vs. homogeneous GNN attention.

Tuning: Optuna Bayesian optimisation — same protocol as GIFT.

"""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv


class GATSeismic(nn.Module):
    """
    Graph Attention Network with LSTM temporal encoder for seismicity rate forecasting.

    Architecture
    ------------
    1. Per-node LSTM: encodes rolling temporal feature sequences
       → produces a context embedding h ∈ R^{hidden_dim}
    2. Multi-layer GAT: message-passes attention-weighted embeddings across a
       static Euclidean proximity graph
    3. MLP decoder: maps final node embeddings to Poisson rate λ > 0

    Parameters
    ----------
    input_dim : int
        Rolling input features per node per time step.
    hidden_dim : int
        Internal embedding size (LSTM hidden + GAT hidden).
    num_gat_layers : int
        Number of stacked GAT convolution layers.
    num_heads : int
        Multi-head attention heads per GAT layer. Feature dim per head
        = hidden_dim // num_heads.
    dropout : float
        Dropout probability (applied in LSTM, GAT, and MLP).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_gat_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()

        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        head_dim = hidden_dim // num_heads

        # ── Temporal encoder ────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )

        # ── GAT layers (multi-head, concat → project back to hidden_dim) ───
        self.gat_convs = nn.ModuleList()
        self.gat_norms = nn.ModuleList()
        for _ in range(num_gat_layers):
            # concat=True → output dim = num_heads * head_dim = hidden_dim
            self.gat_convs.append(
                GATConv(
                    in_channels=hidden_dim,
                    out_channels=head_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True,
                )
            )
            self.gat_norms.append(nn.LayerNorm(hidden_dim))

        # ── Output MLP ──────────────────────────────────────────────────────
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()

    # ────────────────────────────────────────────────────────────────────────
    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ────────────────────────────────────────────────────────────────────────
    @staticmethod
    def build_euclidean_graph(
        lats: np.ndarray,
        lons: np.ndarray,
        threshold_km: float = 150.0,
    ) -> Tuple[Tensor, Tensor]:
        """
        Builds a static proximity adjacency graph from geographic coordinates
        using Haversine distances. Identical construction to B5 (GCN) so that
        the only variable between B5 and B7 is the aggregation mechanism
        (symmetric normalisation vs. learned attention).

        Parameters
        ----------
        lats, lons : np.ndarray
            Latitude and longitude arrays (degrees) for each segment node.
        threshold_km : float
            Maximum distance (km) for an edge to exist.

        Returns
        -------
        edge_index : Tensor[2, num_edges]
        edge_weight : Tensor[num_edges]  (normalised by threshold_km)
        """
        num_nodes = len(lats)
        src_list, dst_list, w_list = [], [], []

        rad_lats = np.radians(lats)
        rad_lons = np.radians(lons)
        R = 6371.0  # Earth radius (km)

        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    continue
                dlat = rad_lats[j] - rad_lats[i]
                dlon = rad_lons[j] - rad_lons[i]
                a = (
                    np.sin(dlat / 2) ** 2
                    + np.cos(rad_lats[i]) * np.cos(rad_lats[j]) * np.sin(dlon / 2) ** 2
                )
                dist = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

                if dist <= threshold_km:
                    src_list.append(i)
                    dst_list.append(j)
                    w_list.append(1.0 - dist / threshold_km)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_weight = torch.tensor(w_list, dtype=torch.float)
        return edge_index, edge_weight

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        x_seq: Tensor,       # [num_nodes, seq_len, input_dim]
        edge_index: Tensor,  # [2, num_edges]
    ) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x_seq : Tensor[num_nodes, seq_len, input_dim]
            Rolling temporal feature sequences per segment node.
        edge_index : Tensor[2, num_edges]
            COO adjacency indices (no edge weights — GAT learns its own).

        Returns
        -------
        lambda_pred : Tensor[num_nodes, 1]
            Predicted Poisson rate, strictly positive (softplus applied).
        """
        # 1. Temporal encoding: LSTM across each node's feature sequence
        out, _ = self.lstm(x_seq)           # [num_nodes, seq_len, hidden_dim]
        h = out[:, -1, :]                   # [num_nodes, hidden_dim]

        # 2. GAT message passing with residual connections
        for conv, norm in zip(self.gat_convs, self.gat_norms):
            h_new = conv(h, edge_index)     # [num_nodes, hidden_dim]
            h_new = F.gelu(h_new)
            h = norm(h_new + h)             # residual + layer norm

        # 3. Decode to rate
        raw = self.mlp(h)                   # [num_nodes, 1]
        lambda_pred = F.softplus(raw)
        return lambda_pred


# ────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(42)

    lats = np.array([39.0, 39.5, 40.0, 41.0, 38.5])
    lons = np.array([35.0, 35.5, 36.0, 37.0, 34.8])

    edge_index, _ = GATSeismic.build_euclidean_graph(lats, lons, threshold_km=150.0)
    print(f"Graph built — edges: {edge_index.shape[1]}")

    model = GATSeismic(input_dim=10, hidden_dim=128, num_gat_layers=3, num_heads=4)
    mock_input = torch.randn(5, 12, 10)   # 5 nodes, 12 steps, 10 features

    out = model(mock_input, edge_index)
    print(f"GATSeismic output shape: {out.shape}")
    assert out.shape == (5, 1), f"Expected (5,1), got {out.shape}"
    assert (out > 0).all(), "All predicted rates must be positive"
    print("GATSeismic sanity check PASSED ✓")