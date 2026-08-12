"""
gcn_baseline.py — Static Euclidean GCN + LSTM Baseline (B5)
===========================================================
Defines a standard Graph Convolutional Network (GCN) that operates over a static
Euclidean proximity adjacency matrix. Uses an LSTM to encode chronological segment
features prior to message passing.

"""

from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv


class EuclideanGCNLSTM(nn.Module):
    """
    Static Graph Convolutional Network with LSTM sequence processing.
    
    Parameters
    ----------
    input_dim : int
        Rolling input features per segment node.
    hidden_dim : int
        Embedding space size.
    num_gcn_layers : int
        Number of static GCN layers.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_gcn_layers: int = 3,
        dropout: float = 0.15
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )

        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim)
            for _ in range(num_gcn_layers)
        ])

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_gcn_layers)
        ])

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def build_euclidean_graph(
        lats: np.ndarray,
        lons: np.ndarray,
        threshold_km: float = 150.0
    ) -> Tuple[Tensor, Tensor]:
        """
        Builds a static adjacency matrix based on geographic distances.
        """
        num_nodes = len(lats)
        src_indices = []
        dst_indices = []
        weights = []

        # Convert coordinates to radians
        rad_lats = np.radians(lats)
        rad_lons = np.radians(lons)
        R = 6371.0

        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    continue
                
                # Haversine distance
                dlat = rad_lats[j] - rad_lats[i]
                dlon = rad_lons[j] - rad_lons[i]
                a = np.sin(dlat/2)**2 + np.cos(rad_lats[i]) * np.cos(rad_lats[j]) * np.sin(dlon/2)**2
                c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
                dist = R * c

                if dist <= threshold_km:
                    src_indices.append(i)
                    dst_indices.append(j)
                    # Normalize weight by distance
                    weights.append(1.0 - (dist / threshold_km))

        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float)

        return edge_index, edge_weight

    def forward(
        self,
        x_seq: Tensor,          # [num_nodes, seq_len, input_dim]
        edge_index: Tensor,     # [2, num_edges]
        edge_weight: Tensor     # [num_edges]
    ) -> Tensor:
        """
        Forward pass.
        
        Returns:
            lambda_pred : [num_nodes, 1] predicted rates per segment.
        """
        # 1. Process temporal features per node
        # LSTM input format: [num_nodes, seq_len, input_dim]
        out, (h_n, c_n) = self.lstm(x_seq)
        h = out[:, -1, :]  # Extract last sequence state, shape [num_nodes, hidden_dim]

        # 2. Run GCN layers over static graph
        for idx, conv in enumerate(self.convs):
            h_new = conv(h, edge_index, edge_weight)
            h = F.gelu(h_new) + h  # Residual connection
            h = self.layer_norms[idx](h)

        # 3. Decode output intensity
        raw = self.mlp(h)  # [num_nodes, 1]
        lambda_pred = F.softplus(raw)
        
        return lambda_pred


if __name__ == "__main__":
    # Sanity checks
    torch.manual_seed(42)
    lats = np.array([39.0, 39.5, 40.0, 41.0])
    lons = np.array([35.0, 35.5, 36.0, 37.0])
    
    edge_index, edge_weight = EuclideanGCNLSTM.build_euclidean_graph(lats, lons, threshold_km=150.0)
    print("Graph built. Edges found:", edge_index.shape[1])
    
    model = EuclideanGCNLSTM(input_dim=10, hidden_dim=64, num_gcn_layers=2)
    mock_input = torch.randn(4, 12, 10)  # 4 nodes, 12 sequence steps, 10 features
    
    out = model(mock_input, edge_index, edge_weight)
    print(f"EuclideanGCNLSTM output shape: {out.shape}")
    assert out.shape == (4, 1)
    print("EuclideanGCNLSTM sanity check PASSED")