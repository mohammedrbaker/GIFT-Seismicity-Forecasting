"""
seismoquakegnn.py — SeismoQuakeGNN Baseline Model (B6)
======================================================
Implements a hybrid Graph Neural Network + Transformer baseline resembling the
SeismoQuakeGNN architecture (2024). Employs dynamic adjacency structure learning
and a multi-head self-attention module to capture spatiotemporal relations.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple
from torch_geometric.nn import GCNConv


class SeismoQuakeGNN(nn.Module):
    """
    SeismoQuakeGNN architecture baseline.
    Learns a dynamic adjacency graph from node features, propagates message states,
    and applies a Transformer over sequence steps.
    
    Parameters
    ----------
    input_dim : int
        Input features dimension.
    hidden_dim : int
        Internal embedding dimension.
    num_heads : int
        Number of Transformer attention heads.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.15
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Input feature projection
        self.feature_proj = nn.Linear(input_dim, hidden_dim)

        # Dynamic structure learning similarity projection
        self.W_sim = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Graph convolutions
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Temporal sequence Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Output projection decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _learn_dynamic_adjacency(self, h: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Calculates a dynamic adjacency matrix index tensor using cosine similarity
        of projected embeddings.
        """
        num_nodes = h.size(0)
        
        # Project features for similarity comparison
        h_proj = self.W_sim(h)  # [num_nodes, hidden_dim]
        
        # Pairwise cosine similarity matrix
        norm_h = F.normalize(h_proj, p=2, dim=-1)
        sim_matrix = torch.matmul(norm_h, norm_h.t())  # [num_nodes, num_nodes]

        # Soft threshold: preserve connections above mean similarity
        threshold = sim_matrix.mean()
        adj_mask = sim_matrix > threshold

        # Get coordinates for edge construction
        src, dst = torch.where(adj_mask)
        edge_index = torch.stack([src, dst], dim=0)
        edge_weight = sim_matrix[adj_mask]

        return edge_index, edge_weight

    def forward(self, x_seq: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x_seq : Tensor[batch_nodes, seq_len, input_dim]
            Spatiotemporal features sequence.

        Returns
        -------
        lambda_pred : Tensor[batch_nodes, 1]
            Predicted rate outputs.
        """
        num_nodes, seq_len, feat_dim = x_seq.shape

        # Flatten features to project dimensions
        flat_x = x_seq.reshape(-1, feat_dim)
        flat_h = self.feature_proj(flat_x)
        h_seq = flat_h.reshape(num_nodes, seq_len, self.hidden_dim)

        # 1. Run Transformer along temporal sequence steps per node
        h_seq_trans = self.transformer(h_seq)  # [num_nodes, seq_len, hidden_dim]
        
        # Pull final sequence step context
        h_temp = h_seq_trans[:, -1, :]  # [num_nodes, hidden_dim]

        # 2. Learn dynamic graph structure from temporal embeddings
        edge_index, edge_weight = self._learn_dynamic_adjacency(h_temp)

        # 3. Message propagation over learned graph
        h_graph = F.gelu(self.conv1(h_temp, edge_index, edge_weight))
        h_graph = self.conv2(h_graph, edge_index, edge_weight) + h_temp  # residual

        # 4. Decode intensity values
        raw = self.decoder(h_graph)
        lambda_pred = F.softplus(raw)

        return lambda_pred


if __name__ == "__main__":
    # Sanity checks
    torch.manual_seed(42)
    model = SeismoQuakeGNN(input_dim=10, hidden_dim=64, num_heads=4)
    
    mock_input = torch.randn(5, 12, 10)  # 5 nodes, 12 steps, 10 features
    out = model(mock_input)
    
    print(f"SeismoQuakeGNN output shape: {out.shape}")
    assert out.shape == (5, 1)
    assert (out >= 0).all()
    print("SeismoQuakeGNN sanity check PASSED")