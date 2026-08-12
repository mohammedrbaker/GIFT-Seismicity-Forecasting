"""
gift_model.py — GIFT Main Model Integration
===========================================
Defines the main Geodetically Informed Fault Transformer (GIFT) model.
Fuses seismic catalog event history (using CausalTransformerEncoder) and InSAR
inter-seismic coupling data (using Heterogeneous Graph Transformer layers)
to produce spatial-temporal seismicity rate predictions (Poisson intensity).

"""

from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import HeteroData

from hgt_layer import HGTLayer
from temporal_transformer import CausalTransformerEncoder
from decoder import PoissonDecoder


class GIFT(nn.Module):
    """
    Geodetically Informed Fault Transformer (GIFT).

    This model processes a heterogeneous graph consisting of:
      - 'event' nodes representing earthquakes.
      - 'segment' nodes representing tectonic fault segments.
    
    The event nodes are first processed sequentially within each segment
    using a Causal Transformer Encoder to construct a segment-level
    temporal context vector. The segment nodes are initialised with
    InSAR geodetic features (coupling coefficient, velocity anomaly).
    
    Then, Heterogeneous Graph Transformer (HGT) layers model message-passing
    over the tectonic graph (temporal, stress, and cross-zone edges).
    Finally, a PoissonDecoder predicts the future seismicity rate per segment.

    Parameters
    ----------
    event_feat_dim : int
        Number of raw features for 'event' nodes.
    seg_feat_dim : int
        Number of raw features for 'segment' nodes (e.g., InSAR coupling).
    hidden_dim : int
        Internal model dimension.
    num_hgt_layers : int
        Number of HGT message passing layers (typically 2-4).
    num_heads : int
        Number of attention heads.
    temporal_layers : int
        Number of layers in the causal temporal Transformer.
    temporal_heads : int
        Number of attention heads in the causal temporal Transformer.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        event_feat_dim: int,
        seg_feat_dim: int,
        hidden_dim: int,
        num_hgt_layers: int,
        num_heads: int,
        temporal_layers: int,
        temporal_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ablation_mode = None
        
        # --- Node type definitions ---
        self.node_types = ['event', 'segment']
        
        # --- Edge type definitions ---
        self.edge_types = [
            ('event', 'temporal', 'event'),
            ('event', 'stress', 'event'),
            ('segment', 'cross_zone', 'segment'),
            ('event', 'belongs_to', 'segment'),
            ('segment', 'contains', 'event')
        ]

        # --- Input projections ---
        self.event_proj = nn.Sequential(
            nn.Linear(event_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.segment_proj = nn.Sequential(
            nn.Linear(seg_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # --- Temporal Encoder (Within-Segment) ---
        self.temporal_encoder = CausalTransformerEncoder(
            input_dim=hidden_dim,
            d_model=hidden_dim,
            nhead=temporal_heads,
            num_layers=temporal_layers,
            dropout=dropout
        )

        # --- Heterogeneous Graph Transformer (HGT) Layers ---
        self.hgt_layers = nn.ModuleList([
            HGTLayer(
                node_types=self.node_types,
                edge_types=self.edge_types,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_hgt_layers)
        ])

        # --- Decoder ---
        self.decoder = PoissonDecoder(hidden_dim=hidden_dim, dropout=dropout)

    def forward(
        self,
        data: HeteroData,
        attention_store: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass for GIFT.
        """
        # Apply no_segment ablation
        if getattr(self, 'ablation_mode', None) == 'no_segment':
            segment_x = torch.zeros_like(data['segment'].x)
        else:
            segment_x = data['segment'].x

        # 1. Project input features
        h_dict = {
            'event': self.event_proj(data['event'].x),
            'segment': self.segment_proj(segment_x)
        }

        # 2. Extract temporal context of events per segment
        # If no_temporal ablation, bypass temporal transformer sequence modeling
        if getattr(self, 'ablation_mode', None) == 'no_temporal':
            h_dict['event'] = self.event_proj(data['event'].x)
        else:
            belongs_to = data['event', 'belongs_to', 'segment'].edge_index
            src_events, dst_segments = belongs_to[0], belongs_to[1]

            # Use the causal temporal encoder to update event embeddings
            event_batch = getattr(data['event'], 'batch', None)
            if event_batch is not None:
                num_graphs = event_batch.max().item() + 1
                updated_event_list = []
                for k in range(num_graphs):
                    mask = event_batch == k
                    h_event_k = h_dict['event'][mask]  # [N_k, hidden_dim]
                    
                    time_deltas = getattr(data['event'], 'time_deltas', None)
                    td_k = time_deltas[mask] if time_deltas is not None else None
                    
                    h_event_k_enc = self.temporal_encoder(
                        h_event_k.unsqueeze(0),
                        time_deltas_days=td_k.unsqueeze(0) if td_k is not None else None
                    ).squeeze(0)  # [N_k, hidden_dim]
                    
                    updated_event_list.append(h_event_k_enc)
                h_dict['event'] = torch.cat(updated_event_list, dim=0)
            else:
                time_deltas = getattr(data['event'], 'time_deltas', None)
                h_dict['event'] = self.temporal_encoder(
                    h_dict['event'].unsqueeze(0),
                    time_deltas_days=time_deltas.unsqueeze(0) if time_deltas is not None else None
                ).squeeze(0)

        # 3. Message passing over heterogeneous graph
        edge_index_dict = {
            (s, r, d): data[s, r, d].edge_index
            for s, r, d in self.edge_types
            if (s, r, d) in data.edge_types
        }

        # Apply edge-level ablations
        ablation = getattr(self, 'ablation_mode', None)
        if ablation == 'no_coulomb':
            edge_index_dict = {k: v for k, v in edge_index_dict.items() if k != ('event', 'stress', 'event')}
        elif ablation == 'single_edge':
            if ('event', 'temporal', 'event') in edge_index_dict and ('event', 'stress', 'event') in edge_index_dict:
                merged = torch.cat([edge_index_dict['event', 'temporal', 'event'], edge_index_dict['event', 'stress', 'event']], dim=1)
                edge_index_dict['event', 'temporal', 'event'] = merged
                # Empty the 'stress' edge index to avoid duplicate GNN computations and memory allocation (bypasses CUDA OOM)
                device = edge_index_dict['event', 'temporal', 'event'].device
                edge_index_dict['event', 'stress', 'event'] = torch.zeros(2, 0, dtype=torch.long, device=device)
        elif ablation == 'euclidean' and hasattr(self, 'euclidean_edge_index'):
            edge_index_dict[('segment', 'cross_zone', 'segment')] = self.euclidean_edge_index

        for layer in self.hgt_layers:
            h_dict = layer(h_dict, edge_index_dict, attention_store=attention_store)

        # 4. Predict rates from segment node embeddings
        lambda_pred = self.decoder(h_dict['segment'])

        return {
            'lambda': lambda_pred,
            'segment_embeddings': h_dict['segment']
        }

    def get_num_parameters(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Returns standard baseline configuration."""
        return {
            'hidden_dim': 128,
            'num_hgt_layers': 3,
            'num_heads': 8,
            'temporal_layers': 2,
            'temporal_heads': 8,
            'dropout': 0.15
        }


if __name__ == "__main__":
    # Sanity check
    torch.manual_seed(42)
    
    # Construct mock PyG HeteroData
    data = HeteroData()
    data['event'].x = torch.randn(50, 4)
    data['event'].time_deltas = torch.cumsum(torch.rand(50), dim=0)
    data['segment'].x = torch.randn(5, 3)

    # Add edges
    data['event', 'temporal', 'event'].edge_index = torch.randint(0, 50, (2, 100))
    data['event', 'stress', 'event'].edge_index = torch.randint(0, 50, (2, 80))
    data['segment', 'cross_zone', 'segment'].edge_index = torch.randint(0, 5, (2, 10))
    data['event', 'belongs_to', 'segment'].edge_index = torch.stack([
        torch.arange(50), torch.randint(0, 5, (50,))
    ])
    data['segment', 'contains', 'event'].edge_index = torch.stack([
        data['event', 'belongs_to', 'segment'].edge_index[1],
        data['event', 'belongs_to', 'segment'].edge_index[0]
    ])

    model = GIFT(
        event_feat_dim=4,
        seg_feat_dim=3,
        hidden_dim=64,
        num_hgt_layers=2,
        num_heads=4,
        temporal_layers=1,
        temporal_heads=4
    )

    print(f"Total Parameters: {model.get_num_parameters()}")
    out = model(data)
    print(f"Predicted rates shape: {out['lambda'].shape}")
    assert out['lambda'].shape == (5, 1)
    print("GIFT sanity check PASSED")