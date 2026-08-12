"""
hgt_layer.py — Heterogeneous Graph Transformer Layer for GIFT
=============================================================
Implements the HGT message-passing layer with separate attention kernels
per edge type. Adapted from Hu et al. (2020) 'Heterogeneous Graph Transformer'
for tectonic seismicity graphs with three physically-typed edge relations:
  - temporal      : sequential events within the same fault segment
  - stress        : Coulomb stress-transfer between events on different segments
  - cross_zone    : structural coupling between fault segment nodes

"""

import math
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from torch import Tensor


class HGTLayer(nn.Module):
    """
    Single Heterogeneous Graph Transformer layer.

    For each edge type (src_type, rel_type, dst_type), learns:
      - Type-specific Q/K/V projections per node type
      - Edge-type-specific attention bias matrix W_att
      - Edge-type-specific message weight matrix W_msg

    Aggregation uses scatter-softmax attention, then applies
    a per-node-type output projection with residual + LayerNorm.

    Parameters
    ----------
    node_types : list of str
        e.g. ['event', 'segment']
    edge_types : list of (src, rel, dst) tuples
        e.g. [('event','temporal','event'), ('event','stress','event'),
               ('segment','cross_zone','segment'),
               ('event','belongs_to','segment'),
               ('segment','contains','event')]
    hidden_dim : int
        Model dimension (must be divisible by num_heads).
    num_heads : int
        Number of attention heads.
    dropout : float
        Dropout rate on attention weights.
    """

    def __init__(
        self,
        node_types: List[str],
        edge_types: List[Tuple[str, str, str]],
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, \
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"

        self.node_types = node_types
        self.edge_types = edge_types
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.d_k = hidden_dim // num_heads
        self.scale = math.sqrt(self.d_k)

        # --- Per-node-type projections ---
        self.W_Q = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, hidden_dim, bias=False) for nt in node_types
        })
        self.W_K = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, hidden_dim, bias=False) for nt in node_types
        })
        self.W_V = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, hidden_dim, bias=False) for nt in node_types
        })

        # --- Per-edge-type matrices ---
        # Key: "{src}__{rel}__{dst}"
        etype_keys = [f"{s}__{r}__{d}" for s, r, d in edge_types]
        self.W_att = nn.ModuleDict({
            k: nn.Linear(hidden_dim, num_heads, bias=False) for k in etype_keys
        })
        self.W_msg = nn.ModuleDict({
            k: nn.Linear(hidden_dim, hidden_dim, bias=False) for k in etype_keys
        })

        # --- Per-node-type output layers ---
        self.W_out = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, hidden_dim) for nt in node_types
        })
        self.layer_norm = nn.ModuleDict({
            nt: nn.LayerNorm(hidden_dim) for nt in node_types
        })

        self.attn_dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform initialisation for all linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
        attention_store: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        x_dict : dict[str -> Tensor[N_type, hidden_dim]]
            Node feature embeddings per node type.
        edge_index_dict : dict[(src,rel,dst) -> Tensor[2, E]]
            Edge connectivity per edge type.
        attention_store : dict, optional
            If provided, attention weights are stored here (for XAI).
            Keys: "{src}__{rel}__{dst}", values: Tensor[E, num_heads].

        Returns
        -------
        dict[str -> Tensor[N_type, hidden_dim]]
            Updated node embeddings, same structure as x_dict.
        """
        # Accumulators: sum of weighted messages and edge counts per node
        aggregated: Dict[str, Tensor] = {
            nt: torch.zeros_like(x) for nt, x in x_dict.items()
        }
        count: Dict[str, Tensor] = {
            nt: torch.zeros(x.size(0), 1, device=x.device)
            for nt, x in x_dict.items()
        }

        for (src_type, rel_type, dst_type), edge_index in edge_index_dict.items():
            if edge_index is None or edge_index.size(1) == 0:
                continue  # Skip empty edge sets gracefully

            etype_key = f"{src_type}__{rel_type}__{dst_type}"
            if etype_key not in self.W_att:
                continue  # Skip unregistered edge types

            src_idx = edge_index[0]  # [E]
            dst_idx = edge_index[1]  # [E]
            E = src_idx.size(0)

            h_src: Tensor = x_dict[src_type]   # [N_src, hidden_dim]
            h_dst: Tensor = x_dict[dst_type]   # [N_dst, hidden_dim]
            N_dst = h_dst.size(0)

            # Query: from destination (what am I looking for?)
            Q = self.W_Q[dst_type](h_dst[dst_idx])   # [E, hidden_dim]
            # Key:   from source (what do I have to offer?)
            K = self.W_K[src_type](h_src[src_idx])   # [E, hidden_dim]
            # Value: transformed source feature
            V = self.W_V[src_type](h_src[src_idx])   # [E, hidden_dim]

            # Reshape for multi-head: [E, num_heads, d_k]
            Q = Q.view(E, self.num_heads, self.d_k)
            K = K.view(E, self.num_heads, self.d_k)
            V = V.view(E, self.num_heads, self.d_k)

            # Scaled dot-product attention score
            attn_score = (Q * K).sum(dim=-1) / self.scale  # [E, num_heads]

            # Edge-type-specific attention bias (relational prior)
            # Maps raw source K projection to a per-head scalar
            attn_bias = self.W_att[etype_key](
                self.W_K[src_type](h_src[src_idx])
            )  # [E, num_heads]
            attn_score = attn_score + attn_bias  # [E, num_heads]

            # Scatter-softmax: normalise per destination node
            # Subtract per-dst max for numerical stability
            attn_max = torch.full(
                (N_dst, self.num_heads), float('-inf'),
                device=attn_score.device
            )
            attn_max.scatter_reduce_(
                0,
                dst_idx.unsqueeze(1).expand(-1, self.num_heads),
                attn_score,
                reduce='amax',
                include_self=True,
            )
            attn_exp = torch.exp(
                attn_score - attn_max[dst_idx]
            )  # [E, num_heads]

            # Softmax denominator per dst node
            sum_exp = torch.zeros(N_dst, self.num_heads, device=attn_score.device)
            sum_exp.scatter_add_(
                0,
                dst_idx.unsqueeze(1).expand(-1, self.num_heads),
                attn_exp,
            )
            attn_weight = attn_exp / (sum_exp[dst_idx] + 1e-9)  # [E, num_heads]
            attn_weight = self.attn_dropout(attn_weight)

            # Store for XAI if requested
            if attention_store is not None:
                attention_store[etype_key] = attn_weight.detach().cpu()

            # Edge-type message transformation
            msg = self.W_msg[etype_key](V.reshape(E, -1))   # [E, hidden_dim]
            msg = msg.view(E, self.num_heads, self.d_k)      # [E, num_heads, d_k]

            # Weight messages by attention and flatten
            weighted_msg = (attn_weight.unsqueeze(-1) * msg).reshape(
                E, self.hidden_dim
            )  # [E, hidden_dim]

            # Accumulate into destination nodes
            aggregated[dst_type].scatter_add_(
                0,
                dst_idx.unsqueeze(1).expand(-1, self.hidden_dim),
                weighted_msg,
            )
            count[dst_type].scatter_add_(
                0,
                dst_idx.unsqueeze(1),
                torch.ones(E, 1, device=dst_idx.device),
            )

        # Output projection + residual + LayerNorm
        out_dict: Dict[str, Tensor] = {}
        for nt, x in x_dict.items():
            n = count[nt].clamp(min=1.0)
            agg = aggregated[nt] / n          # mean aggregation
            out = self.W_out[nt](agg) + x    # residual connection
            out = self.layer_norm[nt](out)
            out_dict[nt] = out

        return out_dict


if __name__ == "__main__":
    # Quick sanity check
    torch.manual_seed(42)
    node_types = ['event', 'segment']
    edge_types = [
        ('event', 'temporal', 'event'),
        ('event', 'stress', 'event'),
        ('segment', 'cross_zone', 'segment'),
        ('event', 'belongs_to', 'segment'),
    ]
    layer = HGTLayer(node_types, edge_types, hidden_dim=64, num_heads=4)

    x_dict = {
        'event':   torch.randn(100, 64),
        'segment': torch.randn(10, 64),
    }
    edge_index_dict = {
        ('event', 'temporal', 'event'):      torch.randint(0, 100, (2, 300)),
        ('event', 'stress', 'event'):        torch.randint(0, 100, (2, 150)),
        ('segment', 'cross_zone', 'segment'):torch.randint(0, 10,  (2, 20)),
        ('event', 'belongs_to', 'segment'):  torch.stack([
            torch.arange(100), torch.randint(0, 10, (100,))
        ]),
    }
    attn_store = {}
    out = layer(x_dict, edge_index_dict, attention_store=attn_store)
    for k, v in out.items():
        print(f"  {k}: {v.shape}")
    print("Attention keys stored:", list(attn_store.keys()))
    print("HGTLayer sanity check PASSED")