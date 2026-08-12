"""
gnn_explainer.py — GNNExplainer Attribution Analysis
=====================================================
Uses PyTorch Geometric's GNNExplainer tool to identify the critical subgraphs,
adjacent nodes, and feature attributes that contribute most to specific GIFT
forecasting results.

"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.explain import Explainer, GNNExplainer

import sys
sys.path.append(str(Path(__file__).parent.parent / "03_Models" / "GIFT"))
sys.path.append(str(Path(__file__).parent.parent / "02_Graph_Construction"))

from gift_model import GIFT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class GIFTExplainerWrapper(torch.nn.Module):
    def __init__(self, model, original_data):
        super().__init__()
        self.model = model
        self.belongs_to = original_data['event', 'belongs_to', 'segment'].edge_index
        self.time_deltas = getattr(original_data['event'], 'time_deltas', None)
        self.event_batch = getattr(original_data['event'], 'batch', None)

    def forward(self, x, edge_index, **kwargs):
        from torch_geometric.data import HeteroData
        data = HeteroData()
        
        # Inject features from Explainer (masked)
        data['event'].x = x['event']
        data['segment'].x = x['segment']
        
        # Inject constants
        data['event', 'belongs_to', 'segment'].edge_index = self.belongs_to
        if self.time_deltas is not None:
            data['event'].time_deltas = self.time_deltas
        if self.event_batch is not None:
            data['event'].batch = self.event_batch
            
        # Inject edge indexes
        for edge_type, idx in edge_index.items():
            data[edge_type].edge_index = idx
            
        out = self.model(data)
        return out['lambda']



def explain_gift_prediction(
    model_path: Path,
    region: str,
    target_node_idx: int,
    output_dir: Path,
) -> None:
    """
    Runs GNNExplainer to explain prediction for a specific segment node.
    """
    logger.info(f"Loading checkpoint: {model_path.name}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model and state dict
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    model = GIFT(
        event_feat_dim=config.get('event_feat_dim', 5),
        seg_feat_dim=config.get('seg_feat_dim', 3),
        hidden_dim=config.get('hidden_dim', 128),
        num_hgt_layers=config.get('num_hgt_layers', 3),
        num_heads=config.get('num_heads', 8),
        temporal_layers=config.get('temporal_layers', 2),
        temporal_heads=config.get('temporal_heads', 8),
        dropout=config.get('dropout', 0.15)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Load graph dataset dynamically using GraphDataset based on region
    from graph_builder import GraphDataset
    dataset = GraphDataset(
        root=f"02_Data/07_Graph_Dataset_{region}",
        catalog_path=Path(f"02_Data/03_Processed_Catalogs/cleaned_catalog_{region}.csv"),
        features_path=Path(f"02_Data/03_Processed_Catalogs/features_{region}.csv"),
        coupling_path=Path(f"02_Data/04_InSAR_Processed/coupling_{region}.csv")
    )
    data = dataset[0].to(device)

    # Wrap model for Explainer compatibility
    wrapped_model = GIFTExplainerWrapper(model, data)

    # PyG Explainer Setup
    explainer = Explainer(
        model=wrapped_model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type=None,
        model_config=dict(
            mode='regression',
            task_level='node',
            return_type='raw',
        ),
    )

    logger.info(f"Explaining segment index node {target_node_idx}...")
    
    # Generate explanation
    # Note: custom wrapping to handle heterogeneous data formats
    explanation = explainer(
        x=data.x_dict,
        edge_index=data.edge_index_dict,
        index=target_node_idx,
        target_node_type='segment'
    )

    # Plot attribute importance
    node_mask = explanation.node_mask_dict['segment']
    node_feat_importance = node_mask.abs().sum(dim=0).cpu().numpy()
    
    feature_names = ['InSAR phi', 'delta_v', 'norm_moment', 'seismic_rate_30d', 'b_value_30d']
    
    plt.figure(figsize=(8, 5), dpi=300)
    plt.barh(feature_names, node_feat_importance, color='#d95f02')
    plt.xlabel('GNNExplainer Feature Attribution Weight')
    plt.title(f'Segment Node Feature Attribution (Node Index {target_node_idx})')
    plt.tight_layout()
    
    out_img = output_dir / f"gnnexplainer_segment_{target_node_idx}.png"
    plt.savefig(out_img)
    plt.close()
    
    logger.info(f"Explanation figure successfully saved to: {out_img}")


def main():
    parser = argparse.ArgumentParser(description="Explain predictions using GNNExplainer")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--region", type=str, default="turkey")
    parser.add_argument("--node_idx", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="outputs/figures/07_XAI_Attention")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("GNNExplainer diagnostic pipeline initialized.")
    explain_gift_prediction(
        model_path=Path(args.model_path),
        region=args.region,
        target_node_idx=args.node_idx,
        output_dir=out_dir
    )


if __name__ == "__main__":
    main()