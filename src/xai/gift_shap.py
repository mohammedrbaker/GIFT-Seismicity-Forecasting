"""
gift_shap.py — SHAP Value Interpretability for the Proposed GIFT Model
======================================================================
Applies SHAP's KernelExplainer to the segments features of the GIFT model 
to identify key physical drivers (InSAR coupling, b-value, etc.) of forecasts.
"""

import argparse
import logging
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import shap
import sys

sys.path.append(str(Path(__file__).parent.parent / "03_Models" / "GIFT"))
sys.path.append(str(Path(__file__).parent.parent / "02_Graph_Construction"))

from gift_model import GIFT
from graph_builder import GraphDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def run_gift_shap(
    model_path: Path,
    region: str,
    target_node_idx: int,
    output_dir: Path,
) -> None:
    logger.info("Initializing SHAP analysis for GIFT model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load GIFT model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    model = GIFT(
        event_feat_dim=config.get('event_feat_dim', 3),
        seg_feat_dim=config.get('seg_feat_dim', 5),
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

    # Load graph dataset to get original data structures dynamically by region
    dataset = GraphDataset(
        root=f"02_Data/07_Graph_Dataset_{region}",
        catalog_path=Path(f"02_Data/03_Processed_Catalogs/cleaned_catalog_{region}.csv"),
        features_path=Path(f"02_Data/03_Processed_Catalogs/features_{region}.csv"),
        coupling_path=Path(f"02_Data/04_InSAR_Processed/coupling_{region}.csv")
    )
    # Extract the first graph as background
    data = dataset[0].to(device)

    # Define prediction wrapper for SHAP
    # SHAP passes a 2D numpy array [N_samples, 5] of features for node target_node_idx
    def prediction_wrapper(X_node_features):
        preds = []
        for i in range(len(X_node_features)):
            # Clone graph data structure
            graph_clone = data.clone()
            # Replace features for the target segment node
            seg_features = graph_clone['segment'].x.clone()
            seg_features[target_node_idx] = torch.tensor(X_node_features[i], dtype=torch.float32, device=device)
            graph_clone['segment'].x = seg_features
            
            with torch.no_grad():
                out = model(graph_clone)
                rate = out['lambda'][target_node_idx].item()
            preds.append(rate)
        return np.array(preds)

    # Segment feature definitions
    feature_names = ['InSAR phi', 'delta_v', 'norm_moment', 'seismic_rate_30d', 'b_value_30d']
    
    # Background and target features
    background_x = data['segment'].x[target_node_idx].cpu().numpy().reshape(1, -1)
    
    # Generate variations around the background to evaluate SHAP local attribution
    logger.info("Initializing KernelExplainer...")
    explainer = shap.KernelExplainer(prediction_wrapper, background_x)
    
    # Explain a set of perturbations around the segment node features to get sensitivity curves
    np.random.seed(42)
    perturbations = background_x + np.random.normal(0.0, 0.1, (20, 5))
    # Keep InSAR lock phis in bounds [0, 1]
    perturbations[:, 0] = np.clip(perturbations[:, 0], 0.0, 1.0)
    
    logger.info("Computing SHAP values for GIFT...")
    shap_values = explainer.shap_values(perturbations)

    # Plot SHAP summary
    plt.figure(figsize=(9, 5), dpi=300)
    shap.summary_plot(
        shap_values,
        perturbations,
        feature_names=feature_names,
        show=False
    )
    plt.title("GIFT Model SHAP Attribution Summary", fontsize=12, weight='bold')
    plt.tight_layout()
    
    summary_path = output_dir / "gift_shap_summary.png"
    plt.savefig(summary_path)
    plt.close()
    
    logger.info(f"SHAP explanation successfully saved to: {summary_path}")

def main():
    parser = argparse.ArgumentParser(description="Run SHAP analysis for GIFT model")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--region", type=str, default="turkey")
    parser.add_argument("--node_idx", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="outputs/figures/07_XAI_Attention")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_gift_shap(
        model_path=Path(args.model_path),
        region=args.region,
        target_node_idx=args.node_idx,
        output_dir=out_dir
    )

if __name__ == "__main__":
    main()