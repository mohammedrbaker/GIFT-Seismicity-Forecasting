"""
coupling_vs_rate_plot.py — Physical Interpretability Check
==========================================================
Generates a scatter plot mapping segment InSAR coupling coefficient phi (x-axis)
versus the GIFT model predicted seismicity rate lambda (y-axis).
Expects a positive correlation to verify physically consistent model learning.
"""

import argparse
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import torch
import sys

# Append model and graph paths
sys.path.append(str(Path(__file__).parent.parent / "03_Models" / "GIFT"))
sys.path.append(str(Path(__file__).parent.parent / "02_Graph_Construction"))

from gift_model import GIFT
from graph_builder import GraphDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def plot_coupling_vs_rate(
    phi_vals: np.ndarray,
    lambda_preds: np.ndarray,
    output_path: Path,
) -> None:
    """
    Plots coupling vs rate scatter and calculates trend lines.
    """
    logger.info("Plotting coupling vs predicted rate scatter diagram...")
    
    # Calculate regression metrics
    slope, intercept, r_value, p_value, std_err = stats.linregress(phi_vals, lambda_preds)
    
    plt.figure(figsize=(8, 6), dpi=300)
    plt.scatter(phi_vals, lambda_preds, alpha=0.6, color='#377eb8', edgecolors='k', label='Fault Segments')
    
    # Regression line
    x_line = np.linspace(0.0, 1.0, 100)
    y_line = slope * x_line + intercept
    plt.plot(x_line, y_line, color='#e41a1c', linestyle='--', linewidth=2, 
             label=f'Linear Fit (r={r_value:.2f}, p={p_value:.4f})')

    plt.xlabel('InSAR Coupling Coefficient ($\\phi$) [0=Creep, 1=Locked]', fontsize=11)
    plt.ylabel('GIFT Predicted Seismicity Rate ($\\lambda$) [events/day]', fontsize=11)
    plt.title('Physical Interpretability: Fault Locking vs. Predicted Rate', fontsize=12, weight='bold')
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.01, max(lambda_preds) * 1.1 if len(lambda_preds) > 0 else 1.0)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    logger.info(f"Physical interpretability scatter plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot InSAR coupling vs predicted rates")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--region", type=str, default="turkey")
    parser.add_argument("--output_path", type=str, default=None)

    args = parser.parse_args()

    model_path = Path(args.model_path)
    region = args.region
    
    if args.output_path:
        out_path = Path(args.output_path)
    else:
        out_path = Path(f"outputs/figures/11_Physical_Interpretability/{region}_coupling_vs_rate_scatter.png")
        
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(f"Loading GIFT model from: {model_path.name}")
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
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    logger.info(f"Loading dataset for: {region}")
    dataset = GraphDataset(
        root=f"02_Data/07_Graph_Dataset_{region}",
        catalog_path=Path(f"02_Data/03_Processed_Catalogs/cleaned_catalog_{region}.csv"),
        features_path=Path(f"02_Data/03_Processed_Catalogs/features_{region}.csv"),
        coupling_path=Path(f"02_Data/04_InSAR_Processed/coupling_{region}.csv")
    )
    
    n = len(dataset)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    test_dataset = dataset[n_train + n_val:]

    logger.info("Extracting real coupling and model predictions on test split...")
    phi_list = []
    lambda_list = []
    
    for g in test_dataset:
        g = g.to(device)
        phi_list.append(g['segment'].x[:, 0].cpu())
        with torch.no_grad():
            out = model(g)
            lambda_list.append(out['lambda'].cpu())
            
    phi_vals = torch.cat(phi_list).numpy().flatten()
    lambda_preds = torch.cat(lambda_list).numpy().flatten()

    plot_coupling_vs_rate(phi_vals, lambda_preds, out_path)


if __name__ == "__main__":
    main()