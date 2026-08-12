"""
plot_ablation.py — Ablation Study Waterfall Chart
==================================================
Generates a horizontal waterfall bar chart displaying the F1-Score drop
corresponding to each removed component (from Table 2).
Bars are color-coded based on the magnitude of the impact.

"""

import argparse
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def plot_ablation_waterfall(
    ablation_csv: Path,
    output_dir: Path,
) -> None:
    """
    Plots horizontal waterfall chart of F1 drops.
    """
    logger.info("Plotting ablation waterfall chart...")
    df = pd.read_csv(ablation_csv)
    
    # Map Greek delta symbol columns to standard spelled-out names
    df = df.rename(columns={'Δ F1': 'Delta F1', 'Δ Accuracy': 'Delta Accuracy'})

    # Filter out rows that are not yet computed (PENDING)
    df = df[~df['Delta F1'].astype(str).str.contains("PENDING", na=True)]

    # Exclude full model reference for plotting delta values
    subset = df[df['Ablation Variant'] != 'GIFT (Full)'].copy()
    
    variants = subset['Ablation Variant'].tolist()
    
    deltas = []
    errors = []
    
    for val in subset['Delta F1']:
        val_clean = val.replace('[', ' ').replace(']', ' ').replace(',', ' ')
        subparts = [float(x) for x in val_clean.split() if x]
        mean = subparts[0]
        lower = subparts[1]
        upper = subparts[2]
        
        deltas.append(mean)
        # Error bounds relative to mean (absolute distance)
        errors.append([abs(mean - lower), abs(upper - mean)])
        
    errors = np.array(errors).T
    
    # Sort variants by size of drop (most negative to least negative)
    indices = np.argsort(deltas)
    variants = [variants[idx] for idx in indices]
    deltas = [deltas[idx] for idx in indices]
    errors = errors[:, indices]

    # Map color scale: larger drop -> darker red, smaller drop -> orange/yellow
    norm_deltas = np.abs(deltas)
    norm_deltas /= (norm_deltas.max() + 1e-9)
    colors = [plt.cm.YlOrRd(0.3 + 0.6 * nd) for nd in norm_deltas]

    plt.figure(figsize=(10, 6), dpi=300)
    
    # Horizontal bar plot
    bars = plt.barh(variants, deltas, xerr=errors, color=colors, edgecolor='k', capsize=5, alpha=0.85)
    
    # Add vertical line at 0.0 (reference)
    plt.axvline(0.0, color='black', linestyle='-', linewidth=1.5)
    
    # Add values on top of bars
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width - 0.015 if width < 0 else width + 0.01,
            bar.get_y() + bar.get_height()/2.,
            f"{width:.2f}",
            ha='right' if width < 0 else 'left',
            va='center',
            fontsize=9,
            weight='bold'
        )

    plt.xlabel('$\Delta$ F1-Score (Ablation Variant $-$ GIFT Full)', fontsize=11)
    plt.title('Ablation Analysis: Contribution of GIFT Architectural Components', fontsize=12, weight='bold')
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    out_path = output_dir / "ablation_waterfall.png"
    plt.savefig(out_path)
    plt.close()
    
    logger.info(f"Ablation waterfall chart saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot ablation waterfall chart")
    parser.add_argument("--ablation_csv", type=str, default="outputs/tables/Table2_Ablation_Results.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/figures/06_Ablation_Study")

    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostic run
    plot_ablation_waterfall(Path(args.ablation_csv), out_dir)


if __name__ == "__main__":
    main()