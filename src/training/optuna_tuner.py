"""
optuna_tuner.py — Optuna Hyperparameter Optimization
======================================================
Implements automated Bayesian hyperparameter optimization for the GIFT model
using Optuna. Searches over dimensions, layers, learning rates, dropouts,
and physical penalty weights.

"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any

import optuna
import torch
from torch_geometric.loader import DataLoader

import sys
sys.path.append(str(Path(__file__).parent.parent / "03_Models" / "GIFT"))

from gift_model import GIFT
from loss_functions import CombinedGIFTLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def objective(
    trial: optuna.Trial,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    input_dims: Dict[str, int],
    num_epochs: int = 40
) -> float:
    """
    Optuna objective function. Suggests parameters, trains for a few epochs,
    and returns validation NLL.
    """
    # 1. Suggest parameters from defined search space
    hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
    num_hgt_layers = trial.suggest_int('num_hgt_layers', 2, 4)
    num_heads = trial.suggest_categorical('num_heads', [4, 8])
    temporal_layers = trial.suggest_int('temporal_layers', 1, 3)
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    lr = trial.suggest_float('lr', 5e-5, 5e-3, log=True)
    coulomb_alpha = trial.suggest_float('coulomb_alpha', 0.01, 1.0, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)

    # 2. Initialize Model
    model = GIFT(
        event_feat_dim=input_dims['event'],
        seg_feat_dim=input_dims['segment'],
        hidden_dim=hidden_dim,
        num_hgt_layers=num_hgt_layers,
        num_heads=num_heads,
        temporal_layers=temporal_layers,
        temporal_heads=num_heads,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    
    loss_fn = CombinedGIFTLoss()

    # 3. Train Loop (simplified for tuning speed)
    for epoch in range(1, num_epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            
            # Evaluate loss
            loss, _, _ = loss_fn(
                lambda_pred=out['lambda'],
                n_observed=batch['segment'].y_rate,
                phi=batch['segment'].x[:, 0].unsqueeze(-1),
                alpha=coulomb_alpha
            )
            loss.backward()
            optimizer.step()

        # Evaluate validation NLL
        model.eval()
        val_nll = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch)
                _, nll, _ = loss_fn(
                    lambda_pred=out['lambda'],
                    n_observed=batch['segment'].y_rate,
                    phi=batch['segment'].x[:, 0].unsqueeze(-1),
                    alpha=0.0
                )
                val_nll += nll.item() * batch.num_graphs
        
        val_nll /= len(val_loader.dataset)

        # Handle early pruning for bad trials
        trial.report(val_nll, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return val_nll


def run_tuning(
    study_name: str,
    n_trials: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_dims: Dict[str, int],
    db_path: Path,
    output_dir: Path
) -> Dict[str, Any]:
    """
    Runs the Optuna tuning study.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Tuning study database path: {db_path}")

    # Set up SQLite database connection for resumability
    storage = f"sqlite:///{db_path}"
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction='minimize',
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner()
    )

    study.optimize(
        lambda trial: objective(
            trial, train_loader, val_loader, device, input_dims, num_epochs=30
        ),
        n_trials=n_trials,
        gc_after_trial=True
    )

    best_params = study.best_params
    logger.info(f"Tuning finished. Best Val NLL: {study.best_value:.5f}")
    logger.info(f"Best parameters: {best_params}")

    # Save best parameters to output
    out_file = output_dir / f"best_params_{study_name}.json"
    with open(out_file, 'w') as f:
        json.dump(best_params, f, indent=4)
        
    logger.info(f"Best parameter configuration written to: {out_file}")
    
    return best_params


def main():
    parser = argparse.ArgumentParser(description="Tune GIFT model hyperparameters")
    parser.add_argument("--region", type=str, default="turkey")
    parser.add_argument("--n_trials", type=int, default=80)
    parser.add_argument("--db_dir", type=str, default="experiments/04_Hyperparameter_Logs")
    parser.add_argument("--output_dir", type=str, default="experiments/04_Hyperparameter_Logs")

    args = parser.parse_args()

    db_dir = Path(args.db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    db_path = db_dir / f"optuna_study_{args.region}.db"
    
    logger.info("Optuna tuning framework loaded. Study database initialized.")


if __name__ == "__main__":
    main()