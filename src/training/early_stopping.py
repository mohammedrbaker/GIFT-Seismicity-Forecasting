"""
early_stopping.py — Early Stopping and Checkpointing Utilities
==============================================================
Monitors validation metric during training to trigger early termination if
overfitting occurs, and handles serialising best weights.

"""

import copy
import logging
from typing import Dict, Any, Optional
from pathlib import Path
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping utility to prevent overfitting.
    
    Tracks validation score. If performance does not improve for a given patience,
    stops training and restores model weights from the best checkpoint.
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 0.0,
        mode: str = 'min',
        restore_best_weights: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights

        self.counter = 0
        self.best_epoch = 0
        self.early_stop = False
        self.best_weights: Optional[Dict[str, Any]] = None

        if self.mode == 'min':
            self.best_score = float('inf')
        else:
            self.best_score = float('-inf')

    def __call__(self, val_metric: float, epoch: int, model: nn.Module) -> bool:
        """
        Evaluate if training should stop.
        
        Returns: True if training should terminate, False otherwise.
        """
        is_improved = False
        if self.mode == 'min':
            if val_metric < (self.best_score - self.min_delta):
                is_improved = True
        else:
            if val_metric > (self.best_score + self.min_delta):
                is_improved = True

        if is_improved:
            self.best_score = val_metric
            self.best_epoch = epoch
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = copy.deepcopy(model.state_dict())
            logger.info(f"Validation metric improved to {val_metric:.6f} at epoch {epoch}.")
        else:
            self.counter += 1
            logger.info(f"Early stopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                logger.info(f"Early stopping triggered. Best score: {self.best_score:.6f} at epoch {self.best_epoch}.")
                self.early_stop = True

        return self.early_stop

    def restore(self, model: nn.Module) -> None:
        """Restores model to state_dict of best epoch."""
        if self.restore_best_weights and self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            logger.info("Restored best model weights.")


def checkpoint_model(
    model: nn.Module,
    path: str,
    epoch: int,
    val_nll: float,
    config: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None
) -> None:
    """
    Saves a model checkpoint file.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_nll': val_nll,
        'config': config
    }
    if optimizer is not None:
        state['optimizer_state_dict'] = optimizer.state_dict()
        
    torch.save(state, dest)
    logger.info(f"Checkpoint saved to {dest.resolve()}")