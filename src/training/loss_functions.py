"""
loss_functions.py — Loss Functions for GIFT Training
=====================================================
Defines the loss functions used for training and evaluating GIFT.
Includes Poisson negative log-likelihood (NLL) loss, the combined loss with the
Coulomb physical penalty, and the Brier Skill Score (BSS) metric calculation.

"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from decoder import CoulombPenaltyLoss


def poisson_nll_loss(
    lambda_pred: Tensor,
    n_observed: Tensor,
    delta_t: float = 30.0,
) -> Tensor:
    """
    Computes the Poisson negative log-likelihood loss.
    
    The probability of observing n events in interval delta_t given rate lambda is:
        P(n | lambda) = ( (lambda * delta_t)^n * exp(-lambda * delta_t) ) / n!
    
    Taking the negative log yields (omitting the log(n!) term which is constant
    with respect to parameters):
        NLL = -n * log(lambda * delta_t) + lambda * delta_t

    Parameters
    ----------
    lambda_pred : Tensor
        Predicted Poisson intensity rate (events/day). Shape [N, 1] or [N].
    n_observed : Tensor
        Observed event counts in the forecast window. Shape [N, 1] or [N].
    delta_t : float
        Length of the forecast window in days (default 30.0).

    Returns
    -------
    Tensor scalar
        Mean Poisson NLL loss across segments.
    """
    # Align shapes
    lam = lambda_pred.squeeze(-1)   # [N]
    n = n_observed.squeeze(-1)       # [N]

    expected_count = lam * delta_t   # [N]

    # Add small epsilon inside log to prevent nan on zero predictions
    log_term = n * torch.log(expected_count + 1e-9)

    nll = expected_count - log_term  # [N]
    return nll.mean()


class CombinedGIFTLoss(nn.Module):
    """
    Combined loss function for GIFT.
    Fuses the data-driven Poisson NLL with the physics-informed Coulomb penalty.
    """
    def __init__(
        self,
        phi_threshold: float = 0.7,
        lambda_min: float = 0.01
    ):
        super().__init__()
        self.coulomb_penalty = CoulombPenaltyLoss(
            phi_threshold=phi_threshold,
            lambda_min=lambda_min
        )

    def forward(
        self,
        lambda_pred: Tensor,
        n_observed: Tensor,
        phi: Tensor,
        alpha: float,
        delta_t: float = 30.0
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Parameters
        ----------
        lambda_pred : Tensor
            Predicted Poisson rate.
        n_observed : Tensor
            Observed earthquake counts.
        phi : Tensor
            InSAR coupling coefficient.
        alpha : float
            Physics loss scaling coefficient.
        delta_t : float
            Forecast window length (days).

        Returns
        -------
        total_loss : Tensor scalar
        nll_term : Tensor scalar
        penalty_term : Tensor scalar
        """
        nll = poisson_nll_loss(lambda_pred, n_observed, delta_t)
        penalty = self.coulomb_penalty(lambda_pred, phi)
        total_loss = nll + alpha * penalty
        return total_loss, nll, penalty


def compute_bss(
    lambda_pred_model: Tensor,
    lambda_pred_reference: Tensor,
    n_observed: Tensor,
    delta_t: float = 30.0
) -> float:
    """
    Computes Brier Skill Score (BSS) relative to a reference model.
    BSS = 1 - BS_model / BS_reference.
    
    Exceedance probability p of observing at least 1 event (n >= 1) is:
        p = 1 - exp(-lambda * delta_t)

    Parameters
    ----------
    lambda_pred_model : Tensor
        Model predictions.
    lambda_pred_reference : Tensor
        Reference model predictions (e.g. Stationary Poisson or ETAS).
    n_observed : Tensor
        Observed counts.
    delta_t : float
        Window length (days).

    Returns
    -------
    float
        Brier Skill Score. BSS > 0 means the model outperforms reference.
    """
    # Convert observed count to binary outcome: 1 if >=1 event occurred, else 0
    y_true = (n_observed.squeeze() >= 1.0).float()

    # Calculate exceedance probabilities
    p_model = 1.0 - torch.exp(-lambda_pred_model.squeeze() * delta_t)
    p_ref = 1.0 - torch.exp(-lambda_pred_reference.squeeze() * delta_t)

    # Compute Brier Scores
    bs_model = torch.mean((p_model - y_true) ** 2).item()
    bs_ref = torch.mean((p_ref - y_true) ** 2).item()

    if bs_ref == 0:
        return 0.0
    return 1.0 - (bs_model / bs_ref)


if __name__ == "__main__":
    # Test calculations
    torch.manual_seed(42)
    lam_pred = torch.rand(10, 1) * 0.1
    n_obs = torch.randint(0, 3, (10, 1)).float()
    
    nll = poisson_nll_loss(lam_pred, n_obs)
    print(f"Poisson NLL: {nll.item():.4f}")

    loss_fn = CombinedGIFTLoss()
    phi = torch.rand(10, 1)
    tot, nll_val, pen = loss_fn(lam_pred, n_obs, phi, alpha=0.5)
    print(f"Total Loss: {tot.item():.4f} (NLL: {nll_val.item():.4f}, Penalty: {pen.item():.4f})")

    lam_ref = torch.full_like(lam_pred, 0.02)
    bss = compute_bss(lam_pred, lam_ref, n_obs)
    print(f"Brier Skill Score: {bss:.4f}")
    print("loss_functions.py sanity check PASSED")