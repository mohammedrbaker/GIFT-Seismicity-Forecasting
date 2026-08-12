"""
decoder.py — Poisson Intensity Decoder and Coulomb Penalty Loss for GIFT
=========================================================================
The decoder converts segment-level HGT embeddings into predicted seismicity
rates (events/day per segment), modelled as a Poisson process intensity.

The CoulombPenaltyLoss enforces the physical prior: fault segments with high
InSAR inter-seismic coupling (locked segments, phi > threshold) should have
non-negligible predicted seismicity rates. This physics-informed constraint
penalises predictions that are physically implausible.

"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PoissonDecoder(nn.Module):
    """
    MLP decoder that maps segment embeddings to Poisson intensity lambda.

    Architecture:
        hidden_dim → hidden_dim//2 → hidden_dim//4 → 1
    Final activation: softplus, ensuring lambda > 0 at all times.

    Parameters
    ----------
    hidden_dim : int
        Input embedding dimension (output of HGT layer for segment nodes).
    dropout : float
        Dropout rate between MLP layers.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()

        mid1 = max(hidden_dim // 2, 16)
        mid2 = max(hidden_dim // 4, 8)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mid1),
            nn.LayerNorm(mid1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid1, mid2),
            nn.LayerNorm(mid2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Initialise final bias to a small positive value so lambda starts near 0.01
        nn.init.constant_(self.mlp[-1].bias, -4.6)  # softplus(-4.6) ≈ 0.01

    def forward(self, segment_embeddings: Tensor) -> Tensor:
        """
        Parameters
        ----------
        segment_embeddings : Tensor[N_segments, hidden_dim]

        Returns
        -------
        lambda_pred : Tensor[N_segments, 1]
            Predicted Poisson intensity (events/day) per segment. Always > 0.
        """
        raw = self.mlp(segment_embeddings)          # [N, 1]
        lambda_pred = F.softplus(raw)               # ensures positivity
        return lambda_pred


class CoulombPenaltyLoss(nn.Module):
    """
    Soft physical constraint: penalises model predictions where a highly-locked
    fault segment (high InSAR coupling phi) is assigned near-zero seismicity rate.

    Physical rationale:
      - A segment with phi ≈ 1.0 (fully locked) is accumulating elastic strain.
      - It is physically implausible to predict negligible seismicity there long-term.
      - This loss term guides the model towards physically consistent predictions.

    Note: This is a *soft* constraint — the model can still predict low lambda
    for locked segments if the data strongly supports it (the alpha weighting
    in the combined loss controls how hard this constraint is enforced).

    Parameters
    ----------
    phi_threshold : float
        Minimum coupling value above which the penalty activates (default 0.7).
    lambda_min : float
        Minimum predicted rate below which the penalty fires (default 0.01 events/day).
    """

    def __init__(
        self,
        phi_threshold: float = 0.7,
        lambda_min: float = 0.01,
    ):
        super().__init__()
        self.phi_threshold = phi_threshold
        self.lambda_min = lambda_min

    def forward(
        self,
        lambda_pred: Tensor,
        phi: Tensor,
    ) -> Tensor:
        """
        Parameters
        ----------
        lambda_pred : Tensor[N_segments, 1] or [N_segments]
            Predicted seismicity rates.
        phi : Tensor[N_segments] or [N_segments, 1]
            InSAR inter-seismic coupling coefficients in [0, 1].

        Returns
        -------
        penalty : Tensor scalar
            Mean coupling-weighted penalty across locked segments.
        """
        lam = lambda_pred.squeeze(-1)   # [N]
        phi_flat = phi.squeeze(-1)      # [N]

        # Segments that are above the locking threshold
        locked_mask = phi_flat > self.phi_threshold  # [N] bool

        if locked_mask.sum() == 0:
            # No locked segments in this batch — penalty is zero
            return torch.tensor(0.0, device=lam.device, requires_grad=True)

        lam_locked = lam[locked_mask]       # [N_locked]
        phi_locked = phi_flat[locked_mask]  # [N_locked]

        # Penalty activates when lambda_pred < lambda_min
        # ReLU(lambda_min - lambda) — positive only when prediction is too low
        deficit = F.relu(self.lambda_min - lam_locked)  # [N_locked]

        # Weight by coupling strength: stronger locking → stronger penalty
        penalty = (phi_locked * deficit).mean()

        return penalty


if __name__ == "__main__":
    # Sanity checks
    torch.manual_seed(42)

    decoder = PoissonDecoder(hidden_dim=128)
    emb = torch.randn(20, 128)
    lam = decoder(emb)
    assert lam.shape == (20, 1), f"Expected (20,1), got {lam.shape}"
    assert (lam > 0).all(), "All predicted rates must be positive"
    print(f"PoissonDecoder output shape: {lam.shape}, range: [{lam.min().item():.4f}, {lam.max().item():.4f}]")

    penalty_fn = CoulombPenaltyLoss(phi_threshold=0.7, lambda_min=0.01)
    phi = torch.rand(20)           # random coupling values
    penalty = penalty_fn(lam, phi)
    print(f"CoulombPenaltyLoss: {penalty.item():.6f}")

    print("decoder.py sanity check PASSED")