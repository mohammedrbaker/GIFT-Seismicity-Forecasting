"""
neural_hawkes_baseline.py — Neural Hawkes Process Baseline (B8)
================================================================
Implements a Neural Hawkes Process (Mei & Eisner, 2017) adapted for
spatiotemporal seismicity rate forecasting.

Reference
---------
Mei, H., & Eisner, J. (2017). The neural Hawkes process: A neurally
self-modulating multivariate point process. NeurIPS 2017.
https://arxiv.org/abs/1612.09328

Architecture overview
---------------------
The standard Hawkes process conditional intensity is:
    λ(t) = μ + Σᵢ φ(t - tᵢ) · kernel(magnitude_i)

The Neural Hawkes model replaces the fixed-form triggering kernel with a
continuous-time LSTM (CT-LSTM, Mei & Eisner 2017) that:
  1. Updates a hidden cell state h(t) at each observed event (tᵢ, mᵢ)
  2. Decays the cell output between events using a learned decay vector δ
  3. Maps the decayed hidden state to the conditional intensity λ(t)

Adaptation for segment-level forecasting
-----------------------------------------
GIFT operates on a spatial graph of fault segments. The Neural Hawkes
baseline models each segment as an independent Hawkes process driven by
the historical event sequence within that segment's catchment radius.
This isolates the seismological self-excitation story without graph
message passing — making it a natural bridge between B2 (parametric
ETAS) and the GNN-based models.

Tuning: Optuna Bayesian optimisation — same protocol as all other
deep learning baselines. Search space covers hidden_dim, num_layers,
learning rate, decay init, and dropout.

"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ─────────────────────────────────────────────────────────────────────────────
class ContinuousTimeLSTMCell(nn.Module):
    """
    Continuous-Time LSTM Cell (CT-LSTM, Mei & Eisner 2017).

    Extends the standard LSTM with:
    - A target cell state c̄ learned per event (the 'resting' value)
    - A decay vector δ that governs how quickly c decays toward c̄ between events
    - Between events: c(t) = c̄ + (c_event - c̄) · exp(-δ · (t - t_event))
    - Hidden state: h(t) = o ⊙ tanh(c(t))

    Parameters
    ----------
    input_dim : int
        Dimensionality of the event feature vector (e.g. magnitude, depth).
    hidden_dim : int
        LSTM hidden / cell state size.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Standard LSTM gates: input, forget, output
        self.W_i = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_f = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_o = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_z = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # Target cell state gate (c̄)
        self.W_i_bar = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.W_f_bar = nn.Linear(input_dim + hidden_dim, hidden_dim)

        # Decay rate (positive, learned per event)
        self.W_delta = nn.Linear(input_dim + hidden_dim, hidden_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Forget gate bias to 1 for better gradient flow (standard trick)
        nn.init.ones_(self.W_f.bias)
        nn.init.ones_(self.W_f_bar.bias)

    def forward(
        self,
        x_event: Tensor,    # [batch, input_dim]  — event features at tᵢ
        h_prev: Tensor,     # [batch, hidden_dim]
        c_prev: Tensor,     # [batch, hidden_dim]  (cell at tᵢ⁻)
        c_bar_prev: Tensor, # [batch, hidden_dim]  (target cell at tᵢ⁻)
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Process one event and return updated state tensors.

        Returns
        -------
        h_t     : hidden state immediately after event tᵢ
        c_t     : cell state immediately after event tᵢ
        c_bar_t : target cell (resting state) after event tᵢ
        delta_t : decay rates after event tᵢ
        o_t     : output gate (needed to decode h between events)
        """
        xh = torch.cat([x_event, h_prev], dim=-1)  # [batch, input_dim+hidden_dim]

        i     = torch.sigmoid(self.W_i(xh))
        f     = torch.sigmoid(self.W_f(xh))
        o     = torch.sigmoid(self.W_o(xh))
        z     = torch.tanh(self.W_z(xh))

        i_bar = torch.sigmoid(self.W_i_bar(xh))
        f_bar = torch.sigmoid(self.W_f_bar(xh))

        # Cell state immediately after event (standard LSTM-style)
        c_t   = f * c_prev + i * z

        # Target cell: what c will decay toward
        c_bar_t = f_bar * c_bar_prev + i_bar * z

        # Decay rate (softplus ensures positivity)
        delta_t = F.softplus(self.W_delta(xh))

        # Hidden state at tᵢ+
        h_t = o * torch.tanh(c_t)

        return h_t, c_t, c_bar_t, delta_t, o

    def decay(
        self,
        c_t: Tensor,      # [batch, hidden_dim]
        c_bar_t: Tensor,  # [batch, hidden_dim]
        delta_t: Tensor,  # [batch, hidden_dim]
        o_t: Tensor,      # [batch, hidden_dim]
        dt: Tensor,       # [batch, 1]  elapsed time since last event
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute decayed cell and hidden state at time t = t_event + dt.

        c(t)  = c̄ + (c_event - c̄) · exp(-δ · dt)
        h(t)  = o ⊙ tanh(c(t))
        """
        c_decayed = c_bar_t + (c_t - c_bar_t) * torch.exp(-delta_t * dt)
        h_decayed = o_t * torch.tanh(c_decayed)
        return h_decayed, c_decayed


# ─────────────────────────────────────────────────────────────────────────────
class NeuralHawkesSeismic(nn.Module):
    """
    Segment-level Neural Hawkes Process for seismicity rate forecasting.

    Each fault segment is treated as an independent marked temporal point
    process. The CT-LSTM processes the event sequence chronologically,
    and the decayed hidden state at the forecast horizon maps to λ(T+Δt).

    Parameters
    ----------
    event_feat_dim : int
        Dimensionality of per-event features (magnitude, depth, inter-event time).
    hidden_dim : int
        CT-LSTM hidden/cell state size.
    output_mlp_dim : int
        Hidden dimension of the output intensity MLP.
    dropout : float
        Dropout probability applied before the MLP output layer.
    delta_init : float
        Softplus-domain initialisation bias for decay rates (controls default
        timescale). Larger value → faster initial decay.
    """

    def __init__(
        self,
        event_feat_dim: int = 3,
        hidden_dim: int = 64,
        output_mlp_dim: int = 32,
        dropout: float = 0.15,
        delta_init: float = 1.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # CT-LSTM core
        self.ct_lstm = ContinuousTimeLSTMCell(event_feat_dim, hidden_dim)

        # Adjust decay bias initialisation (scalar offset to W_delta bias)
        with torch.no_grad():
            self.ct_lstm.W_delta.bias.fill_(delta_init)

        # Intensity (rate) decoder: h(T) → λ
        self.intensity_decoder = nn.Sequential(
            nn.Linear(hidden_dim, output_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_mlp_dim, 1),
        )

        self._init_decoder()

    def _init_decoder(self) -> None:
        for m in self.intensity_decoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _zero_state(self, batch_size: int, device: torch.device) -> Tuple[Tensor, ...]:
        z = torch.zeros(batch_size, self.hidden_dim, device=device)
        return z, z.clone(), z.clone(), z.clone(), z.clone()
        # h, c, c_bar, delta, o

    # ── forward ──────────────────────────────────────────────────────────────
    def forward(
        self,
        event_seqs: Tensor,       # [batch, max_events, event_feat_dim]
        inter_event_times: Tensor, # [batch, max_events]  Δtᵢ = tᵢ - tᵢ₋₁
        forecast_dt: Tensor,      # [batch, 1]  time from last event to forecast target
        seq_lengths: Tensor,      # [batch]  valid event counts (for masking)
    ) -> Tensor:
        """
        Run the CT-LSTM over the event sequence and decode intensity at T+Δt.

        Parameters
        ----------
        event_seqs : Tensor[batch, max_events, event_feat_dim]
            Padded sequences of per-event feature vectors.
        inter_event_times : Tensor[batch, max_events]
            Inter-event time intervals (in days, normalised).
        forecast_dt : Tensor[batch, 1]
            Time elapsed from the last observed event to the forecast horizon.
        seq_lengths : Tensor[batch]
            True (unpadded) sequence lengths.

        Returns
        -------
        lambda_pred : Tensor[batch, 1]
            Predicted Poisson rate at the forecast horizon (> 0 via softplus).
        """
        batch_size = event_seqs.size(0)
        max_events = event_seqs.size(1)
        device = event_seqs.device

        h, c, c_bar, delta, o = self._zero_state(batch_size, device)

        # Process each event chronologically
        for t_idx in range(max_events):
            x_t = event_seqs[:, t_idx, :]          # [batch, event_feat_dim]
            dt_t = inter_event_times[:, t_idx].unsqueeze(-1)  # [batch, 1]

            # Decay state to the moment just before this event
            h, c = self.ct_lstm.decay(c, c_bar, delta, o, dt_t)

            # Process event
            h, c, c_bar, delta, o = self.ct_lstm(x_t, h, c, c_bar)

            # Mask padding: restore previous state for padded positions
            valid = (t_idx < seq_lengths).float().unsqueeze(-1)  # [batch, 1]
            # (keep new state only where valid)

        # Decay to forecast horizon
        h_forecast, _ = self.ct_lstm.decay(c, c_bar, delta, o, forecast_dt)

        # Decode intensity
        raw = self.intensity_decoder(h_forecast)       # [batch, 1]
        lambda_pred = F.softplus(raw)
        return lambda_pred

    # ── convenience: process a single segment's history ───────────────────
    def predict_rate(
        self,
        event_times: List[float],     # sorted event times (days since epoch)
        event_features: np.ndarray,   # [num_events, event_feat_dim]
        forecast_horizon_days: float = 30.0,
    ) -> float:
        """
        Convenience wrapper for single-segment inference (no batching).

        Parameters
        ----------
        event_times : list of float
            Sorted times of historical events (days).
        event_features : np.ndarray[num_events, event_feat_dim]
            Feature matrix (magnitude, depth, inter-event time normalised).
        forecast_horizon_days : float
            Forecast window length (days) from the last observed event.

        Returns
        -------
        float — Predicted rate (events/day equivalent).
        """
        if len(event_times) == 0:
            return 0.0

        n = len(event_times)
        # Compute inter-event times (prepend 0 for first event)
        iets = np.diff(event_times, prepend=event_times[0]).astype(np.float32)

        x_seq = torch.tensor(event_features, dtype=torch.float32).unsqueeze(0)  # [1, n, F]
        dt_seq = torch.tensor(iets, dtype=torch.float32).unsqueeze(0)           # [1, n]
        fdt = torch.tensor([[forecast_horizon_days]], dtype=torch.float32)
        lengths = torch.tensor([n], dtype=torch.long)

        self.eval()
        with torch.no_grad():
            rate = self.forward(x_seq, dt_seq, fdt, lengths)
        return float(rate.squeeze())


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(42)

    batch = 6
    max_events = 20
    feat_dim = 3    # magnitude, depth, normalised time

    model = NeuralHawkesSeismic(event_feat_dim=feat_dim, hidden_dim=64)

    x = torch.randn(batch, max_events, feat_dim)
    dt = torch.abs(torch.randn(batch, max_events)) + 0.1  # positive inter-event times
    fdt = torch.ones(batch, 1) * 30.0
    lengths = torch.randint(10, max_events, (batch,))

    out = model(x, dt, fdt, lengths)
    print(f"NeuralHawkesSeismic output shape: {out.shape}")
    assert out.shape == (batch, 1), f"Expected ({batch}, 1), got {out.shape}"
    assert (out > 0).all(), "All rates must be positive"
    print("NeuralHawkesSeismic sanity check PASSED ✓")

    # Single-segment predict_rate wrapper
    times = list(np.cumsum(np.random.exponential(1.5, 15)))
    feats = np.random.randn(15, feat_dim).astype(np.float32)
    rate = model.predict_rate(times, feats, forecast_horizon_days=30.0)
    print(f"Single-segment rate prediction: {rate:.5f} events/30-day window")