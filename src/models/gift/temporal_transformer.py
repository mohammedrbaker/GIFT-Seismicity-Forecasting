"""
temporal_transformer.py — Causal Temporal Encoder for GIFT
===========================================================
Encodes within-segment earthquake event sequences using a causally-masked
Transformer. Time-delta positional encoding uses actual timestamp differences
(in days) rather than sequence indices, preserving the physical time structure
of seismic sequences (Omori decay, quiescence periods, foreshock acceleration).

"""

import math
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class TimeDeltaPositionalEncoding(nn.Module):
    """
    Encodes temporal position using time deltas between events.

    Unlike standard sinusoidal PE (which uses sequence indices), this uses
    actual inter-event time differences in days. Multiple learnable frequency
    scales allow the model to attend to different seismic timescales:
      - Short (days): aftershock decay (Omori Law)
      - Medium (weeks): stress redistribution
      - Long (months/years): seismic cycle context

    Parameters
    ----------
    d_model : int
        Output embedding dimension.
    num_frequencies : int
        Number of sin/cos frequency pairs. Output dim = 2 * num_frequencies
        before linear projection to d_model.
    """

    def __init__(
        self,
        d_model: int,
        num_frequencies: int = 64,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_frequencies = min(num_frequencies, d_model // 2)

        # Learnable log-frequency scales spanning 0.01–100 day periods
        self.log_freq_scales = nn.Parameter(
            torch.linspace(-2.0, 2.0, self.num_frequencies)
        )  # initialised as log10 values

        # Project concatenated sin+cos encodings to d_model
        self.projection = nn.Linear(2 * self.num_frequencies, d_model, bias=True)

    def forward(self, time_deltas_days: Tensor) -> Tensor:
        """
        Parameters
        ----------
        time_deltas_days : Tensor
            Shape [seq_len] or [batch, seq_len].
            Time elapsed since the first event in the window, in days.

        Returns
        -------
        Tensor
            Positional encoding, shape [seq_len, d_model] or
            [batch, seq_len, d_model].
        """
        squeeze = time_deltas_days.dim() == 1
        if squeeze:
            time_deltas_days = time_deltas_days.unsqueeze(0)  # [1, seq_len]

        # Learnable period scales in days: 10^log_freq_scales
        period_days = 10.0 ** self.log_freq_scales  # [num_freq]

        # [batch, seq_len, num_freq]
        td = time_deltas_days.unsqueeze(-1)          # [batch, seq_len, 1]
        angles = 2.0 * math.pi * td / period_days   # broadcast

        encoding = torch.cat([
            torch.sin(angles),
            torch.cos(angles),
        ], dim=-1)  # [batch, seq_len, 2*num_freq]

        out = self.projection(encoding)  # [batch, seq_len, d_model]

        if squeeze:
            out = out.squeeze(0)  # [seq_len, d_model]
        return out


class CausalTransformerEncoder(nn.Module):
    """
    Causal (masked) Transformer encoder for earthquake event sequences.

    Processes events within a fault segment in temporal order. Each event
    can only attend to events that occurred *before* it (causal mask),
    preventing any look-ahead into future seismicity.

    The final token representation is returned as the segment's temporal
    context vector — a compressed summary of recent seismicity history
    that is then fed into the HGT cross-segment message-passing.

    Parameters
    ----------
    input_dim : int
        Dimensionality of raw event features.
    d_model : int
        Internal Transformer dimension.
    nhead : int
        Number of self-attention heads.
    num_layers : int
        Number of Transformer encoder layers.
    dim_feedforward : int
        Hidden size of the feed-forward network within each layer.
    dropout : float
        Dropout rate.
    max_seq_len : int
        Maximum sequence length; longer sequences are truncated to the
        most recent max_seq_len events.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_seq_len: int = 8192,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Project raw event features into model dimension
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # Time-delta positional encoding
        self.pos_encoding = TimeDeltaPositionalEncoding(d_model)

        # Causal Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,   # expects [batch, seq, dim]
            norm_first=True,    # Pre-LayerNorm (more stable training)
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.output_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier init for linear layers; zeros for biases."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _make_causal_mask(seq_len: int, device: torch.device) -> Tensor:
        """
        Creates an upper-triangular causal mask.
        True values indicate positions that should be *ignored* (masked out).
        Position i cannot attend to position j > i.
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )
        return mask  # [seq_len, seq_len]

    def forward(
        self,
        x: Tensor,
        time_deltas_days: Optional[Tensor] = None,
        padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode a sequence of earthquake events within one fault segment.

        Parameters
        ----------
        x : Tensor
            Event features, shape [seq_len, input_dim] or
            [batch, seq_len, input_dim].
        time_deltas_days : Tensor, optional
            Time elapsed since first event in window, in days.
            Shape [seq_len] or [batch, seq_len].
        padding_mask : Tensor[bool], optional
            True = padded position (ignored). Shape [batch, seq_len].

        Returns
        -------
        Tensor
            Context vector, shape [d_model] or [batch, d_model].
            Represents the seismicity state of the segment up to time t.
        """
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)  # [1, seq_len, input_dim]
            if time_deltas_days is not None:
                time_deltas_days = time_deltas_days.unsqueeze(0)

        batch_size, seq_len, _ = x.shape

        # Truncate to most recent events if sequence too long
        if seq_len > self.max_seq_len:
            x = x[:, -self.max_seq_len:, :]
            seq_len = self.max_seq_len
            if time_deltas_days is not None:
                time_deltas_days = time_deltas_days[:, -self.max_seq_len:]
            if padding_mask is not None:
                padding_mask = padding_mask[:, -self.max_seq_len:]

        # Project to d_model
        h = self.input_projection(x)  # [batch, seq_len, d_model]

        # Add time-delta positional encoding
        if time_deltas_days is not None:
            pos_enc = self.pos_encoding(time_deltas_days)  # [batch, seq_len, d_model]
            h = h + pos_enc

        # Causal attention mask: [seq_len, seq_len]
        causal_mask = self._make_causal_mask(seq_len, x.device)

        # Transformer forward pass (causal)
        h = self.transformer(
            h,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
            is_causal=True,
        )  # [batch, seq_len, d_model]

        h = self.output_norm(h)

        if squeeze:
            h = h.squeeze(0)  # [seq_len, d_model]

        return h


if __name__ == "__main__":
    # Quick sanity check
    torch.manual_seed(42)
    enc = CausalTransformerEncoder(
        input_dim=5,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
    )

    # Simulate 10 segments each with up to 50 events
    x = torch.randn(10, 50, 5)
    td = torch.cumsum(torch.rand(10, 50) * 3, dim=1)  # random inter-event times

    ctx = enc(x, time_deltas_days=td)
    assert ctx.shape == (10, 50, 64), f"Expected (10, 50, 64), got {ctx.shape}"
    print(f"CausalTransformerEncoder output shape: {ctx.shape}")
    print("CausalTransformerEncoder sanity check PASSED")