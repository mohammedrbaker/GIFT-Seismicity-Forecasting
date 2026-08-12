"""
lstm_baseline.py — Sequential LSTM Baseline Model (B3)
======================================================
Defines a stacked LSTM model that processes rolling temporal features of fault
segments to forecast seismicity rate without spatial message-passing.

"""

import torch
import torch.nn as nn
from torch import Tensor


class SeismicLSTM(nn.Module):
    """
    Long Short-Term Memory (LSTM) baseline model.
    Processes sequential segment-level seismicity features.
    
    Parameters
    ----------
    input_dim : int
        Number of input rolling features per sequence step.
    hidden_dim : int
        Internal LSTM hidden state size.
    num_layers : int
        Number of stacked LSTM cells.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.15
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : Tensor[batch, seq_len, input_dim]
            Sequence of segment features.

        Returns
        -------
        lambda_pred : Tensor[batch, 1]
            Predicted Poisson rate at the final step. Always > 0.
        """
        # LSTM forward: outputs shape [batch, seq_len, hidden_dim]
        # h_n shape [num_layers, batch, hidden_dim]
        out, (h_n, c_n) = self.lstm(x)
        
        # Take the final sequence step embedding
        last_step = out[:, -1, :]  # [batch, hidden_dim]
        
        # Project to lambda output
        raw = self.mlp(last_step)  # [batch, 1]
        lambda_pred = torch.log1p(torch.exp(raw))  # softplus equivalent
        
        return lambda_pred


if __name__ == "__main__":
    # Sanity check
    torch.manual_seed(42)
    model = SeismicLSTM(input_dim=10, hidden_dim=64, num_layers=2)
    
    mock_input = torch.randn(8, 12, 10)  # batch=8, sequence=12 steps, features=10
    out = model(mock_input)
    print(f"LSTM output shape: {out.shape}")
    assert out.shape == (8, 1)
    assert (out > 0).all()
    print("SeismicLSTM sanity check PASSED")