from __future__ import annotations

import torch
from torch import nn


class RecurrentRegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        model_type: str,
        hidden_size: int,
        head_size: int = 128,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        model_type = model_type.lower()
        recurrent_class = {"lstm": nn.LSTM, "gru": nn.GRU}.get(model_type)
        if recurrent_class is None:
            raise ValueError(f"unsupported model type: {model_type}")
        self.input_size = int(input_size)
        self.model_type = model_type
        self.hidden_size = int(hidden_size)
        self.recurrent = recurrent_class(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, int(head_size)),
            nn.LayerNorm(int(head_size)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(head_size), 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.recurrent.reset_parameters()
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        if values.ndim != 3 or values.shape[-1] != self.input_size:
            raise ValueError("sequence input dimension mismatch")
        if lengths.ndim != 1 or len(lengths) != len(values):
            raise ValueError("sequence length shape mismatch")
        if torch.any(lengths < 1) or torch.any(lengths > values.shape[1]):
            raise ValueError("sequence lengths are outside valid bounds")
        packed = nn.utils.rnn.pack_padded_sequence(
            values,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, state = self.recurrent(packed)
        hidden = state[0] if self.model_type == "lstm" else state
        return self.head(hidden[-1]).squeeze(-1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
