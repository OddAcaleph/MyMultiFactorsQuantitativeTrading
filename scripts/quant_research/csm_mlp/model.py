from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(
        self,
        continuous_count: int,
        binary_count: int,
        missing_count: int,
        hidden_sizes: Sequence[int] = (512, 256, 128),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.continuous_count = int(continuous_count)
        self.binary_count = int(binary_count)
        self.missing_count = int(missing_count)
        input_count = (
            self.continuous_count + self.binary_count + self.missing_count
        )
        layers: list[nn.Module] = []
        current = input_count
        for hidden in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(current, int(hidden)),
                    nn.LayerNorm(int(hidden)),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            current = int(hidden)
        layers.append(nn.Linear(current, 1))
        self.network = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        continuous: torch.Tensor,
        binary: torch.Tensor,
        missing: torch.Tensor,
    ) -> torch.Tensor:
        if continuous.shape[-1] != self.continuous_count:
            raise ValueError("continuous input dimension mismatch")
        if binary.shape[-1] != self.binary_count:
            raise ValueError("binary input dimension mismatch")
        if missing.shape[-1] != self.missing_count:
            raise ValueError("missing input dimension mismatch")
        values = torch.cat([continuous, binary, missing], dim=-1)
        return self.network(values).squeeze(-1)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
