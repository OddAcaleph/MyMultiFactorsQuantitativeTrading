from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from csm_mlp.config import canonical_hash


@dataclass(frozen=True)
class RNNExperimentConfig:
    dataset_root: Path
    sequence_index_root: Path
    output_root: Path
    model_type: str
    mode: str = "recommended"
    sequence_length: int = 20
    seed: int = 42
    hidden_size: int | None = None
    head_size: int = 128
    dropout: float = 0.10
    max_epochs: int = 50
    min_epochs: int = 5
    patience: int = 8
    min_ic_improvement: float = 1e-4
    dates_per_batch: int = 16
    train_rows_per_date: int = 500
    micro_rows: int = 256
    predict_batch_size: int = 1024
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    adam_epsilon: float = 1e-8
    gradient_clip: float = 1.0
    warmup_ratio: float = 0.05
    precision: str = "bf16"
    target: str = "legacy_label_rank_5d"
    loss: str = "date_balanced_mse"
    device: str = "cuda"

    def __post_init__(self) -> None:
        model_type = self.model_type.lower()
        if model_type not in {"lstm", "gru"}:
            raise ValueError(f"unsupported model type: {self.model_type}")
        object.__setattr__(self, "model_type", model_type)
        expected_hidden = 152 if model_type == "lstm" else 192
        if self.hidden_size is None:
            object.__setattr__(self, "hidden_size", expected_hidden)
        elif self.hidden_size != expected_hidden:
            raise ValueError(
                f"{model_type} hidden size is frozen at {expected_hidden}"
            )
        if self.mode != "recommended":
            raise ValueError("CSM-V3 only supports the recommended 564D view")
        if self.sequence_length != 20:
            raise ValueError("CSM-V3 sequence length is frozen at 20")
        if self.device != "cuda":
            raise ValueError("CSM-V3 training requires CUDA")
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError(f"unsupported precision: {self.precision}")
        if self.max_epochs < 1 or self.min_epochs < 1:
            raise ValueError("epochs must be positive")
        if self.min_epochs > self.max_epochs:
            raise ValueError("min_epochs exceeds max_epochs")
        if min(
            self.dates_per_batch,
            self.train_rows_per_date,
            self.micro_rows,
            self.predict_batch_size,
        ) < 1:
            raise ValueError("batch parameters must be positive")

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("dataset_root", "sequence_index_root", "output_root"):
            payload[key] = str(payload[key])
        return payload

    @property
    def config_hash(self) -> str:
        return canonical_hash(self.to_payload())
