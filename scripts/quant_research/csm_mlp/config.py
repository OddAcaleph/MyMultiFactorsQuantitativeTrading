from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def canonical_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class MLPExperimentConfig:
    dataset_root: Path
    output_root: Path
    mode: str = "recommended"
    seed: int = 42
    hidden_sizes: tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.10
    max_epochs: int = 50
    min_epochs: int = 5
    patience: int = 8
    min_ic_improvement: float = 1e-4
    dates_per_batch: int = 16
    train_rows_per_date: int = 500
    predict_batch_size: int = 65536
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
        if self.mode not in {"recommended", "parity"}:
            raise ValueError(f"unsupported mode: {self.mode}")
        if self.device != "cuda":
            raise ValueError("CSM-MLP training requires CUDA")
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError(f"unsupported precision: {self.precision}")
        if self.max_epochs < 1 or self.min_epochs < 1:
            raise ValueError("epochs must be positive")
        if self.min_epochs > self.max_epochs:
            raise ValueError("min_epochs exceeds max_epochs")
        if self.dates_per_batch < 1 or self.train_rows_per_date < 1:
            raise ValueError("date batch parameters must be positive")

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dataset_root"] = str(self.dataset_root)
        payload["output_root"] = str(self.output_root)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        return payload

    @property
    def config_hash(self) -> str:
        return canonical_hash(self.to_payload())

    def with_output(self, output_root: Path) -> "MLPExperimentConfig":
        payload = self.to_payload()
        payload["dataset_root"] = Path(payload["dataset_root"])
        payload["output_root"] = output_root
        payload["hidden_sizes"] = tuple(payload["hidden_sizes"])
        return MLPExperimentConfig(**payload)
