from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import MLPExperimentConfig
from .data import (
    DateBalancedBatchSampler,
    MLPDataBatcher,
    MLPFoldTensorStore,
)
from .metrics import MetricBundle, evaluate_predictions
from .model import MLPRegressor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    temporary.replace(path)


def date_balanced_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_valid: torch.Tensor,
    date_offsets: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for start, end in zip(date_offsets[:-1], date_offsets[1:]):
        start_i = int(start.item())
        end_i = int(end.item())
        valid = target_valid[start_i:end_i]
        if valid.any():
            error = (
                prediction[start_i:end_i][valid].float()
                - target[start_i:end_i][valid].float()
            )
            losses.append(torch.mean(error * error))
    if not losses:
        raise ValueError("batch contains no valid target dates")
    return torch.stack(losses).mean()


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(1e-6, float(step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@dataclass
class TrainingResult:
    model: MLPRegressor
    best_epoch: int
    best_metrics: dict[str, float | int]
    curve: pd.DataFrame
    initial_state_hash: str | None = None


class MLPTrainer:
    def __init__(
        self,
        config: MLPExperimentConfig,
        continuous_count: int,
        binary_count: int,
        missing_count: int,
    ) -> None:
        self.config = config
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required; refusing silent CPU fallback"
            )
        self.device = torch.device("cuda")
        self.continuous_count = int(continuous_count)
        self.binary_count = int(binary_count)
        self.missing_count = int(missing_count)
        torch.set_float32_matmul_precision("high")
        self._cuda_smoke()

    def _cuda_smoke(self) -> None:
        x = torch.randn((256, 256), device=self.device, requires_grad=True)
        loss = (x @ x).float().mean()
        loss.backward()
        torch.cuda.synchronize()
        if x.grad is None or not torch.isfinite(x.grad).all():
            raise RuntimeError("CUDA forward/backward smoke failed")
        del x, loss
        torch.cuda.empty_cache()

    def new_model(self, seed: int) -> MLPRegressor:
        seed_everything(seed)
        model = MLPRegressor(
            self.continuous_count,
            self.binary_count,
            self.missing_count,
            self.config.hidden_sizes,
            self.config.dropout,
        )
        return model.to(self.device)

    def _autocast(self):
        if self.config.precision == "bf16":
            return torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            )
        return nullcontext()

    def _optimizer(
        self, model: nn.Module
    ) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.adam_epsilon,
        )

    def train_epoch(
        self,
        model: MLPRegressor,
        store: MLPFoldTensorStore,
        sampler: DateBalancedBatchSampler,
        batcher: MLPDataBatcher,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        epoch: int,
    ) -> dict[str, float | int]:
        model.train()
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        loss_total = 0.0
        dates_total = 0
        rows_total = 0
        gradient_norm_total = 0.0
        steps = 0
        for plan in sampler.plans(epoch):
            batch = batcher.load(plan)
            optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                prediction = model(
                    batch.continuous,
                    batch.binary,
                    batch.missing,
                )
                loss = date_balanced_mse(
                    prediction,
                    batch.target,
                    batch.target_valid,
                    batch.date_offsets,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss epoch={epoch}")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.config.gradient_clip
            )
            optimizer.step()
            scheduler.step()
            date_count = len(plan.date_slices)
            loss_total += float(loss.detach().cpu()) * date_count
            dates_total += date_count
            rows_total += batch.rows
            gradient_norm_total += float(gradient_norm.detach().cpu())
            steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return {
            "epoch": int(epoch + 1),
            "train_loss": loss_total / max(1, dates_total),
            "train_dates": dates_total,
            "train_rows": rows_total,
            "optimizer_steps": steps,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_mean": gradient_norm_total / max(1, steps),
            "train_seconds": elapsed,
            "train_rows_per_second": rows_total / max(elapsed, 1e-9),
            "gpu_peak_memory_gib": torch.cuda.max_memory_allocated(
                self.device
            )
            / (1024**3),
        }

    def predict(
        self,
        model: MLPRegressor,
        store: MLPFoldTensorStore,
    ) -> pd.DataFrame:
        model.eval()
        batcher = MLPDataBatcher(store, self.device)
        frames = []
        with torch.inference_mode():
            for cpu_batch, index in store.iter_prediction_chunks(
                self.config.predict_batch_size
            ):
                batch = batcher.prediction_batch(cpu_batch)
                with self._autocast():
                    prediction = model(
                        batch.continuous,
                        batch.binary,
                        batch.missing,
                    )
                current = index.copy()
                current["pred"] = (
                    prediction.float().cpu().numpy().astype(np.float32)
                )
                current["y"] = cpu_batch.target
                current["y_valid"] = cpu_batch.target_valid
                frames.append(current)
        result = pd.concat(frames, ignore_index=True)
        if len(result) != store.rows:
            raise ValueError("prediction row count mismatch")
        if not np.isfinite(result["pred"]).all():
            raise ValueError("prediction contains non-finite values")
        return result

    def evaluate(
        self,
        model: MLPRegressor,
        store: MLPFoldTensorStore,
    ) -> tuple[pd.DataFrame, MetricBundle]:
        predictions = self.predict(model, store)
        return predictions, evaluate_predictions(predictions)

    def fit_tuning(
        self,
        train_store: MLPFoldTensorStore,
        validation_store: MLPFoldTensorStore,
        output_dir: Path,
        seed: int,
    ) -> TrainingResult:
        model = self.new_model(seed)
        optimizer = self._optimizer(model)
        sampler = DateBalancedBatchSampler(
            train_store,
            self.config.dates_per_batch,
            self.config.train_rows_per_date,
            seed,
        )
        scheduler = make_scheduler(
            optimizer,
            total_steps=self.config.max_epochs * len(sampler),
            warmup_ratio=self.config.warmup_ratio,
            min_lr_ratio=(
                self.config.min_learning_rate / self.config.learning_rate
            ),
        )
        batcher = MLPDataBatcher(train_store, self.device)
        best_state = None
        best_epoch = 0
        best_ic = -float("inf")
        best_secondary = float("inf")
        best_metrics: dict[str, float | int] = {}
        stale = 0
        curve_rows = []
        for epoch in range(self.config.max_epochs):
            train_metrics = self.train_epoch(
                model,
                train_store,
                sampler,
                batcher,
                optimizer,
                scheduler,
                epoch,
            )
            _, validation = self.evaluate(model, validation_store)
            current = {
                **train_metrics,
                **{
                    f"validation_{key}": value
                    for key, value in validation.summary.items()
                },
            }
            curve_rows.append(current)
            print(json.dumps(current, ensure_ascii=False), flush=True)
            ic = float(validation.summary["legacy_rank_ic_mean"])
            secondary = float(validation.summary["smooth_l1"])
            improved = math.isfinite(ic) and (
                ic > best_ic + self.config.min_ic_improvement
                or (
                    abs(ic - best_ic) <= self.config.min_ic_improvement
                    and secondary < best_secondary
                )
            )
            if improved:
                best_ic = ic
                best_secondary = secondary
                best_epoch = epoch + 1
                best_state = copy.deepcopy(
                    {key: value.detach().cpu() for key, value in model.state_dict().items()}
                )
                best_metrics = dict(validation.summary)
                stale = 0
            else:
                stale += 1
            if (
                epoch + 1 >= self.config.min_epochs
                and stale >= self.config.patience
            ):
                break
        if best_state is None:
            raise RuntimeError("tuning did not produce a valid checkpoint")
        model.load_state_dict(best_state)
        curve = pd.DataFrame(curve_rows)
        output_dir.mkdir(parents=True, exist_ok=True)
        curve.to_csv(output_dir / "training_curve.csv", index=False)
        atomic_torch_save(
            output_dir / "best_checkpoint.pt",
            {
                "state_dict": best_state,
                "state_hash": hashlib_state_dict(best_state),
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "config_hash": self.config.config_hash,
            },
        )
        return TrainingResult(model, best_epoch, best_metrics, curve)

    def fit_final(
        self,
        train_store: MLPFoldTensorStore,
        epochs: int,
        output_dir: Path,
        seed: int,
    ) -> TrainingResult:
        model = self.new_model(seed)
        initial_hash = hashlib_state_dict(model.state_dict())
        optimizer = self._optimizer(model)
        sampler = DateBalancedBatchSampler(
            train_store,
            self.config.dates_per_batch,
            self.config.train_rows_per_date,
            seed,
        )
        scheduler = make_scheduler(
            optimizer,
            total_steps=max(1, epochs * len(sampler)),
            warmup_ratio=self.config.warmup_ratio,
            min_lr_ratio=(
                self.config.min_learning_rate / self.config.learning_rate
            ),
        )
        batcher = MLPDataBatcher(train_store, self.device)
        curve_rows = []
        for epoch in range(max(1, epochs)):
            metrics = self.train_epoch(
                model,
                train_store,
                sampler,
                batcher,
                optimizer,
                scheduler,
                epoch,
            )
            curve_rows.append(metrics)
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
        curve = pd.DataFrame(curve_rows)
        output_dir.mkdir(parents=True, exist_ok=True)
        curve.to_csv(output_dir / "training_curve.csv", index=False)
        final_hash = hashlib_state_dict(model.state_dict())
        atomic_torch_save(
            output_dir / "model.pt",
            {
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "epochs": int(max(1, epochs)),
                "initial_state_hash": initial_hash,
                "final_state_hash": final_hash,
                "config_hash": self.config.config_hash,
            },
        )
        return TrainingResult(
            model=model,
            best_epoch=int(max(1, epochs)),
            best_metrics={},
            curve=curve,
            initial_state_hash=initial_hash,
        )


def hashlib_state_dict(state: dict[str, torch.Tensor]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        values = state[key].detach().cpu().contiguous().numpy()
        digest.update(values.tobytes())
    return digest.hexdigest()
