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

from csm_mlp.data import DateBalancedBatchSampler
from csm_mlp.metrics import MetricBundle, evaluate_predictions
from csm_mlp.trainer import atomic_torch_save, hashlib_state_dict, make_scheduler

from .config import RNNExperimentConfig
from .data import RNNDataBatcher, RNNFoldTensorStore
from .model import RecurrentRegressor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainingResult:
    model: RecurrentRegressor
    best_epoch: int
    best_metrics: dict[str, float | int]
    curve: pd.DataFrame


class RNNTrainer:
    def __init__(self, config: RNNExperimentConfig, input_size: int) -> None:
        self.config = config
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; refusing silent CPU fallback")
        self.device = torch.device("cuda")
        self.input_size = int(input_size)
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

    def new_model(self, seed: int) -> RecurrentRegressor:
        seed_everything(seed)
        model = RecurrentRegressor(
            input_size=self.input_size,
            model_type=self.config.model_type,
            hidden_size=int(self.config.hidden_size),
            head_size=self.config.head_size,
            dropout=self.config.dropout,
        )
        expected = 456_513 if self.config.model_type == "lstm" else 461_697
        if model.parameter_count != expected:
            raise ValueError(
                f"parameter count mismatch: {model.parameter_count} != {expected}"
            )
        return model.to(self.device)

    def _autocast(self):
        if self.config.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _optimizer(self, model: nn.Module) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.adam_epsilon,
        )

    def train_epoch(
        self,
        model: RecurrentRegressor,
        store: RNNFoldTensorStore,
        sampler: DateBalancedBatchSampler,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        epoch: int,
    ) -> dict[str, float | int]:
        model.train()
        torch.cuda.reset_peak_memory_stats(self.device)
        batcher = RNNDataBatcher(self.device)
        started = time.perf_counter()
        loss_total = 0.0
        dates_total = 0
        rows_total = 0
        gradient_norm_total = 0.0
        steps = 0
        microbatches = 0
        for plan in sampler.plans(epoch):
            optimizer.zero_grad(set_to_none=True)
            plan_loss = 0.0
            for cpu_batch, date_valid_total, date_count in (
                store.iter_date_microbatches(plan, self.config.micro_rows)
            ):
                batch = batcher.load(cpu_batch)
                with self._autocast():
                    prediction = model(batch.values, batch.lengths)
                    valid = batch.target_valid
                    error = (
                        prediction[valid].float() - batch.target[valid].float()
                    )
                    loss = (error * error).sum() / (
                        date_valid_total * date_count
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite training loss epoch={epoch}"
                    )
                loss.backward()
                plan_loss += float(loss.detach().cpu())
                rows_total += batch.rows
                microbatches += 1
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.config.gradient_clip
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError(f"non-finite gradient epoch={epoch}")
            optimizer.step()
            scheduler.step()
            date_count = len(plan.date_slices)
            loss_total += plan_loss * date_count
            dates_total += date_count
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
            "microbatches": microbatches,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "gradient_norm_mean": gradient_norm_total / max(1, steps),
            "train_seconds": elapsed,
            "train_rows_per_second": rows_total / max(elapsed, 1e-9),
            "gpu_peak_memory_gib": torch.cuda.max_memory_allocated(self.device)
            / (1024**3),
        }

    def predict(
        self,
        model: RecurrentRegressor,
        store: RNNFoldTensorStore,
        perturbation: str = "none",
    ) -> pd.DataFrame:
        model.eval()
        batcher = RNNDataBatcher(self.device)
        frames = []
        generator = torch.Generator(device="cpu").manual_seed(20261128)
        with torch.inference_mode():
            for cpu_batch, index in store.iter_prediction_chunks(
                self.config.predict_batch_size
            ):
                if perturbation == "current_only":
                    for row, length in enumerate(cpu_batch.lengths):
                        cpu_batch.values[row, 0] = cpu_batch.values[
                            row, int(length) - 1
                        ]
                    cpu_batch.lengths[:] = 1
                elif perturbation == "shuffle_history":
                    for row, length in enumerate(cpu_batch.lengths):
                        length_i = int(length)
                        if length_i > 2:
                            order = torch.randperm(
                                length_i - 1, generator=generator
                            ).numpy()
                            cpu_batch.values[row, : length_i - 1] = (
                                cpu_batch.values[row, order].copy()
                            )
                elif perturbation == "mask_earliest_10":
                    for row, length in enumerate(cpu_batch.lengths):
                        remove = min(10, max(0, int(length) - 1))
                        if remove:
                            remain = int(length) - remove
                            cpu_batch.values[row, :remain] = cpu_batch.values[
                                row, remove : int(length)
                            ]
                            cpu_batch.values[row, remain : int(length)] = 0
                            cpu_batch.lengths[row] = remain
                elif perturbation != "none":
                    raise ValueError(f"unsupported perturbation: {perturbation}")
                batch = batcher.load(cpu_batch)
                with self._autocast():
                    prediction = model(batch.values, batch.lengths)
                current = index.copy()
                current["pred"] = (
                    prediction.float().cpu().numpy().astype(np.float32)
                )
                current["y"] = cpu_batch.target
                current["y_valid"] = cpu_batch.target_valid
                current["sequence_length"] = cpu_batch.lengths
                frames.append(current)
        result = pd.concat(frames, ignore_index=True)
        if len(result) != store.rows:
            raise ValueError("prediction row count mismatch")
        if not np.isfinite(result["pred"]).all():
            raise ValueError("prediction contains non-finite values")
        return result

    def evaluate(
        self, model: RecurrentRegressor, store: RNNFoldTensorStore
    ) -> tuple[pd.DataFrame, MetricBundle]:
        predictions = self.predict(model, store)
        return predictions, evaluate_predictions(predictions)

    def fit(
        self,
        train_store: RNNFoldTensorStore,
        validation_store: RNNFoldTensorStore,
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
        best_state = None
        best_epoch = 0
        best_ic = -float("inf")
        best_secondary = float("inf")
        best_metrics: dict[str, float | int] = {}
        stale = 0
        curve_rows = []
        for epoch in range(self.config.max_epochs):
            train_metrics = self.train_epoch(
                model, train_store, sampler, optimizer, scheduler, epoch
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
                    {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    }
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
            raise RuntimeError("training did not produce a valid checkpoint")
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
