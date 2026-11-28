from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import MLPExperimentConfig, canonical_hash
from .data import MLPDataModule
from .trainer import MLPTrainer, hashlib_state_dict


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(
            sanitize_json(payload),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    temporary.replace(path)


def sanitize_json(value):
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def code_hash(package_root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(package_root.glob("*.py"))
    if not paths:
        raise ValueError(f"no training code found: {package_root}")
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass
class FoldRunResult:
    test_year: int
    status: str
    output_path: Path
    metrics: dict[str, Any]
    resumed: bool = False


class MLPFoldRunner:
    def __init__(self, config: MLPExperimentConfig):
        self.config = config
        self.dataset_root = config.dataset_root
        self.package_root = Path(__file__).resolve().parent

    def _signature(self, test_year: int) -> dict[str, Any]:
        dataset_manifest_path = self.dataset_root / "dataset_manifest.json"
        fold_manifest_path = (
            self.dataset_root / "folds" / f"fold={test_year}" / "manifest.json"
        )
        dataset = json.loads(dataset_manifest_path.read_text())
        fold = json.loads(fold_manifest_path.read_text())
        view = fold["mode_views"][self.config.mode]
        payload = {
            "schema_version": 2,
            "experiment": "CSM-MLP-V1",
            "training_protocol": (
                "six_year_train_one_year_validation_direct_best_"
                "checkpoint_test"
            ),
            "seed": self.config.seed,
            "test_year": int(test_year),
            "config": self.config.to_payload(),
            "config_hash": self.config.config_hash,
            "dataset_version": dataset["dataset_version"],
            "dataset_manifest_hash": sha256_file(dataset_manifest_path),
            "fold_manifest_hash": sha256_file(fold_manifest_path),
            "transform_policy_hash": fold["transform_policy_hash"],
            "mode": self.config.mode,
            "output_feature_hash": view["output_feature_hash"],
            "input_count": view["model_input_count"],
            "target": self.config.target,
            "loss": self.config.loss,
            "code_hash": code_hash(self.package_root),
        }
        payload["signature_hash"] = canonical_hash(payload)
        return payload

    def _completed(
        self, output_path: Path, signature: dict[str, Any]
    ) -> bool:
        success = output_path / "_SUCCESS.json"
        metadata = output_path / "metadata.json"
        if not success.exists() or not metadata.exists():
            return False
        stored = json.loads(metadata.read_text())
        return stored.get("signature") == signature

    def run(self, test_year: int, resume: bool = False) -> FoldRunResult:
        final_path = (
            self.config.output_root
            / f"seed={self.config.seed}"
            / f"fold={test_year}"
        )
        signature = self._signature(test_year)
        if final_path.exists():
            if resume and self._completed(final_path, signature):
                metrics = json.loads((final_path / "metrics.json").read_text())
                return FoldRunResult(
                    test_year,
                    "complete",
                    final_path,
                    metrics,
                    resumed=True,
                )
            raise FileExistsError(
                f"refuse to overwrite existing fold output: {final_path}"
            )
        staging = final_path.parent / f".fold={test_year}.partial"
        if staging.exists():
            if not resume:
                raise FileExistsError(f"stale fold staging exists: {staging}")
            stored_signature = staging / "run_signature.json"
            if not stored_signature.exists() or json.loads(
                stored_signature.read_text()
            ) != signature:
                raise ValueError(f"stale staging signature mismatch: {staging}")
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        write_json(staging / "run_signature.json", signature)
        write_json(staging / "config.json", self.config.to_payload())

        data = MLPDataModule(
            self.dataset_root, test_year, self.config.mode
        )
        train_store = data.tuning_train()
        cache_report = data.cache_all_in_memory()
        write_json(staging / "cache_manifest.json", cache_report)
        view = train_store.feature_view
        if view.input_count != 564 and self.config.mode == "recommended":
            raise ValueError(f"recommended input count is {view.input_count}")
        trainer = MLPTrainer(
            self.config,
            len(view.continuous_features),
            len(view.binary_features),
            len(view.missing_features),
        )

        tuning = trainer.fit_tuning(
            train_store,
            data.validation(),
            staging / "tuning",
            seed=self.config.seed + test_year,
        )
        validation_predictions, validation_metrics = trainer.evaluate(
            tuning.model, data.validation()
        )
        validation_predictions.to_parquet(
            staging / "tuning" / "validation_predictions.parquet",
            index=False,
            compression="zstd",
        )
        validation_metrics.daily.to_csv(
            staging / "tuning" / "validation_daily_metrics.csv", index=False
        )
        validation_metrics.deciles.to_csv(
            staging / "tuning" / "validation_decile_metrics.csv", index=False
        )
        write_json(
            staging / "tuning" / "validation_metrics.json",
            validation_metrics.summary,
        )
        best_epoch = int(tuning.best_epoch)
        best_validation_metrics = dict(tuning.best_metrics)
        tuning_state_hash = hashlib_state_dict(tuning.model.state_dict())
        (staging / "final").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            staging / "tuning" / "best_checkpoint.pt",
            staging / "final" / "model.pt",
        )
        test_predictions, test_metrics = trainer.evaluate(
            tuning.model, data.test()
        )
        test_predictions.to_parquet(
            staging / "final" / "predictions.parquet",
            index=False,
            compression="zstd",
        )
        test_metrics.daily.to_csv(
            staging / "final" / "daily_metrics.csv", index=False
        )
        test_metrics.deciles.to_csv(
            staging / "final" / "decile_metrics.csv", index=False
        )
        write_json(staging / "metrics.json", test_metrics.summary)
        test_model_state_hash = hashlib_state_dict(
            tuning.model.state_dict()
        )
        if test_model_state_hash != tuning_state_hash:
            raise RuntimeError("test model differs from validation best checkpoint")
        checkpoint_file_hash = sha256_file(
            staging / "tuning" / "best_checkpoint.pt"
        )
        if checkpoint_file_hash != sha256_file(
            staging / "final" / "model.pt"
        ):
            raise RuntimeError("copied test model differs from best checkpoint")
        metadata = {
            "created_at": utc_now(),
            "experiment": "CSM-MLP-V1",
            "status": "complete",
            "test_year": int(test_year),
            "seed": int(self.config.seed),
            "mode": self.config.mode,
            "target": self.config.target,
            "loss": self.config.loss,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_validation_metrics,
            "test_metrics": test_metrics.summary,
            "signature": signature,
            "feature_view": {
                "continuous_count": len(view.continuous_features),
                "binary_count": len(view.binary_features),
                "missing_count": len(view.missing_features),
                "input_count": view.input_count,
                "output_feature_hash": view.output_feature_hash,
            },
            "model": {
                "hidden_sizes": list(self.config.hidden_sizes),
                "dropout": self.config.dropout,
                "parameter_count": tuning.model.parameter_count,
                "selection": "validation_early_stopping",
                "checkpoint_reused_directly_for_test": True,
                "best_checkpoint_state_hash": tuning_state_hash,
                "test_model_state_hash": test_model_state_hash,
                "checkpoint_file_hash": checkpoint_file_hash,
            },
            "rows": {
                "train": data.train().rows,
                "validation": data.validation().rows,
                "test": data.test().rows,
            },
            "cache": cache_report,
            "artifacts": {
                "best_checkpoint": "tuning/best_checkpoint.pt",
                "test_model": "final/model.pt",
                "predictions": "final/predictions.parquet",
                "daily_metrics": "final/daily_metrics.csv",
                "decile_metrics": "final/decile_metrics.csv",
            },
        }
        write_json(staging / "metadata.json", metadata)
        write_json(
            staging / "_SUCCESS.json",
            {
                "test_year": int(test_year),
                "seed": int(self.config.seed),
                "signature_hash": signature["signature_hash"],
                "metadata_hash": sha256_file(staging / "metadata.json"),
                "metrics_hash": sha256_file(staging / "metrics.json"),
                "prediction_hash": sha256_file(
                    staging / "final" / "predictions.parquet"
                ),
                "model_hash": sha256_file(
                    staging / "final" / "model.pt"
                ),
                "completed_at": utc_now(),
            },
        )
        staging.replace(final_path)
        return FoldRunResult(
            test_year=test_year,
            status="complete",
            output_path=final_path,
            metrics=test_metrics.summary,
        )
