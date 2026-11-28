from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from csm_mlp.config import canonical_hash
from csm_mlp.runner import code_hash, sha256_file, write_json
from csm_mlp.trainer import hashlib_state_dict

from .config import RNNExperimentConfig
from .data import RNNDataModule
from .trainer import RNNTrainer


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_code_hash() -> str:
    digest_payload = {}
    for package in ("csm_mlp", "csm_rnn"):
        root = Path(__file__).resolve().parents[1] / package
        digest_payload[package] = code_hash(root)
    return canonical_hash(digest_payload)


@dataclass
class FoldRunResult:
    test_year: int
    status: str
    output_path: Path
    metrics: dict[str, Any]
    resumed: bool = False


class RNNFoldRunner:
    def __init__(self, config: RNNExperimentConfig):
        self.config = config

    def _signature(self, test_year: int) -> dict[str, Any]:
        dataset_manifest_path = self.config.dataset_root / "dataset_manifest.json"
        fold_manifest_path = (
            self.config.dataset_root
            / "folds"
            / f"fold={test_year}"
            / "manifest.json"
        )
        sequence_manifest_path = (
            self.config.sequence_index_root / "manifest.json"
        )
        dataset = json.loads(dataset_manifest_path.read_text())
        fold = json.loads(fold_manifest_path.read_text())
        view = fold["mode_views"][self.config.mode]
        payload = {
            "schema_version": 1,
            "experiment": f"CSM-V3-{self.config.model_type.upper()}",
            "training_protocol": (
                "six_year_train_one_year_validation_direct_best_checkpoint_test"
            ),
            "seed": self.config.seed,
            "test_year": int(test_year),
            "config": self.config.to_payload(),
            "config_hash": self.config.config_hash,
            "dataset_version": dataset["dataset_version"],
            "dataset_manifest_hash": sha256_file(dataset_manifest_path),
            "fold_manifest_hash": sha256_file(fold_manifest_path),
            "sequence_manifest_hash": sha256_file(sequence_manifest_path),
            "transform_policy_hash": fold["transform_policy_hash"],
            "output_feature_hash": view["output_feature_hash"],
            "input_count": view["model_input_count"],
            "target": self.config.target,
            "loss": self.config.loss,
            "code_hash": package_code_hash(),
        }
        payload["signature_hash"] = canonical_hash(payload)
        return payload

    def _completed(self, path: Path, signature: dict[str, Any]) -> bool:
        if not (path / "_SUCCESS.json").exists():
            return False
        return json.loads((path / "metadata.json").read_text()).get(
            "signature"
        ) == signature

    def run(self, test_year: int, resume: bool = False) -> FoldRunResult:
        final_path = (
            self.config.output_root
            / self.config.model_type
            / f"seed={self.config.seed}"
            / f"fold={test_year}"
        )
        signature = self._signature(test_year)
        if final_path.exists():
            if resume and self._completed(final_path, signature):
                return FoldRunResult(
                    test_year,
                    "complete",
                    final_path,
                    json.loads((final_path / "metrics.json").read_text()),
                    resumed=True,
                )
            raise FileExistsError(f"refuse to overwrite: {final_path}")
        staging = final_path.parent / f".fold={test_year}.partial"
        if staging.exists():
            if not resume:
                raise FileExistsError(f"stale staging exists: {staging}")
            stored = staging / "run_signature.json"
            if not stored.exists() or json.loads(stored.read_text()) != signature:
                raise ValueError(f"stale staging signature mismatch: {staging}")
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        write_json(staging / "run_signature.json", signature)
        write_json(staging / "config.json", self.config.to_payload())
        data = RNNDataModule(
            self.config.dataset_root,
            self.config.sequence_index_root,
            test_year,
            self.config.mode,
            self.config.sequence_length,
        )
        cache = data.cache_all_in_memory()
        write_json(staging / "cache_manifest.json", cache)
        train = data.train()
        if train.feature_view.input_count != 564:
            raise ValueError("recommended V1 feature view is not 564D")
        trainer = RNNTrainer(self.config, train.feature_view.input_count)
        trained = trainer.fit(
            train,
            data.validation(),
            staging / "training",
            self.config.seed + test_year,
        )
        validation_predictions, validation_metrics = trainer.evaluate(
            trained.model, data.validation()
        )
        validation_predictions.to_parquet(
            staging / "training" / "validation_predictions.parquet",
            index=False,
            compression="zstd",
        )
        validation_metrics.daily.to_csv(
            staging / "training" / "validation_daily_metrics.csv", index=False
        )
        write_json(
            staging / "training" / "validation_metrics.json",
            validation_metrics.summary,
        )
        (staging / "final").mkdir()
        shutil.copy2(
            staging / "training" / "best_checkpoint.pt",
            staging / "final" / "model.pt",
        )
        predictions, metrics = trainer.evaluate(trained.model, data.test())
        predictions["test_year"] = int(test_year)
        predictions.to_parquet(
            staging / "final" / "predictions.parquet",
            index=False,
            compression="zstd",
        )
        metrics.daily.to_csv(staging / "final" / "daily_metrics.csv", index=False)
        metrics.deciles.to_csv(
            staging / "final" / "decile_metrics.csv", index=False
        )
        write_json(staging / "metrics.json", metrics.summary)
        state_hash = hashlib_state_dict(trained.model.state_dict())
        checkpoint_hash = sha256_file(
            staging / "training" / "best_checkpoint.pt"
        )
        if checkpoint_hash != sha256_file(staging / "final" / "model.pt"):
            raise RuntimeError("copied checkpoint hash mismatch")
        metadata = {
            "created_at": utc_now(),
            "experiment": f"CSM-V3-{self.config.model_type.upper()}",
            "status": "complete",
            "test_year": int(test_year),
            "seed": self.config.seed,
            "best_epoch": trained.best_epoch,
            "best_validation_metrics": trained.best_metrics,
            "test_metrics": metrics.summary,
            "signature": signature,
            "model": {
                "type": self.config.model_type,
                "hidden_size": self.config.hidden_size,
                "head_size": self.config.head_size,
                "parameter_count": trained.model.parameter_count,
                "state_hash": state_hash,
                "checkpoint_file_hash": checkpoint_hash,
                "checkpoint_reused_directly_for_test": True,
            },
            "rows": {
                "train": data.train().rows,
                "validation": data.validation().rows,
                "test": data.test().rows,
            },
            "cache": cache,
        }
        write_json(staging / "metadata.json", metadata)
        write_json(
            staging / "_SUCCESS.json",
            {
                "status": "PASS",
                "signature_hash": signature["signature_hash"],
                "metadata_hash": sha256_file(staging / "metadata.json"),
                "metrics_hash": sha256_file(staging / "metrics.json"),
                "prediction_hash": sha256_file(
                    staging / "final" / "predictions.parquet"
                ),
                "model_hash": sha256_file(staging / "final" / "model.pt"),
                "completed_at": utc_now(),
            },
        )
        staging.replace(final_path)
        return FoldRunResult(test_year, "complete", final_path, metrics.summary)
