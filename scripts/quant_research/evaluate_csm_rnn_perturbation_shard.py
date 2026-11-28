#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from csm_mlp.metrics import evaluate_predictions
from csm_mlp.runner import sha256_file, write_json
from csm_rnn.config import RNNExperimentConfig
from csm_rnn.data import RNNDataModule
from csm_rnn.trainer import RNNTrainer


PERTURBATIONS = ("current_only", "shuffle_history", "mask_earliest_10")
KEYS = ["datetime", "instrument"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(
    training_shard: Path,
    dataset_root: Path,
    sequence_index_root: Path,
    output_root: Path,
) -> RNNExperimentConfig:
    payload = json.loads((training_shard / "config.json").read_text())
    payload.update(
        {
            "dataset_root": dataset_root,
            "sequence_index_root": sequence_index_root,
            "output_root": output_root,
        }
    )
    return RNNExperimentConfig(**payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--sequence-index-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model-type", required=True, choices=("lstm", "gru"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--fold-year", required=True, type=int)
    parser.add_argument(
        "--perturbation", required=True, choices=PERTURBATIONS
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    training_shard = (
        args.training_root
        / args.model_type
        / f"seed={args.seed}"
        / f"fold={args.fold_year}"
    )
    if not (training_shard / "_SUCCESS.json").exists():
        raise ValueError(f"incomplete training shard: {training_shard}")
    output = (
        args.output_root
        / args.model_type
        / args.perturbation
        / f"seed={args.seed}"
        / f"fold={args.fold_year}"
    )
    if (output / "_SUCCESS.json").exists():
        if args.resume:
            print(json.dumps({"status": "skipped_complete", "output": str(output)}))
            return 0
        raise FileExistsError(output)
    if output.exists():
        if not args.resume:
            raise FileExistsError(output)
        shutil.rmtree(output)
        output.mkdir(parents=True)
    else:
        output.mkdir(parents=True)

    config = load_config(
        training_shard,
        args.dataset_root,
        args.sequence_index_root,
        args.output_root,
    )
    data = RNNDataModule(
        config.dataset_root,
        config.sequence_index_root,
        args.fold_year,
        config.mode,
        config.sequence_length,
    )
    trainer = RNNTrainer(config, data.test().feature_view.input_count)
    model = trainer.new_model(args.seed + args.fold_year)
    checkpoint = torch.load(
        training_shard / "final" / "model.pt",
        map_location=trainer.device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    predictions = trainer.predict(
        model, data.test(), perturbation=args.perturbation
    )
    predictions["test_year"] = int(args.fold_year)

    reference = torch.load(
        training_shard / "final" / "model.pt",
        map_location="cpu",
        weights_only=False,
    )
    if checkpoint["state_hash"] != reference["state_hash"]:
        raise ValueError("checkpoint state hash changed while evaluating")
    original = pd.read_parquet(
        training_shard / "final" / "predictions.parquet",
        columns=KEYS,
    )
    if not predictions[KEYS].equals(original[KEYS]):
        raise ValueError("perturbation prediction row order differs from baseline")
    if not np.isfinite(predictions["pred"]).all():
        raise ValueError("perturbation prediction contains non-finite values")

    prediction_path = output / "predictions.parquet"
    predictions.to_parquet(prediction_path, index=False, compression="zstd")
    metrics = evaluate_predictions(predictions)
    metrics.daily.to_csv(output / "daily_metrics.csv", index=False)
    write_json(output / "metrics.json", metrics.summary)
    metadata = {
        "created_at": utc_now(),
        "model_type": args.model_type,
        "seed": args.seed,
        "test_year": args.fold_year,
        "perturbation": args.perturbation,
        "training_shard": str(training_shard),
        "training_success_hash": sha256_file(
            training_shard / "_SUCCESS.json"
        ),
        "checkpoint_hash": sha256_file(training_shard / "final" / "model.pt"),
        "rows": len(predictions),
        "metrics": metrics.summary,
    }
    write_json(output / "metadata.json", metadata)
    write_json(
        output / "_SUCCESS.json",
        {
            "status": "PASS",
            "prediction_hash": sha256_file(prediction_path),
            "metrics_hash": sha256_file(output / "metrics.json"),
            "metadata_hash": sha256_file(output / "metadata.json"),
        },
    )
    print(json.dumps(metadata, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
