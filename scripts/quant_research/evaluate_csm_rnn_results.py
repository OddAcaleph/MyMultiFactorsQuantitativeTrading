#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_csm_mlp_corrected_run import (
    actual_return_decile_diagnostics,
    daily_cosine_diagnostics,
)
from csm_mlp.metrics import evaluate_predictions
from csm_mlp.runner import sha256_file, write_json


MODELS = ("lstm", "gru")
SEEDS = (42, 1042, 10042)
FOLDS = (2022, 2023, 2024, 2025)
KEYS = ["datetime", "instrument"]
INVARIANTS = [
    "datetime",
    "instrument",
    "end_5d_date",
    "legacy_label_rank_5d",
    "legacy_label_5d",
    "exec_ret_rank_5d",
    "exec_ret_5d",
    "source_year",
    "y",
    "y_valid",
    "test_year",
    "sequence_length",
]


def save_metrics(frame: pd.DataFrame, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    metrics = evaluate_predictions(frame)
    frame.to_parquet(
        output / "predictions_all.parquet", index=False, compression="zstd"
    )
    metrics.daily.to_csv(output / "daily_metrics.csv", index=False)
    metrics.deciles.to_csv(output / "decile_metrics.csv", index=False)
    write_json(output / "metrics.json", metrics.summary)
    yearly = []
    for year, current in frame.groupby("test_year", sort=True):
        yearly.append(
            {"test_year": int(year), **evaluate_predictions(current).summary}
        )
    pd.DataFrame(yearly).to_csv(output / "yearly_metrics.csv", index=False)
    return metrics.summary


def load_seed(
    training_root: Path, model: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = []
    training_rows = []
    for fold in FOLDS:
        root = training_root / model / f"seed={seed}" / f"fold={fold}"
        if not (root / "_SUCCESS.json").exists():
            raise ValueError(f"incomplete shard: {root}")
        frame = pd.read_parquet(root / "final" / "predictions.parquet")
        if len(frame) != int(json.loads((root / "metrics.json").read_text())["rows"]):
            raise ValueError(f"prediction row mismatch: {root}")
        predictions.append(frame)
        metadata = json.loads((root / "metadata.json").read_text())
        curve = pd.read_csv(root / "training" / "training_curve.csv")
        training_rows.append(
            {
                "model": model,
                "seed": seed,
                "test_year": fold,
                "best_epoch": metadata["best_epoch"],
                "epochs_run": len(curve),
                "validation_legacy_rank_ic": metadata[
                    "best_validation_metrics"
                ]["legacy_rank_ic_mean"],
                "validation_exec_rank_ic": metadata[
                    "best_validation_metrics"
                ]["exec_rank_ic_mean"],
                "validation_smooth_l1": metadata[
                    "best_validation_metrics"
                ]["smooth_l1"],
                "test_legacy_rank_ic": metadata["test_metrics"][
                    "legacy_rank_ic_mean"
                ],
                "test_exec_rank_ic": metadata["test_metrics"][
                    "exec_rank_ic_mean"
                ],
                "train_seconds": float(curve["train_seconds"].sum()),
                "gpu_peak_memory_gib": float(
                    curve["gpu_peak_memory_gib"].max()
                ),
                "train_rows_per_second": float(
                    curve["train_rows_per_second"].mean()
                ),
                "parameter_count": metadata["model"]["parameter_count"],
            }
        )
    combined = pd.concat(predictions, ignore_index=True)
    if combined.duplicated(KEYS).any():
        raise ValueError(f"duplicate OOS keys model={model} seed={seed}")
    return combined, pd.DataFrame(training_rows)


def ensemble(
    seeds: dict[int, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = seeds[SEEDS[0]]
    result = reference[INVARIANTS].copy()
    prediction_columns = []
    for seed in SEEDS:
        frame = seeds[seed]
        if not frame[INVARIANTS].equals(reference[INVARIANTS]):
            raise ValueError(f"seed alignment mismatch: {seed}")
        column = f"pred_seed_{seed}"
        result[column] = frame["pred"].to_numpy(dtype=np.float32)
        prediction_columns.append(column)
    result["pred"] = result[prediction_columns].mean(axis=1).astype(np.float32)
    correlations = []
    for left, right in itertools.combinations(prediction_columns, 2):
        daily = result.groupby("datetime")[[left, right]].corr(method="spearman")
        values = (
            daily.loc[(slice(None), left), right]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        correlations.append(
            {
                "left": left,
                "right": right,
                "global_pearson": result[left].corr(result[right]),
                "global_spearman": result[left].corr(
                    result[right], method="spearman"
                ),
                "daily_spearman_mean": values.mean(),
                "daily_spearman_std": values.std(ddof=0),
            }
        )
    return result, pd.DataFrame(correlations)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists():
        if not args.force:
            raise FileExistsError(args.output_root)
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True)
    summary_rows = []
    training_parts = []
    for model in MODELS:
        seed_frames = {}
        seed_metric_rows = []
        for seed in SEEDS:
            frame, training = load_seed(args.training_root, model, seed)
            training_parts.append(training)
            seed_frames[seed] = frame
            metrics = save_metrics(
                frame, args.output_root / model / f"seed={seed}"
            )
            seed_metric_rows.append({"seed": seed, **metrics})
        seed_metrics = pd.DataFrame(seed_metric_rows)
        ensemble_frame, correlations = ensemble(seed_frames)
        ensemble_root = args.output_root / model / "ensemble"
        ensemble_metrics = save_metrics(ensemble_frame, ensemble_root)
        seed_metrics.to_csv(ensemble_root / "seed_metrics.csv", index=False)
        correlations.to_csv(
            ensemble_root / "prediction_correlation.csv", index=False
        )
        (
            ensemble_frame.set_index(KEYS)[["pred"]]
            .sort_index()
            .to_parquet(
                ensemble_root / "pure_predictions.parquet",
                compression="zstd",
            )
        )
        (
            cosine,
            distance_summary,
            similarity_summary,
            distance_yearly,
            similarity_yearly,
        ) = daily_cosine_diagnostics(ensemble_frame)
        cosine.to_csv(ensemble_root / "daily_cosine.csv", index=False)
        write_json(
            ensemble_root / "cosine_summary.json",
            {
                "distance": distance_summary,
                "similarity": similarity_summary,
            },
        )
        distance_yearly.to_csv(
            ensemble_root / "cosine_distance_yearly.csv", index=False
        )
        similarity_yearly.to_csv(
            ensemble_root / "cosine_similarity_yearly.csv", index=False
        )
        actual_return_daily, actual_return_deciles = (
            actual_return_decile_diagnostics(ensemble_frame)
        )
        actual_return_daily.to_csv(
            ensemble_root / "actual_return_decile_daily_metrics.csv",
            index=False,
        )
        actual_return_deciles.to_csv(
            ensemble_root / "actual_return_decile_metrics.csv",
            index=False,
        )
        write_json(
            ensemble_root / "_SUCCESS.json",
            {
                "status": "PASS",
                "prediction_hash": sha256_file(
                    ensemble_root / "predictions_all.parquet"
                ),
                "pure_prediction_hash": sha256_file(
                    ensemble_root / "pure_predictions.parquet"
                ),
                "metrics_hash": sha256_file(ensemble_root / "metrics.json"),
            },
        )
        summary_rows.append({"model": model, **ensemble_metrics})
    training = pd.concat(training_parts, ignore_index=True)
    training.to_csv(args.output_root / "training_diagnostics.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_root / "model_summary.csv", index=False)
    write_json(
        args.output_root / "_SUCCESS.json",
        {
            "status": "PASS",
            "models": list(MODELS),
            "seeds": list(SEEDS),
            "folds": list(FOLDS),
            "model_summary_hash": sha256_file(
                args.output_root / "model_summary.csv"
            ),
        },
    )
    print(summary.to_json(orient="records"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
