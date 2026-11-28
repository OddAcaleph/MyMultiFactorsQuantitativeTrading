#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from csm_mlp.metrics import evaluate_predictions
from csm_mlp.runner import sha256_file, write_json


SEEDS = (42, 1042, 10042)
FOLDS = (2022, 2023, 2024, 2025)
PERTURBATIONS = ("current_only", "shuffle_history", "mask_earliest_10")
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
BASELINE_INVARIANTS = [
    column for column in INVARIANTS if column != "sequence_length"
]


def load_seed(
    shard_root: Path, model_type: str, perturbation: str, seed: int
) -> pd.DataFrame:
    parts = []
    for fold in FOLDS:
        root = (
            shard_root
            / model_type
            / perturbation
            / f"seed={seed}"
            / f"fold={fold}"
        )
        if not (root / "_SUCCESS.json").exists():
            raise ValueError(f"incomplete perturbation shard: {root}")
        parts.append(pd.read_parquet(root / "predictions.parquet"))
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(KEYS).any():
        raise ValueError(f"duplicate keys perturbation={perturbation} seed={seed}")
    return result


def ensemble(seed_frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    reference = seed_frames[SEEDS[0]]
    result = reference[INVARIANTS].copy()
    columns = []
    for seed in SEEDS:
        current = seed_frames[seed]
        if not current[INVARIANTS].equals(reference[INVARIANTS]):
            raise ValueError(f"seed alignment mismatch: {seed}")
        column = f"pred_seed_{seed}"
        result[column] = current["pred"].to_numpy(dtype=np.float32)
        columns.append(column)
    result["pred"] = result[columns].mean(axis=1).astype(np.float32)
    return result


def yearly_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, current in frame.groupby("test_year", sort=True):
        rows.append(
            {"test_year": int(year), **evaluate_predictions(current).summary}
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-root", required=True, type=Path)
    parser.add_argument("--evaluation-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model-type", required=True, choices=("lstm", "gru"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output_root.exists():
        if not args.force:
            raise FileExistsError(args.output_root)
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True)

    baseline = pd.read_parquet(
        args.evaluation_root
        / args.model_type
        / "ensemble"
        / "predictions_all.parquet"
    )
    baseline_metrics = evaluate_predictions(baseline).summary
    summary_rows = [
        {"perturbation": "none", **baseline_metrics}
    ]
    for perturbation in PERTURBATIONS:
        seeds = {
            seed: load_seed(
                args.shard_root, args.model_type, perturbation, seed
            )
            for seed in SEEDS
        }
        combined = ensemble(seeds)
        if not combined[BASELINE_INVARIANTS].equals(
            baseline[BASELINE_INVARIANTS]
        ):
            raise ValueError(
                f"baseline alignment mismatch: {perturbation}"
            )
        root = args.output_root / perturbation
        root.mkdir()
        combined.to_parquet(
            root / "predictions_all.parquet",
            index=False,
            compression="zstd",
        )
        metrics = evaluate_predictions(combined)
        metrics.daily.to_csv(root / "daily_metrics.csv", index=False)
        metrics.deciles.to_csv(root / "decile_metrics.csv", index=False)
        yearly_metrics(combined).to_csv(
            root / "yearly_metrics.csv", index=False
        )
        write_json(root / "metrics.json", metrics.summary)
        write_json(
            root / "_SUCCESS.json",
            {
                "status": "PASS",
                "prediction_hash": sha256_file(
                    root / "predictions_all.parquet"
                ),
                "metrics_hash": sha256_file(root / "metrics.json"),
            },
        )
        summary_rows.append({"perturbation": perturbation, **metrics.summary})

    summary = pd.DataFrame(summary_rows)
    for metric in ("legacy_rank_ic_mean", "exec_rank_ic_mean"):
        base = float(summary.loc[summary["perturbation"] == "none", metric].iloc[0])
        summary[f"{metric}_delta_vs_none"] = summary[metric] - base
        summary[f"{metric}_retention"] = summary[metric] / base
    summary.to_csv(args.output_root / "perturbation_summary.csv", index=False)
    write_json(
        args.output_root / "_SUCCESS.json",
        {
            "status": "PASS",
            "model_type": args.model_type,
            "summary_hash": sha256_file(
                args.output_root / "perturbation_summary.csv"
            ),
        },
    )
    print(summary.to_json(orient="records"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
