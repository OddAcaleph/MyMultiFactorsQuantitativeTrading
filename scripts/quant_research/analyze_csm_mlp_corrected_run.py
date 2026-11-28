#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from csm_mlp.metrics import evaluate_predictions


SEEDS = (42, 1042, 10042)
FOLDS = (2022, 2023, 2024, 2025)
METRIC_COLUMNS = (
    "legacy_rank_ic",
    "exec_rank_ic",
    "legacy_pearson_ic",
    "exec_pearson_ic",
)
LABEL_COLUMNS = (
    "legacy_label_rank_5d",
    "exec_ret_rank_5d",
    "legacy_label_5d",
    "exec_ret_5d",
)
ACTUAL_RETURN_TARGETS = {
    "legacy": "legacy_label_5d",
    "executable": "exec_ret_5d",
}
INVARIANT_COLUMNS = (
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
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n"
    )


def longest_negative_streak(values: pd.Series) -> int:
    longest = 0
    current = 0
    for value in values.dropna().to_numpy(dtype=np.float64):
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def spearman_correlation(left: pd.Series, right: pd.Series) -> float:
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 2:
        return float("nan")
    left_rank = left[valid].rank(method="average")
    right_rank = right[valid].rank(method="average")
    return float(left_rank.corr(right_rank))


def distribution_row(
    model: str, metric: str, values: pd.Series
) -> dict[str, Any]:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    rolling = finite.rolling(60, min_periods=60).mean().dropna()
    quantiles = finite.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "model": model,
        "metric": metric,
        "count": len(finite),
        "mean": finite.mean(),
        "std_population": finite.std(ddof=0),
        "p05": quantiles.loc[0.05],
        "p25": quantiles.loc[0.25],
        "median": quantiles.loc[0.5],
        "p75": quantiles.loc[0.75],
        "p95": quantiles.loc[0.95],
        "minimum": finite.min(),
        "maximum": finite.max(),
        "win_rate": (finite > 0).mean(),
        "longest_negative_streak_days": longest_negative_streak(finite),
        "rolling_60d_min": rolling.min() if len(rolling) else np.nan,
        "rolling_60d_max": rolling.max() if len(rolling) else np.nan,
    }


def daily_cosine_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
]:
    required = {"datetime", "pred", "y", "y_valid"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"daily cosine missing columns: {missing}")
    rows = []
    for date, frame in predictions.groupby("datetime", sort=True):
        pred = frame["pred"].to_numpy(dtype=np.float64)
        actual = frame["y"].to_numpy(dtype=np.float64)
        valid = (
            frame["y_valid"].astype(bool).to_numpy()
            & np.isfinite(pred)
            & np.isfinite(actual)
        )
        pred = pred[valid]
        actual = actual[valid]
        pred_norm = float(np.linalg.norm(pred))
        actual_norm = float(np.linalg.norm(actual))
        dot_product = (
            float(np.dot(pred, actual)) if len(pred) else float("nan")
        )
        denominator = pred_norm * actual_norm
        if len(pred) < 2 or denominator < 1e-12:
            cosine_similarity = float("nan")
            cosine_distance = float("nan")
        else:
            cosine_similarity = float(
                np.clip(dot_product / denominator, -1.0, 1.0)
            )
            cosine_distance = 1.0 - cosine_similarity
        rows.append(
            {
                "datetime": pd.Timestamp(date),
                "test_year": pd.Timestamp(date).year,
                "rows": len(frame),
                "valid_rows": len(pred),
                "pred_norm": pred_norm,
                "actual_norm": actual_norm,
                "dot_product": dot_product,
                "cosine_similarity": cosine_similarity,
                "cosine_distance": cosine_distance,
                "zero_pred_norm": pred_norm < 1e-12,
                "zero_actual_norm": actual_norm < 1e-12,
            }
        )
    daily = pd.DataFrame(rows).sort_values("datetime")
    distance = daily["cosine_distance"].dropna()
    distance_rolling = daily["cosine_distance"].rolling(
        60, min_periods=60
    ).mean()
    distance_summary = {
        "metric": "daily_cross_sectional_cosine_distance",
        "prediction_vector": "raw ensemble pred",
        "actual_vector": "y = 2 * legacy_label_rank_5d - 1",
        "formula": "1 - dot(pred, y) / (norm(pred) * norm(y))",
        "additional_centering_or_ranking": False,
        "date_count": len(daily),
        "finite_date_count": len(distance),
        "mean": distance.mean(),
        "std_population": distance.std(ddof=0),
        "median": distance.median(),
        "p05": distance.quantile(0.05),
        "p95": distance.quantile(0.95),
        "minimum": distance.min(),
        "maximum": distance.max(),
        "rolling_60d_min": distance_rolling.min(),
        "rolling_60d_max": distance_rolling.max(),
        "zero_pred_norm_dates": int(daily["zero_pred_norm"].sum()),
        "zero_actual_norm_dates": int(daily["zero_actual_norm"].sum()),
    }
    similarity = daily["cosine_similarity"].dropna()
    similarity_rolling = daily["cosine_similarity"].rolling(
        60, min_periods=60
    ).mean()
    similarity_summary = {
        "metric": "daily_cross_sectional_cosine_similarity",
        "prediction_vector": "raw ensemble pred",
        "actual_vector": "y = 2 * legacy_label_rank_5d - 1",
        "formula": "dot(pred, y) / (norm(pred) * norm(y))",
        "additional_centering_or_ranking": False,
        "date_count": len(daily),
        "finite_date_count": len(similarity),
        "mean": similarity.mean(),
        "std_population": similarity.std(ddof=0),
        "median": similarity.median(),
        "p05": similarity.quantile(0.05),
        "p95": similarity.quantile(0.95),
        "minimum": similarity.min(),
        "maximum": similarity.max(),
        "rolling_60d_min": similarity_rolling.min(),
        "rolling_60d_max": similarity_rolling.max(),
        "zero_pred_norm_dates": int(daily["zero_pred_norm"].sum()),
        "zero_actual_norm_dates": int(daily["zero_actual_norm"].sum()),
    }
    distance_yearly_rows = []
    similarity_yearly_rows = []
    for year, frame in daily.groupby("test_year", sort=True):
        distance_values = frame["cosine_distance"].dropna()
        similarity_values = frame["cosine_similarity"].dropna()
        distance_yearly_rows.append(
            {
                "test_year": int(year),
                "date_count": len(frame),
                "finite_date_count": len(distance_values),
                "mean": distance_values.mean(),
                "std_population": distance_values.std(ddof=0),
                "median": distance_values.median(),
                "minimum": distance_values.min(),
                "maximum": distance_values.max(),
            }
        )
        similarity_yearly_rows.append(
            {
                "test_year": int(year),
                "date_count": len(frame),
                "finite_date_count": len(similarity_values),
                "mean": similarity_values.mean(),
                "std_population": similarity_values.std(ddof=0),
                "median": similarity_values.median(),
                "minimum": similarity_values.min(),
                "maximum": similarity_values.max(),
            }
        )
    return (
        daily,
        distance_summary,
        similarity_summary,
        pd.DataFrame(distance_yearly_rows),
        pd.DataFrame(similarity_yearly_rows),
    )


def load_seed_outputs(
    training_root: Path,
) -> tuple[
    dict[int, pd.DataFrame],
    dict[int, pd.DataFrame],
    dict[int, dict[str, Any]],
]:
    predictions: dict[int, pd.DataFrame] = {}
    daily: dict[int, pd.DataFrame] = {}
    metrics: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        combined = (
            training_root
            / f"baseline_seed{seed}"
            / f"seed={seed}"
            / "combined"
        )
        predictions[seed] = pd.read_parquet(
            combined / "predictions_all.parquet"
        )
        daily_frame = pd.read_csv(
            combined / "daily_metrics.csv", parse_dates=["datetime"]
        )
        daily_frame["test_year"] = daily_frame["datetime"].dt.year
        daily[seed] = daily_frame
        metrics[seed] = json.loads((combined / "metrics.json").read_text())
    return predictions, daily, metrics


def validate_ensemble(
    seed_predictions: dict[int, pd.DataFrame],
    ensemble: pd.DataFrame,
    ensemble_root: Path,
) -> dict[str, Any]:
    reference = seed_predictions[SEEDS[0]]
    if ensemble.duplicated(["datetime", "instrument"]).any():
        raise ValueError("ensemble contains duplicate prediction keys")
    for seed, frame in seed_predictions.items():
        if not frame[list(INVARIANT_COLUMNS)].equals(
            reference[list(INVARIANT_COLUMNS)]
        ):
            raise ValueError(f"seed={seed} invariants are not aligned")
    if not ensemble[list(INVARIANT_COLUMNS)].equals(
        reference[list(INVARIANT_COLUMNS)]
    ):
        raise ValueError("ensemble invariants differ from seed outputs")
    independent = np.column_stack(
        [
            seed_predictions[seed]["pred"].to_numpy(dtype=np.float64)
            for seed in SEEDS
        ]
    ).mean(axis=1)
    stored = ensemble["pred"].to_numpy(dtype=np.float64)
    maximum_error = float(np.max(np.abs(independent - stored)))
    if maximum_error > 1e-7:
        raise ValueError(f"ensemble raw-mean mismatch: {maximum_error}")
    recomputed = evaluate_predictions(ensemble)
    stored_metrics = json.loads((ensemble_root / "metrics.json").read_text())
    metric_errors = {}
    for key, value in recomputed.summary.items():
        left = float(value)
        right = float(stored_metrics[key])
        if math.isfinite(left) and math.isfinite(right):
            metric_errors[key] = abs(left - right)
    maximum_metric_error = max(metric_errors.values(), default=0.0)
    if maximum_metric_error > 1e-8:
        raise ValueError(
            f"ensemble metric recomputation mismatch: {maximum_metric_error}"
        )
    return {
        "status": "PASS",
        "rows": len(ensemble),
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "duplicate_keys": 0,
        "maximum_raw_mean_error": maximum_error,
        "maximum_metric_error": maximum_metric_error,
        "prediction_hash": sha256_file(
            ensemble_root / "predictions_all.parquet"
        ),
        "metrics_hash": sha256_file(ensemble_root / "metrics.json"),
        "checked_at": utc_now(),
    }


def training_diagnostics(
    training_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for seed in SEEDS:
        run_root = training_root / f"baseline_seed{seed}"
        validation = json.loads((run_root / "validation.json").read_text())
        if validation["status"] != "PASS":
            raise ValueError(f"seed={seed} validator did not pass")
        for fold in FOLDS:
            fold_root = run_root / f"seed={seed}" / f"fold={fold}"
            metadata = json.loads((fold_root / "metadata.json").read_text())
            curve = pd.read_csv(fold_root / "tuning" / "training_curve.csv")
            best_epoch = int(metadata["best_epoch"])
            best = curve.loc[curve["epoch"].eq(best_epoch)]
            if len(best) != 1:
                raise ValueError(f"missing best epoch seed={seed} fold={fold}")
            best = best.iloc[0]
            validation_metrics = metadata["best_validation_metrics"]
            test_metrics = metadata["test_metrics"]
            model = metadata["model"]
            direct_reuse = (
                model["checkpoint_reused_directly_for_test"]
                and model["best_checkpoint_state_hash"]
                == model["test_model_state_hash"]
            )
            if not direct_reuse:
                raise ValueError(
                    f"checkpoint reuse check failed seed={seed} fold={fold}"
                )
            training_seconds = float(curve["train_seconds"].sum())
            sampled_rows = int(curve["train_rows"].sum())
            rows.append(
                {
                    "seed": seed,
                    "test_year": fold,
                    "best_epoch": best_epoch,
                    "epochs_run": len(curve),
                    "early_stop_trigger_epoch": int(curve["epoch"].max()),
                    "validation_legacy_rank_ic": validation_metrics[
                        "legacy_rank_ic_mean"
                    ],
                    "test_legacy_rank_ic": test_metrics[
                        "legacy_rank_ic_mean"
                    ],
                    "legacy_temporal_gap_test_minus_validation": (
                        test_metrics["legacy_rank_ic_mean"]
                        - validation_metrics["legacy_rank_ic_mean"]
                    ),
                    "validation_exec_rank_ic": validation_metrics[
                        "exec_rank_ic_mean"
                    ],
                    "test_exec_rank_ic": test_metrics["exec_rank_ic_mean"],
                    "exec_temporal_gap_test_minus_validation": (
                        test_metrics["exec_rank_ic_mean"]
                        - validation_metrics["exec_rank_ic_mean"]
                    ),
                    "train_loss_epoch1": curve.iloc[0]["train_loss"],
                    "train_loss_best_epoch": best["train_loss"],
                    "train_loss_last_epoch": curve.iloc[-1]["train_loss"],
                    "training_seconds": training_seconds,
                    "sampled_rows": sampled_rows,
                    "effective_rows_per_second": (
                        sampled_rows / training_seconds
                        if training_seconds > 0
                        else np.nan
                    ),
                    "train_rows": metadata["rows"]["train"],
                    "validation_rows": metadata["rows"]["validation"],
                    "test_rows": metadata["rows"]["test"],
                    "cached_gib": metadata["cache"]["loaded_gib"],
                    "prediction_std": test_metrics["prediction_std"],
                    "checkpoint_reused_directly_for_test": direct_reuse,
                    "checkpoint_state_hash": model[
                        "best_checkpoint_state_hash"
                    ],
                    "checkpoint_file_hash": model["checkpoint_file_hash"],
                }
            )
    diagnostics = pd.DataFrame(rows).sort_values(["seed", "test_year"])
    efficiency_rows = []
    for seed, frame in diagnostics.groupby("seed", sort=True):
        efficiency_rows.append(
            {
                "seed": seed,
                "folds": len(frame),
                "best_epoch_mean": frame["best_epoch"].mean(),
                "best_epoch_median": frame["best_epoch"].median(),
                "best_epoch_min": frame["best_epoch"].min(),
                "best_epoch_max": frame["best_epoch"].max(),
                "epochs_total": frame["epochs_run"].sum(),
                "training_seconds_total": frame["training_seconds"].sum(),
                "sampled_rows_total": frame["sampled_rows"].sum(),
                "effective_rows_per_second": (
                    frame["sampled_rows"].sum()
                    / frame["training_seconds"].sum()
                ),
                "legacy_temporal_gap_mean": frame[
                    "legacy_temporal_gap_test_minus_validation"
                ].mean(),
                "legacy_temporal_gap_median": frame[
                    "legacy_temporal_gap_test_minus_validation"
                ].median(),
                "exec_temporal_gap_mean": frame[
                    "exec_temporal_gap_test_minus_validation"
                ].mean(),
                "folds_test_ic_below_validation": int(
                    (
                        frame[
                            "legacy_temporal_gap_test_minus_validation"
                        ]
                        < 0
                    ).sum()
                ),
                "direct_checkpoint_reuse_folds": int(
                    frame["checkpoint_reused_directly_for_test"].sum()
                ),
            }
        )
    return diagnostics, pd.DataFrame(efficiency_rows)


def ensemble_uplift(
    seed_daily: dict[int, pd.DataFrame],
    ensemble_daily: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for metric in ("legacy_rank_ic", "exec_rank_ic"):
        aligned = ensemble_daily[
            ["datetime", "test_year", metric]
        ].rename(columns={metric: "ensemble"})
        seed_columns = []
        for seed in SEEDS:
            column = f"seed_{seed}"
            seed_columns.append(column)
            aligned = aligned.merge(
                seed_daily[seed][["datetime", metric]].rename(
                    columns={metric: column}
                ),
                on="datetime",
                how="inner",
                validate="one_to_one",
            )
        for year in ("all", *FOLDS):
            current = (
                aligned
                if year == "all"
                else aligned[aligned["test_year"].eq(year)]
            )
            seeds = current[seed_columns]
            seed_mean = seeds.mean(axis=1)
            seed_best = seeds.max(axis=1)
            rows.append(
                {
                    "metric": metric,
                    "test_year": year,
                    "days": len(current),
                    "ensemble_mean": current["ensemble"].mean(),
                    "seed_mean": seed_mean.mean(),
                    "seed_best_daily_mean": seed_best.mean(),
                    "uplift_vs_seed_mean": (
                        current["ensemble"] - seed_mean
                    ).mean(),
                    "uplift_vs_best_seed": (
                        current["ensemble"] - seed_best
                    ).mean(),
                    "days_ensemble_above_seed_mean_rate": (
                        current["ensemble"] > seed_mean
                    ).mean(),
                    "days_ensemble_above_all_seeds_rate": (
                        current["ensemble"] > seed_best
                    ).mean(),
                }
            )
    return pd.DataFrame(rows)


def yearly_seed_diagnostics(
    training_root: Path,
    ensemble_predictions: pd.DataFrame,
    ensemble_daily: pd.DataFrame,
) -> pd.DataFrame:
    seed_yearly = {}
    for seed in SEEDS:
        path = (
            training_root
            / f"baseline_seed{seed}"
            / f"seed={seed}"
            / "combined"
            / "yearly_metrics.csv"
        )
        seed_yearly[seed] = pd.read_csv(path).set_index("test_year")
    ensemble_yearly = pd.read_csv(
        training_root
        / "ensemble_seed42_1042_10042"
        / "yearly_metrics.csv"
    ).set_index("test_year")
    rows = []
    for year in FOLDS:
        legacy = np.array(
            [
                seed_yearly[seed].loc[year, "legacy_rank_ic_mean"]
                for seed in SEEDS
            ]
        )
        executable = np.array(
            [
                seed_yearly[seed].loc[year, "exec_rank_ic_mean"]
                for seed in SEEDS
            ]
        )
        metrics = ensemble_yearly.loc[year]
        current_daily = ensemble_daily[
            ensemble_daily["test_year"].eq(year)
        ]
        current_predictions = ensemble_predictions[
            ensemble_predictions["test_year"].eq(year)
        ]
        rows.append(
            {
                "test_year": year,
                "legacy_seed_mean": legacy.mean(),
                "legacy_seed_std": legacy.std(ddof=0),
                "legacy_seed_min": legacy.min(),
                "legacy_seed_max": legacy.max(),
                "legacy_ensemble": metrics["legacy_rank_ic_mean"],
                "legacy_ensemble_uplift_vs_seed_mean": (
                    metrics["legacy_rank_ic_mean"] - legacy.mean()
                ),
                "legacy_ensemble_uplift_vs_best_seed": (
                    metrics["legacy_rank_ic_mean"] - legacy.max()
                ),
                "exec_seed_mean": executable.mean(),
                "exec_seed_std": executable.std(ddof=0),
                "exec_seed_min": executable.min(),
                "exec_seed_max": executable.max(),
                "exec_ensemble": metrics["exec_rank_ic_mean"],
                "exec_ensemble_uplift_vs_seed_mean": (
                    metrics["exec_rank_ic_mean"] - executable.mean()
                ),
                "exec_ensemble_uplift_vs_best_seed": (
                    metrics["exec_rank_ic_mean"] - executable.max()
                ),
                "ensemble_prediction_mean": current_predictions["pred"].mean(),
                "ensemble_prediction_std": current_predictions["pred"].std(
                    ddof=0
                ),
                "ensemble_legacy_ic_ir": metrics["legacy_rank_ic_ir"],
                "ensemble_exec_ic_ir": metrics["exec_rank_ic_ir"],
                "ensemble_legacy_win_rate": (
                    current_daily["legacy_rank_ic"] > 0
                ).mean(),
                "ensemble_exec_win_rate": (
                    current_daily["exec_rank_ic"] > 0
                ).mean(),
                "ensemble_legacy_return_l10_l1": metrics[
                    "legacy_return_l10_minus_l1"
                ],
                "ensemble_exec_return_l10_l1": metrics[
                    "exec_return_l10_minus_l1"
                ],
                "legacy_exec_ic_gap": (
                    metrics["legacy_rank_ic_mean"]
                    - metrics["exec_rank_ic_mean"]
                ),
            }
        )
    return pd.DataFrame(rows)


def decile_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_spread_rows = []
    within_values: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    within_means: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for date, frame in predictions.groupby("datetime", sort=True):
        current = frame[np.isfinite(frame["pred"])].copy()
        if len(current) < 10:
            continue
        current["prediction_pct_rank"] = current["pred"].rank(
            method="first", pct=True
        )
        current["decile"] = (
            np.ceil(current["prediction_pct_rank"] * 10)
            .clip(1, 10)
            .astype(np.int8)
        )
        grouped = current.groupby("decile")
        means = grouped[
            ["pred", "legacy_label_rank_5d", "exec_ret_rank_5d",
             "legacy_label_5d", "exec_ret_5d"]
        ].mean()
        if not {1, 10}.issubset(means.index):
            continue
        row: dict[str, Any] = {
            "datetime": pd.Timestamp(date),
            "test_year": pd.Timestamp(date).year,
        }
        mapping = {
            "legacy_rank": "legacy_label_rank_5d",
            "exec_rank": "exec_ret_rank_5d",
            "legacy_return": "legacy_label_5d",
            "exec_return": "exec_ret_5d",
        }
        for prefix, column in mapping.items():
            row[f"{prefix}_l10_l1"] = (
                means.loc[10, column] - means.loc[1, column]
            )
            row[f"{prefix}_top3_bottom3"] = (
                means.loc[[8, 9, 10], column].mean()
                - means.loc[[1, 2, 3], column].mean()
            )
        daily_spread_rows.append(row)

        for decile, part in grouped:
            decile_i = int(decile)
            within_means[decile_i]["rows"].append(len(part))
            within_means[decile_i]["prediction_pct_rank"].append(
                part["prediction_pct_rank"].mean()
            )
            within_means[decile_i]["prediction"].append(part["pred"].mean())
            for label in LABEL_COLUMNS:
                within_means[decile_i][label].append(part[label].mean())
            legacy = spearman_correlation(
                part["pred"], part["legacy_label_rank_5d"]
            )
            executable = spearman_correlation(
                part["pred"], part["exec_ret_rank_5d"]
            )
            within_values[decile_i]["legacy"].append(legacy)
            within_values[decile_i]["exec"].append(executable)

    within_rows = []
    for decile in range(1, 11):
        means = within_means[decile]
        legacy = pd.Series(
            within_values[decile]["legacy"], dtype="float64"
        ).dropna()
        executable = pd.Series(
            within_values[decile]["exec"], dtype="float64"
        ).dropna()
        within_rows.append(
            {
                "decile": decile,
                "date_count": len(means["rows"]),
                "rows_mean": np.mean(means["rows"]),
                "prediction_pct_rank_mean": np.mean(
                    means["prediction_pct_rank"]
                ),
                "prediction_mean": np.mean(means["prediction"]),
                "legacy_rank_mean": np.mean(
                    means["legacy_label_rank_5d"]
                ),
                "exec_rank_mean": np.mean(means["exec_ret_rank_5d"]),
                "legacy_return_mean": np.mean(means["legacy_label_5d"]),
                "exec_return_mean": np.mean(means["exec_ret_5d"]),
                "legacy_within_rank_ic_mean": legacy.mean(),
                "legacy_within_rank_ic_std": legacy.std(ddof=0),
                "legacy_within_rank_ic_ir": (
                    legacy.mean() / legacy.std(ddof=0)
                    if legacy.std(ddof=0) > 0
                    else np.nan
                ),
                "legacy_within_rank_ic_win_rate": (legacy > 0).mean(),
                "legacy_within_rank_ic_date_count": len(legacy),
                "exec_within_rank_ic_mean": executable.mean(),
                "exec_within_rank_ic_std": executable.std(ddof=0),
                "exec_within_rank_ic_ir": (
                    executable.mean() / executable.std(ddof=0)
                    if executable.std(ddof=0) > 0
                    else np.nan
                ),
                "exec_within_rank_ic_win_rate": (executable > 0).mean(),
                "exec_within_rank_ic_date_count": len(executable),
            }
        )
    return (
        pd.DataFrame(daily_spread_rows).sort_values("datetime"),
        pd.DataFrame(within_rows),
    )


def actual_return_decile_diagnostics(
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_rows = []
    for target_type, return_column in ACTUAL_RETURN_TARGETS.items():
        for date, frame in predictions.groupby("datetime", sort=True):
            valid = np.isfinite(frame["pred"]) & np.isfinite(
                frame[return_column]
            )
            current = frame.loc[valid, ["pred", return_column]].copy()
            if len(current) < 10:
                continue
            current["pred_rank"] = current["pred"].rank(
                method="average", pct=True
            )
            current["actual_return_rank"] = current[return_column].rank(
                method="first", pct=True
            )
            current["return_decile"] = (
                np.ceil(current["actual_return_rank"] * 10)
                .clip(1, 10)
                .astype(np.int8)
            )
            for return_decile, part in current.groupby("return_decile"):
                daily_rows.append(
                    {
                        "target_type": target_type,
                        "return_column": return_column,
                        "datetime": pd.Timestamp(date),
                        "test_year": pd.Timestamp(date).year,
                        "return_decile": int(return_decile),
                        "rows": len(part),
                        "pred_rank_mean": part["pred_rank"].mean(),
                        "pred_mean": part["pred"].mean(),
                        "actual_return_mean": part[return_column].mean(),
                        "within_rank_ic": spearman_correlation(
                            part["pred"], part[return_column]
                        ),
                    }
                )
    daily = pd.DataFrame(daily_rows).sort_values(
        ["target_type", "datetime", "return_decile"]
    )
    summary_rows = []
    for (target_type, return_decile), frame in daily.groupby(
        ["target_type", "return_decile"], sort=True
    ):
        rank_ic = frame["within_rank_ic"].dropna()
        rank_ic_std = rank_ic.std(ddof=0)
        summary_rows.append(
            {
                "target_type": target_type,
                "return_column": frame["return_column"].iloc[0],
                "return_decile": int(return_decile),
                "date_count": frame["datetime"].nunique(),
                "rows_mean": frame["rows"].mean(),
                "pred_rank_mean": frame["pred_rank_mean"].mean(),
                "pred_rank_std": frame["pred_rank_mean"].std(ddof=0),
                "pred_mean": frame["pred_mean"].mean(),
                "actual_return_mean": frame["actual_return_mean"].mean(),
                "within_rank_ic_mean": rank_ic.mean(),
                "within_rank_ic_std": rank_ic_std,
                "within_rank_ic_sem": (
                    rank_ic_std / np.sqrt(len(rank_ic))
                    if len(rank_ic)
                    else np.nan
                ),
                "within_rank_ic_ir": (
                    rank_ic.mean() / rank_ic_std
                    if rank_ic_std > 0
                    else np.nan
                ),
                "within_rank_ic_win_rate": (rank_ic > 0).mean(),
                "within_rank_ic_date_count": len(rank_ic),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["target_type", "return_decile"]
    )
    return daily, summary


def spread_summary(daily_spreads: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        column
        for column in daily_spreads.columns
        if column not in {"datetime", "test_year"}
    ]
    rows = []
    for year, frame in daily_spreads.groupby("test_year", sort=True):
        row: dict[str, Any] = {"test_year": int(year), "days": len(frame)}
        for column in value_columns:
            values = frame[column].dropna()
            row[f"{column}_mean"] = values.mean()
            row[f"{column}_median"] = values.median()
            row[f"{column}_positive_rate"] = (values > 0).mean()
            row[f"{column}_p10"] = values.quantile(0.10)
            row[f"{column}_p90"] = values.quantile(0.90)
        rows.append(row)
    return pd.DataFrame(rows)


def monthly_2025(
    ensemble_daily: pd.DataFrame, daily_spreads: pd.DataFrame
) -> pd.DataFrame:
    merged = ensemble_daily.merge(
        daily_spreads, on=["datetime", "test_year"], validate="one_to_one"
    )
    merged = merged[merged["test_year"].eq(2025)].copy()
    merged["month"] = merged["datetime"].dt.to_period("M").astype(str)
    rows = []
    for month, frame in merged.groupby("month", sort=True):
        rows.append(
            {
                "month": month,
                "days": len(frame),
                "legacy_rank_ic_mean": frame["legacy_rank_ic"].mean(),
                "legacy_rank_ic_win_rate": (
                    frame["legacy_rank_ic"] > 0
                ).mean(),
                "exec_rank_ic_mean": frame["exec_rank_ic"].mean(),
                "exec_rank_ic_win_rate": (
                    frame["exec_rank_ic"] > 0
                ).mean(),
                "legacy_return_l10_l1_mean": frame[
                    "legacy_return_l10_l1"
                ].mean(),
                "legacy_return_l10_l1_positive_rate": (
                    frame["legacy_return_l10_l1"] > 0
                ).mean(),
                "exec_return_l10_l1_mean": frame[
                    "exec_return_l10_l1"
                ].mean(),
                "exec_return_l10_l1_positive_rate": (
                    frame["exec_return_l10_l1"] > 0
                ).mean(),
                "legacy_return_top3_bottom3_mean": frame[
                    "legacy_return_top3_bottom3"
                ].mean(),
                "exec_return_top3_bottom3_mean": frame[
                    "exec_return_top3_bottom3"
                ].mean(),
            }
        )
    return pd.DataFrame(rows)


def monotonicity_diagnostics(deciles: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "prediction_mean": "prediction_mean",
        "legacy_rank_mean": "legacy_rank_mean",
        "exec_rank_mean": "exec_rank_mean",
        "legacy_return_mean": "legacy_return_mean",
        "exec_return_mean": "exec_return_mean",
    }
    rows = []
    ordered = deciles.sort_values("decile")
    x = ordered["decile"].astype(float)
    for metric, column in mapping.items():
        values = ordered[column].astype(float)
        differences = np.diff(values)
        rows.append(
            {
                "metric": metric,
                "spearman_vs_decile": spearman_correlation(x, values),
                "adjacent_inversion_count": int((differences < 0).sum()),
                "minimum_adjacent_increment": differences.min(),
                "l10_minus_l1": values.iloc[-1] - values.iloc[0],
                "top3_minus_bottom3": (
                    values.iloc[-3:].mean() - values.iloc[:3].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_number(value: Any) -> float:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan


def telemetry_summary(training_root: Path) -> pd.DataFrame:
    candidates = [
        (
            "engineering_smoke_seed42",
            training_root
            / "corrected_smoke_seed42"
            / "logs"
            / "gpu_monitor.csv",
        ),
        *[
            (
                f"formal_seed{seed}",
                training_root
                / f"baseline_seed{seed}"
                / "logs"
                / "gpu_monitor.csv",
            )
            for seed in SEEDS
        ],
    ]
    rows = []
    for name, path in candidates:
        if not path.exists():
            continue
        frame = pd.read_csv(path, skipinitialspace=True)
        columns = {column.strip(): column for column in frame.columns}
        util_column = next(
            original
            for clean, original in columns.items()
            if clean.startswith("utilization.gpu")
        )
        memory_column = next(
            original
            for clean, original in columns.items()
            if clean.startswith("memory.used")
        )
        power_column = next(
            original
            for clean, original in columns.items()
            if clean.startswith("power.draw")
        )
        timestamp_column = next(
            original
            for clean, original in columns.items()
            if clean == "timestamp"
        )
        utilization = frame[util_column].map(parse_number).dropna()
        memory = frame[memory_column].map(parse_number).dropna()
        power = frame[power_column].map(parse_number).dropna()
        timestamps = pd.to_datetime(
            frame[timestamp_column], errors="coerce"
        ).dropna()
        active = utilization[utilization > 0]
        rows.append(
            {
                "run": name,
                "samples": len(utilization),
                "telemetry_duration_seconds": (
                    (timestamps.max() - timestamps.min()).total_seconds()
                    if len(timestamps) > 1
                    else 0.0
                ),
                "gpu_util_mean": utilization.mean(),
                "gpu_util_active_mean": active.mean(),
                "gpu_util_p50": utilization.quantile(0.50),
                "gpu_util_p95": utilization.quantile(0.95),
                "gpu_util_max": utilization.max(),
                "gpu_idle_sample_rate": (utilization <= 0).mean(),
                "gpu_memory_peak_gib": memory.max() / 1024.0,
                "power_mean_w": power.mean(),
                "power_max_w": power.max(),
                "source_path": str(path),
            }
        )
    return pd.DataFrame(rows)


def draw_plots(
    figures: Path,
    training_root: Path,
    fold_diagnostics: pd.DataFrame,
    yearly: pd.DataFrame,
    ensemble_daily: pd.DataFrame,
    daily_cosine: pd.DataFrame,
    daily_cosine_distance_summary: dict[str, Any],
    daily_cosine_similarity_summary: dict[str, Any],
    uplift: pd.DataFrame,
    deciles: pd.DataFrame,
    within: pd.DataFrame,
    actual_return_deciles: pd.DataFrame,
    monthly: pd.DataFrame,
    telemetry: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=False)
    for ax, fold in zip(axes.ravel(), FOLDS):
        curve = pd.read_csv(
            training_root
            / "baseline_seed42"
            / "seed=42"
            / f"fold={fold}"
            / "tuning"
            / "training_curve.csv"
        )
        best_epoch = int(
            fold_diagnostics[
                fold_diagnostics["seed"].eq(42)
                & fold_diagnostics["test_year"].eq(fold)
            ]["best_epoch"].iloc[0]
        )
        ax.plot(
            curve["epoch"],
            curve["validation_legacy_rank_ic_mean"],
            color="#4c78a8",
            label="validation Legacy Rank IC",
        )
        ax.axvline(
            best_epoch,
            color="#e45756",
            linestyle="--",
            linewidth=1.0,
            label="validation-best epoch",
        )
        twin = ax.twinx()
        twin.plot(
            curve["epoch"],
            curve["train_loss"],
            color="#72b7b2",
            alpha=0.65,
            label="train loss",
        )
        ax.set_title(f"Test {fold} | best epoch {best_epoch}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation IC")
        twin.set_ylabel("Train loss")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(figures / "seed42_training_curves.png", bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9.2, 4.4))
    width = 0.24
    x = np.arange(len(FOLDS))
    for offset, seed, color in zip(
        (-width, 0, width), SEEDS, ("#4c78a8", "#f58518", "#54a24b")
    ):
        current = fold_diagnostics[fold_diagnostics["seed"].eq(seed)]
        ax.bar(
            x + offset,
            current["legacy_temporal_gap_test_minus_validation"],
            width,
            label=f"seed {seed}",
            color=color,
        )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x, [str(year) for year in FOLDS])
    ax.set_ylabel("Test IC - validation IC")
    ax.set_title("Validation-to-test temporal generalization")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        figures / "validation_test_temporal_gap.png", bbox_inches="tight"
    )
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9.4, 4.5))
    for seed, color in zip(SEEDS, ("#9ecae9", "#fdd0a2", "#a1d99b")):
        values = []
        for year in FOLDS:
            values.append(
                fold_diagnostics[
                    fold_diagnostics["seed"].eq(seed)
                    & fold_diagnostics["test_year"].eq(year)
                ]["test_legacy_rank_ic"].iloc[0]
            )
        ax.plot(
            FOLDS,
            values,
            marker="o",
            linewidth=1.2,
            color=color,
            label=f"seed {seed}",
        )
    ax.plot(
        yearly["test_year"],
        yearly["legacy_ensemble"],
        marker="o",
        linewidth=2.4,
        color="#4c78a8",
        label="ensemble",
    )
    ax.set_xticks(FOLDS)
    ax.set_ylabel("Legacy daily Rank IC")
    ax.set_title("Corrected OOS yearly Rank IC")
    ax.legend(frameon=False, ncol=4)
    figure.tight_layout()
    figure.savefig(figures / "yearly_oos_rank_ic.png", bbox_inches="tight")
    plt.close(figure)

    legacy_uplift = uplift[
        uplift["metric"].eq("legacy_rank_ic")
        & uplift["test_year"].ne("all")
    ].copy()
    legacy_uplift["test_year"] = legacy_uplift["test_year"].astype(int)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    axes[0].bar(
        legacy_uplift["test_year"].astype(str),
        legacy_uplift["uplift_vs_seed_mean"],
        color="#4c78a8",
    )
    axes[0].axhline(0, color="#222222", linewidth=0.8)
    axes[0].set_title("Ensemble uplift vs seed mean")
    axes[0].set_ylabel("Legacy Rank IC")
    axes[1].bar(
        yearly["test_year"].astype(str),
        yearly["legacy_seed_std"],
        color="#e45756",
    )
    axes[1].set_title("Cross-seed dispersion")
    axes[1].set_ylabel("Population std")
    figure.tight_layout()
    figure.savefig(
        figures / "ensemble_uplift_seed_dispersion.png",
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(10.2, 4.2))
    ordered_daily = ensemble_daily.sort_values("datetime")
    for metric, color, label in (
        ("legacy_rank_ic", "#4c78a8", "Legacy"),
        ("exec_rank_ic", "#f58518", "Executable"),
    ):
        rolling = ordered_daily[metric].rolling(60, min_periods=60).mean()
        ax.plot(
            ordered_daily["datetime"],
            rolling,
            color=color,
            label=label,
            linewidth=1.6,
        )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_ylabel("60-day rolling Rank IC")
    ax.set_title("Ensemble daily IC regime")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        figures / "ensemble_rolling_60d_ic.png", bbox_inches="tight"
    )
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(10.4, 4.5))
    ordered_cosine = daily_cosine.sort_values("datetime")
    rolling_cosine = ordered_cosine["cosine_distance"].rolling(
        60, min_periods=60
    ).mean()
    ax.plot(
        ordered_cosine["datetime"],
        ordered_cosine["cosine_distance"],
        color="#4c78a8",
        alpha=0.28,
        linewidth=0.8,
        label="daily cosine distance",
    )
    ax.plot(
        ordered_cosine["datetime"],
        rolling_cosine,
        color="#f58518",
        linewidth=2.0,
        label="60-day rolling mean",
    )
    ax.axhline(
        daily_cosine_distance_summary["mean"],
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        label=(
            f"full-period mean "
            f"{daily_cosine_distance_summary['mean']:.3f}"
        ),
    )
    ax.set_ylabel("Cosine distance (lower is better)")
    ax.set_xlabel("Date")
    ax.set_title(
        "Daily cross-sectional cosine distance: raw pred vs centered target"
    )
    ax.legend(frameon=False, ncol=3)
    figure.tight_layout()
    figure.savefig(
        figures / "daily_cosine_distance.png", bbox_inches="tight"
    )
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(10.4, 4.5))
    rolling_similarity = ordered_cosine["cosine_similarity"].rolling(
        60, min_periods=60
    ).mean()
    ax.plot(
        ordered_cosine["datetime"],
        ordered_cosine["cosine_similarity"],
        color="#54a24b",
        alpha=0.28,
        linewidth=0.8,
        label="daily cosine similarity",
    )
    ax.plot(
        ordered_cosine["datetime"],
        rolling_similarity,
        color="#b279a2",
        linewidth=2.0,
        label="60-day rolling mean",
    )
    ax.axhline(
        daily_cosine_similarity_summary["mean"],
        color="#555555",
        linestyle="--",
        linewidth=1.0,
        label=(
            f"full-period mean "
            f"{daily_cosine_similarity_summary['mean']:.3f}"
        ),
    )
    ax.axhline(0.0, color="#222222", linewidth=0.7, alpha=0.7)
    ax.set_ylabel("Cosine similarity (higher is better)")
    ax.set_xlabel("Date")
    ax.set_title(
        "Daily cross-sectional cosine similarity: "
        "raw pred vs centered target"
    )
    ax.legend(frameon=False, ncol=3)
    figure.tight_layout()
    figure.savefig(
        figures / "daily_cosine_similarity.png", bbox_inches="tight"
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    axes[0].plot(
        deciles["decile"],
        deciles["legacy_rank_mean"],
        marker="o",
        label="Legacy rank",
        color="#4c78a8",
    )
    axes[0].plot(
        deciles["decile"],
        deciles["exec_rank_mean"],
        marker="o",
        label="Executable rank",
        color="#f58518",
    )
    axes[1].plot(
        deciles["decile"],
        deciles["legacy_return_mean"],
        marker="o",
        label="Legacy return",
        color="#4c78a8",
    )
    axes[1].plot(
        deciles["decile"],
        deciles["exec_return_mean"],
        marker="o",
        label="Executable return",
        color="#f58518",
    )
    for ax in axes:
        ax.set_xlabel("Prediction decile (L10 highest)")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Mean realized rank")
    axes[1].set_ylabel("Mean 5-day return")
    axes[0].set_title("Rank monotonicity")
    axes[1].set_title("Return monotonicity")
    figure.tight_layout()
    figure.savefig(
        figures / "ensemble_decile_monotonicity.png",
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.plot(
        within["decile"],
        within["legacy_within_rank_ic_mean"],
        marker="o",
        label="Legacy",
        color="#4c78a8",
    )
    ax.plot(
        within["decile"],
        within["exec_within_rank_ic_mean"],
        marker="o",
        label="Executable",
        color="#f58518",
    )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xlabel("Prediction decile (L10 highest)")
    ax.set_ylabel("Within-decile daily Rank IC")
    ax.set_title("Residual ordering inside prediction deciles")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(
        figures / "decile_within_rank_ic.png", bbox_inches="tight"
    )
    plt.close(figure)

    target_styles = {
        "legacy": ("Legacy 5-day return", "#4c78a8"),
        "executable": ("Executable 5-day return", "#f58518"),
    }
    for target_type, (target_label, color) in target_styles.items():
        current = actual_return_deciles[
            actual_return_deciles["target_type"].eq(target_type)
        ].sort_values("return_decile")
        if current.empty:
            continue

        figure, ax = plt.subplots(figsize=(9.2, 4.2))
        ax.plot(
            current["return_decile"],
            current["pred_rank_mean"],
            marker="o",
            linewidth=2.0,
            color=color,
        )
        ax.axhline(
            0.5,
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label="cross-sectional median",
        )
        lower = min(0.49, float(current["pred_rank_mean"].min()) - 0.01)
        upper = max(0.51, float(current["pred_rank_mean"].max()) + 0.01)
        ax.set_ylim(max(0.0, lower), min(1.0, upper))
        ax.set_xticks(range(1, 11))
        ax.set_xlabel(
            f"{target_label} decile (L10 highest realized return)"
        )
        ax.set_ylabel("Mean prediction percentile rank")
        ax.set_title(f"Prediction rank by {target_label.lower()} decile")
        ax.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(
            figures
            / f"{target_type}_actual_return_decile_pred_rank.png",
            bbox_inches="tight",
        )
        plt.close(figure)

        figure, ax = plt.subplots(figsize=(9.2, 4.2))
        ax.bar(
            current["return_decile"],
            current["within_rank_ic_mean"],
            yerr=current["within_rank_ic_sem"],
            capsize=3,
            color=color,
            alpha=0.88,
        )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel(
            f"{target_label} decile (L10 highest realized return)"
        )
        ax.set_ylabel("Within-decile daily Rank IC")
        ax.set_title(
            f"Prediction Rank IC inside {target_label.lower()} deciles"
        )
        figure.tight_layout()
        figure.savefig(
            figures
            / f"{target_type}_actual_return_decile_rank_ic.png",
            bbox_inches="tight",
        )
        plt.close(figure)

    if not monthly.empty:
        figure, axes = plt.subplots(2, 1, figsize=(10.2, 6.2), sharex=True)
        x = np.arange(len(monthly))
        width = 0.36
        axes[0].bar(
            x - width / 2,
            monthly["legacy_rank_ic_mean"],
            width,
            label="Legacy IC",
            color="#4c78a8",
        )
        axes[0].bar(
            x + width / 2,
            monthly["exec_rank_ic_mean"],
            width,
            label="Executable IC",
            color="#f58518",
        )
        axes[1].bar(
            x - width / 2,
            monthly["legacy_return_l10_l1_mean"],
            width,
            label="Legacy spread",
            color="#4c78a8",
        )
        axes[1].bar(
            x + width / 2,
            monthly["exec_return_l10_l1_mean"],
            width,
            label="Executable spread",
            color="#f58518",
        )
        for ax in axes:
            ax.axhline(0, color="#222222", linewidth=0.8)
            ax.legend(frameon=False)
        axes[0].set_ylabel("Rank IC")
        axes[1].set_ylabel("L10 - L1 return")
        axes[1].set_xticks(x, monthly["month"], rotation=45, ha="right")
        axes[0].set_title("2025 monthly regime")
        figure.tight_layout()
        figure.savefig(
            figures / "monthly_2025_regime.png", bbox_inches="tight"
        )
        plt.close(figure)

    if not telemetry.empty:
        figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
        labels = telemetry["run"].str.replace("_", "\n")
        axes[0].bar(labels, telemetry["gpu_util_mean"], color="#4c78a8")
        axes[0].scatter(
            np.arange(len(telemetry)),
            telemetry["gpu_util_p95"],
            color="#e45756",
            label="P95",
            zorder=3,
        )
        axes[0].set_ylabel("GPU utilization (%)")
        axes[0].set_title("GPU utilization")
        axes[0].legend(frameon=False)
        axes[1].bar(
            labels, telemetry["gpu_memory_peak_gib"], color="#54a24b"
        )
        axes[1].set_ylabel("Peak GPU memory (GiB)")
        axes[1].set_title("GPU memory")
        figure.tight_layout()
        figure.savefig(
            figures / "b40_gpu_telemetry.png", bbox_inches="tight"
        )
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze the corrected 2022-2025 CSM-MLP-V1 runs."
    )
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--analysis-output", required=True, type=Path)
    parser.add_argument("--figures-output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.analysis_output.exists() or args.figures_output.exists():
        if not args.force:
            raise FileExistsError(
                "analysis or figures output already exists; pass --force"
            )
        shutil.rmtree(args.analysis_output, ignore_errors=True)
        shutil.rmtree(args.figures_output, ignore_errors=True)
    args.analysis_output.mkdir(parents=True)
    args.figures_output.mkdir(parents=True)

    seed_predictions, seed_daily, seed_metrics = load_seed_outputs(
        args.training_root
    )
    ensemble_root = args.training_root / "ensemble_seed42_1042_10042"
    ensemble_predictions = pd.read_parquet(
        ensemble_root / "predictions_all.parquet"
    )
    ensemble_daily = pd.read_csv(
        ensemble_root / "daily_metrics.csv", parse_dates=["datetime"]
    )
    ensemble_daily["test_year"] = ensemble_daily["datetime"].dt.year

    validation = validate_ensemble(
        seed_predictions, ensemble_predictions, ensemble_root
    )
    write_json(
        args.analysis_output / "ensemble_independent_validation.json",
        validation,
    )
    (
        daily_cosine,
        daily_cosine_distance_summary,
        daily_cosine_similarity_summary,
        daily_cosine_distance_yearly,
        daily_cosine_similarity_yearly,
    ) = daily_cosine_diagnostics(ensemble_predictions)
    distance_columns = [
        "datetime",
        "test_year",
        "rows",
        "valid_rows",
        "pred_norm",
        "actual_norm",
        "dot_product",
        "cosine_distance",
        "zero_pred_norm",
        "zero_actual_norm",
    ]
    similarity_columns = [
        "datetime",
        "test_year",
        "rows",
        "valid_rows",
        "pred_norm",
        "actual_norm",
        "dot_product",
        "cosine_similarity",
        "zero_pred_norm",
        "zero_actual_norm",
    ]
    daily_cosine[distance_columns].to_csv(
        args.analysis_output / "daily_cosine_distance_metrics.csv",
        index=False,
    )
    daily_cosine[similarity_columns].to_csv(
        args.analysis_output / "daily_cosine_similarity_metrics.csv",
        index=False,
    )
    write_json(
        args.analysis_output / "daily_cosine_distance_summary.json",
        daily_cosine_distance_summary,
    )
    write_json(
        args.analysis_output / "daily_cosine_similarity_summary.json",
        daily_cosine_similarity_summary,
    )
    daily_cosine_distance_yearly.to_csv(
        args.analysis_output / "daily_cosine_distance_yearly.csv",
        index=False,
    )
    daily_cosine_similarity_yearly.to_csv(
        args.analysis_output / "daily_cosine_similarity_yearly.csv",
        index=False,
    )

    folds, efficiency = training_diagnostics(args.training_root)
    folds.to_csv(
        args.analysis_output / "fold_training_diagnostics.csv", index=False
    )
    efficiency.to_csv(
        args.analysis_output / "training_efficiency_summary.csv",
        index=False,
    )

    daily_distribution_rows = []
    for seed in SEEDS:
        for metric in ("legacy_rank_ic", "exec_rank_ic"):
            daily_distribution_rows.append(
                distribution_row(
                    f"seed{seed}", metric, seed_daily[seed][metric]
                )
            )
    for metric in ("legacy_rank_ic", "exec_rank_ic"):
        daily_distribution_rows.append(
            distribution_row("ensemble", metric, ensemble_daily[metric])
        )
    daily_distribution = pd.DataFrame(daily_distribution_rows)
    daily_distribution.to_csv(
        args.analysis_output / "daily_ic_distribution.csv", index=False
    )

    uplift = ensemble_uplift(seed_daily, ensemble_daily)
    uplift.to_csv(
        args.analysis_output / "ensemble_daily_uplift.csv", index=False
    )
    yearly = yearly_seed_diagnostics(
        args.training_root, ensemble_predictions, ensemble_daily
    )
    yearly.to_csv(
        args.analysis_output / "year_seed_ensemble_diagnostics.csv",
        index=False,
    )

    daily_spreads, within = decile_diagnostics(ensemble_predictions)
    daily_spreads.to_csv(
        args.analysis_output / "daily_decile_spread.csv", index=False
    )
    yearly_spreads = spread_summary(daily_spreads)
    yearly_spreads.to_csv(
        args.analysis_output / "yearly_daily_spread_diagnostics.csv",
        index=False,
    )
    monthly = monthly_2025(ensemble_daily, daily_spreads)
    monthly.to_csv(
        args.analysis_output / "monthly_2025_diagnostics.csv", index=False
    )
    within.to_csv(
        args.analysis_output / "decile_within_rank_ic.csv", index=False
    )
    actual_return_daily, actual_return_deciles = (
        actual_return_decile_diagnostics(ensemble_predictions)
    )
    actual_return_daily.to_csv(
        args.analysis_output / "actual_return_decile_daily_metrics.csv",
        index=False,
    )
    actual_return_deciles.to_csv(
        args.analysis_output / "actual_return_decile_metrics.csv",
        index=False,
    )

    deciles = pd.read_csv(ensemble_root / "decile_metrics.csv")
    monotonicity = monotonicity_diagnostics(deciles)
    monotonicity.to_csv(
        args.analysis_output / "decile_monotonicity_diagnostics.csv",
        index=False,
    )
    write_json(
        args.analysis_output / "decile_rank_ic_summary.json",
        {
            "legacy_min": within["legacy_within_rank_ic_mean"].min(),
            "legacy_max": within["legacy_within_rank_ic_mean"].max(),
            "legacy_mean": within["legacy_within_rank_ic_mean"].mean(),
            "exec_min": within["exec_within_rank_ic_mean"].min(),
            "exec_max": within["exec_within_rank_ic_mean"].max(),
            "exec_mean": within["exec_within_rank_ic_mean"].mean(),
        },
    )

    telemetry = telemetry_summary(args.training_root)
    telemetry.to_csv(
        args.analysis_output / "gpu_run_diagnostics.csv", index=False
    )
    draw_plots(
        args.figures_output,
        args.training_root,
        folds,
        yearly,
        ensemble_daily,
        daily_cosine,
        daily_cosine_distance_summary,
        daily_cosine_similarity_summary,
        uplift,
        deciles,
        within,
        actual_return_deciles,
        monthly,
        telemetry,
    )

    ensemble_metrics = json.loads((ensemble_root / "metrics.json").read_text())
    seed_metric_rows = [
        {"seed": seed, **seed_metrics[seed]} for seed in SEEDS
    ]
    summary = {
        "status": "PASS",
        "created_at": utc_now(),
        "training_root": str(args.training_root),
        "analysis_output": str(args.analysis_output),
        "figures_output": str(args.figures_output),
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "training_protocol": (
            "six_year_train_one_year_validation_direct_best_checkpoint_test"
        ),
        "ensemble_validation": validation,
        "ensemble_metrics": ensemble_metrics,
        "seed_metrics": seed_metric_rows,
        "best_epoch_range": [
            int(folds["best_epoch"].min()),
            int(folds["best_epoch"].max()),
        ],
        "all_checkpoints_reused_directly": bool(
            folds["checkpoint_reused_directly_for_test"].all()
        ),
        "legacy_rank_ic_seed_std": float(
            np.std(
                [
                    seed_metrics[seed]["legacy_rank_ic_mean"]
                    for seed in SEEDS
                ],
                ddof=0,
            )
        ),
        "exec_rank_ic_seed_std": float(
            np.std(
                [
                    seed_metrics[seed]["exec_rank_ic_mean"]
                    for seed in SEEDS
                ],
                ddof=0,
            )
        ),
        "artifact_hashes": {
            path.name: sha256_file(path)
            for path in sorted(args.analysis_output.iterdir())
            if path.is_file()
        },
    }
    write_json(
        args.analysis_output / "detailed_analysis_summary.json", summary
    )
    write_json(
        args.analysis_output / "_SUCCESS.json",
        {
            "status": "PASS",
            "completed_at": utc_now(),
            "summary_hash": sha256_file(
                args.analysis_output / "detailed_analysis_summary.json"
            ),
            "figure_count": len(list(args.figures_output.glob("*.png"))),
        },
    )
    print(json.dumps(json_safe(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
