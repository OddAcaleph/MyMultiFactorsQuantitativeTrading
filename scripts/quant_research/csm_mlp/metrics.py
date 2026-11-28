from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < 2:
        return float("nan")
    x = left[valid].astype(np.float64, copy=False)
    y = right[valid].astype(np.float64, copy=False)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if int(valid.sum()) < 2:
        return float("nan")
    x = pd.Series(left[valid]).rank(method="average").to_numpy()
    y = pd.Series(right[valid]).rank(method="average").to_numpy()
    return _correlation(x, y)


def smooth_l1(pred: np.ndarray, target: np.ndarray, beta: float = 0.1) -> float:
    valid = np.isfinite(pred) & np.isfinite(target)
    diff = np.abs(pred[valid] - target[valid])
    if not len(diff):
        return float("nan")
    loss = np.where(
        diff < beta,
        0.5 * diff * diff / beta,
        diff - 0.5 * beta,
    )
    return float(loss.mean())


def daily_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, frame in predictions.groupby("datetime", sort=True):
        pred = frame["pred"].to_numpy(dtype=np.float64)
        legacy_rank = frame["legacy_label_rank_5d"].to_numpy(dtype=np.float64)
        exec_rank = frame["exec_ret_rank_5d"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "datetime": pd.Timestamp(date),
                "rows": len(frame),
                "prediction_mean": float(np.nanmean(pred)),
                "prediction_std": float(np.nanstd(pred)),
                "legacy_rank_ic": _spearman(pred, legacy_rank),
                "exec_rank_ic": _spearman(pred, exec_rank),
                "legacy_pearson_ic": _correlation(pred, legacy_rank),
                "exec_pearson_ic": _correlation(pred, exec_rank),
            }
        )
    return pd.DataFrame(rows)


def _ic_summary(values: pd.Series, prefix: str) -> dict[str, float]:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if not len(finite):
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_ir": float("nan"),
            f"{prefix}_win_rate": float("nan"),
            f"{prefix}_date_count": 0,
        }
    mean = float(finite.mean())
    std = float(finite.std(ddof=0))
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_ir": mean / std if std > 0 else float("nan"),
        f"{prefix}_win_rate": float((finite > 0).mean()),
        f"{prefix}_date_count": int(len(finite)),
    }


def decile_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for date, frame in predictions.groupby("datetime", sort=True):
        valid = frame["pred"].notna()
        current = frame.loc[valid].copy()
        if len(current) < 10:
            continue
        rank = current["pred"].rank(method="first", pct=True)
        current["decile"] = np.ceil(rank * 10).clip(1, 10).astype(np.int8)
        grouped = (
            current.groupby("decile", as_index=False)
            .agg(
                rows=("pred", "size"),
                prediction_mean=("pred", "mean"),
                legacy_rank_mean=("legacy_label_rank_5d", "mean"),
                exec_rank_mean=("exec_ret_rank_5d", "mean"),
                legacy_return_mean=("legacy_label_5d", "mean"),
                exec_return_mean=("exec_ret_5d", "mean"),
            )
        )
        grouped["datetime"] = pd.Timestamp(date)
        parts.append(grouped)
    if not parts:
        return pd.DataFrame()
    daily = pd.concat(parts, ignore_index=True)
    summary = (
        daily.groupby("decile", as_index=False)
        .agg(
            date_count=("datetime", "nunique"),
            rows_mean=("rows", "mean"),
            prediction_mean=("prediction_mean", "mean"),
            legacy_rank_mean=("legacy_rank_mean", "mean"),
            exec_rank_mean=("exec_rank_mean", "mean"),
            legacy_return_mean=("legacy_return_mean", "mean"),
            exec_return_mean=("exec_return_mean", "mean"),
        )
    )
    return summary


@dataclass
class MetricBundle:
    summary: dict[str, float | int]
    daily: pd.DataFrame
    deciles: pd.DataFrame


def evaluate_predictions(predictions: pd.DataFrame) -> MetricBundle:
    required = {
        "datetime",
        "pred",
        "y",
        "y_valid",
        "legacy_label_rank_5d",
        "legacy_label_5d",
        "exec_ret_rank_5d",
        "exec_ret_5d",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"prediction frame missing columns: {missing}")
    pred = predictions["pred"].to_numpy(dtype=np.float64)
    target = predictions["y"].to_numpy(dtype=np.float64)
    valid = predictions["y_valid"].astype(bool).to_numpy()
    finite = valid & np.isfinite(pred) & np.isfinite(target)
    if not finite.all():
        invalid_prediction = valid & ~np.isfinite(pred)
        if invalid_prediction.any():
            raise ValueError(
                f"non-finite predictions: {int(invalid_prediction.sum())}"
            )
    error = pred[finite] - target[finite]
    daily = daily_metrics(predictions)
    summary: dict[str, float | int] = {
        "rows": int(len(predictions)),
        "valid_target_rows": int(finite.sum()),
        "mse": float(np.mean(error * error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "smooth_l1": smooth_l1(pred[finite], target[finite]),
        "prediction_mean": float(np.mean(pred)),
        "prediction_std": float(np.std(pred)),
        "prediction_min": float(np.min(pred)),
        "prediction_max": float(np.max(pred)),
        "zero_prediction_std_dates": int(
            (daily["prediction_std"] < 1e-12).sum()
        ),
    }
    summary.update(_ic_summary(daily["legacy_rank_ic"], "legacy_rank_ic"))
    summary.update(_ic_summary(daily["exec_rank_ic"], "exec_rank_ic"))
    summary.update(
        _ic_summary(daily["legacy_pearson_ic"], "legacy_pearson_ic")
    )
    summary.update(_ic_summary(daily["exec_pearson_ic"], "exec_pearson_ic"))
    deciles = decile_metrics(predictions)
    if not deciles.empty and {1, 10}.issubset(set(deciles["decile"])):
        low = deciles.set_index("decile").loc[1]
        high = deciles.set_index("decile").loc[10]
        summary["legacy_rank_l10_minus_l1"] = float(
            high["legacy_rank_mean"] - low["legacy_rank_mean"]
        )
        summary["exec_rank_l10_minus_l1"] = float(
            high["exec_rank_mean"] - low["exec_rank_mean"]
        )
        summary["legacy_return_l10_minus_l1"] = float(
            high["legacy_return_mean"] - low["legacy_return_mean"]
        )
        summary["exec_return_l10_minus_l1"] = float(
            high["exec_return_mean"] - low["exec_return_mean"]
        )
    for key, value in list(summary.items()):
        if isinstance(value, float) and not math.isfinite(value):
            summary[key] = float("nan")
    return MetricBundle(summary, daily, deciles)
