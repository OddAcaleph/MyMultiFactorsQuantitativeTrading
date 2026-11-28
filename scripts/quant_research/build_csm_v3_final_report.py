#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


V1_LEGACY_IC = 0.06759433228133484
V1_EXEC_IC = 0.062037716248281964
V1_LEGACY_ICIR = 0.5053286632393608
V1_EXEC_ICIR = 0.46341068936863494


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def fmt(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def pct(value: Any, digits: int = 2) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def validate_deciles(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    required = {
        "decile",
        "date_count",
        "rows_mean",
        "prediction_mean",
        "legacy_rank_mean",
        "exec_rank_mean",
        "legacy_return_mean",
        "exec_return_mean",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{model} decile metrics missing columns: {missing}")
    result = frame.sort_values("decile").reset_index(drop=True)
    if result["decile"].tolist() != list(range(1, 11)):
        raise ValueError(f"{model} decile metrics are not exactly L1-L10")
    if not np.isfinite(result[list(required - {"decile"})]).all().all():
        raise ValueError(f"{model} decile metrics contain non-finite values")
    return result


def monotonic_steps(frame: pd.DataFrame, column: str) -> int:
    values = frame.sort_values("decile")[column].to_numpy(dtype=np.float64)
    return int((np.diff(values) >= 0).sum())


def validate_actual_return_deciles(
    frame: pd.DataFrame, model: str
) -> pd.DataFrame:
    required = {
        "target_type",
        "return_column",
        "return_decile",
        "date_count",
        "rows_mean",
        "pred_rank_mean",
        "pred_rank_std",
        "pred_mean",
        "actual_return_mean",
        "within_rank_ic_mean",
        "within_rank_ic_std",
        "within_rank_ic_sem",
        "within_rank_ic_ir",
        "within_rank_ic_win_rate",
        "within_rank_ic_date_count",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"{model} actual-return deciles missing columns: {missing}"
        )
    result = frame.sort_values(
        ["target_type", "return_decile"]
    ).reset_index(drop=True)
    if set(result["target_type"]) != {"legacy", "executable"}:
        raise ValueError(f"{model} actual-return target set is incomplete")
    for target_type, current in result.groupby("target_type", sort=True):
        if current["return_decile"].tolist() != list(range(1, 11)):
            raise ValueError(
                f"{model} {target_type} return deciles are not L1-L10"
            )
    numeric = sorted(
        required.difference({"target_type", "return_column"})
    )
    if not np.isfinite(result[numeric]).all().all():
        raise ValueError(
            f"{model} actual-return deciles contain non-finite values"
        )
    return result


def copy_artifacts(
    sources: list[tuple[str, Path]], raw_root: Path
) -> pd.DataFrame:
    rows = []
    raw_root.mkdir(parents=True, exist_ok=True)
    for name, source in sources:
        if not source.exists():
            raise FileNotFoundError(source)
        destination = raw_root / name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        rows.append(
            {
                "artifact": name,
                "source_path": str(source),
                "report_path": str(destination.relative_to(raw_root.parent)),
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(raw_root / "artifact_index.csv", index=False)
    return result


def draw_figures(
    report_root: Path,
    model_summary: pd.DataFrame,
    yearly: dict[str, pd.DataFrame],
    ranking: pd.DataFrame,
    perturbations: pd.DataFrame,
    deciles: dict[str, pd.DataFrame],
    actual_return_deciles: dict[str, pd.DataFrame],
    backtest_analysis: Path,
) -> None:
    figures = report_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 9,
        }
    )

    baseline = pd.DataFrame(
        [
            {
                "model": "mlp_v1",
                "legacy_rank_ic_mean": V1_LEGACY_IC,
                "exec_rank_ic_mean": V1_EXEC_IC,
            }
        ]
    )
    overall = pd.concat([baseline, model_summary], ignore_index=True)
    x = np.arange(len(overall))
    width = 0.36
    figure, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(
        x - width / 2,
        overall["legacy_rank_ic_mean"],
        width,
        label="Legacy Rank IC",
        color="#356a8a",
    )
    ax.bar(
        x + width / 2,
        overall["exec_rank_ic_mean"],
        width,
        label="Executable Rank IC",
        color="#c66b3d",
    )
    ax.set_xticks(x, overall["model"])
    ax.set_ylabel("Daily Rank IC")
    ax.set_title("CSM model OOS comparison, 2022-2025")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures / "overall_rank_ic.png", bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharex=True)
    for model, frame in yearly.items():
        axes[0].plot(
            frame["test_year"],
            frame["legacy_rank_ic_mean"],
            marker="o",
            label=model,
        )
        axes[1].plot(
            frame["test_year"],
            frame["exec_rank_ic_mean"],
            marker="o",
            label=model,
        )
    axes[0].set_title("Legacy Rank IC by year")
    axes[1].set_title("Executable Rank IC by year")
    for ax in axes:
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks([2022, 2023, 2024, 2025])
        ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures / "yearly_rank_ic.png", bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(7.5, 4.2))
    rank = ranking.sort_values("validation_legacy_rank_ic")
    ax.barh(
        rank["model"],
        rank["validation_legacy_rank_ic"],
        color=["#588157", "#356a8a"],
    )
    ax.set_xlabel("Mean validation Legacy Rank IC")
    ax.set_title("Architecture selection uses validation only")
    figure.tight_layout()
    figure.savefig(figures / "validation_architecture_ranking.png", bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9.0, 4.3))
    x = np.arange(len(perturbations))
    ax.bar(
        x - width / 2,
        perturbations["legacy_rank_ic_mean"],
        width,
        label="Legacy",
        color="#356a8a",
    )
    ax.bar(
        x + width / 2,
        perturbations["exec_rank_ic_mean"],
        width,
        label="Executable",
        color="#c66b3d",
    )
    ax.set_xticks(x, perturbations["perturbation"], rotation=15, ha="right")
    ax.set_ylabel("Daily Rank IC")
    ax.set_title("Temporal perturbation diagnostics")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures / "temporal_perturbations.png", bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    decile_panels = (
        ("legacy_rank_mean", "Legacy label rank", axes[0, 0]),
        ("exec_rank_mean", "Executable label rank", axes[0, 1]),
        ("legacy_return_mean", "Legacy 5D return", axes[1, 0]),
        ("exec_return_mean", "Executable 5D return", axes[1, 1]),
    )
    colors = {"mlp_v1": "#356a8a", "lstm": "#c66b3d", "gru": "#588157"}
    for column, title, ax in decile_panels:
        for model, frame in deciles.items():
            ax.plot(
                frame["decile"],
                frame[column],
                marker="o",
                linewidth=1.8,
                label=model,
                color=colors[model],
            )
        ax.set_title(title)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Prediction decile, L1 low to L10 high")
        ax.legend(frameon=False)
    axes[0, 0].set_ylabel("Mean rank")
    axes[0, 1].set_ylabel("Mean rank")
    axes[1, 0].set_ylabel("Mean return")
    axes[1, 1].set_ylabel("Mean return")
    figure.suptitle("Prediction-decile profiles, 2022-2025 OOS")
    figure.tight_layout()
    figure.savefig(figures / "decile_profiles.png", bbox_inches="tight")
    plt.close(figure)

    target_titles = {
        "legacy": "Legacy 5D realized return",
        "executable": "Executable 5D realized return",
    }
    colors = {"mlp_v1": "#356a8a", "lstm": "#c66b3d", "gru": "#588157"}
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True)
    for ax, target_type in zip(axes, ("legacy", "executable")):
        for model, frame in actual_return_deciles.items():
            current = frame[frame["target_type"].eq(target_type)]
            ax.plot(
                current["return_decile"],
                current["pred_rank_mean"],
                marker="o",
                linewidth=1.8,
                label=model,
                color=colors[model],
            )
        ax.axhline(
            0.5,
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label="cross-sectional median",
        )
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Realized-return decile, L10 highest")
        ax.set_title(target_titles[target_type])
        ax.legend(frameon=False)
    axes[0].set_ylabel("Mean prediction percentile rank")
    figure.suptitle("Prediction rank by realized-return decile")
    figure.tight_layout()
    figure.savefig(
        figures / "actual_return_decile_pred_rank.png",
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True)
    offsets = {"mlp_v1": -0.12, "lstm": 0.0, "gru": 0.12}
    for ax, target_type in zip(axes, ("legacy", "executable")):
        for model, frame in actual_return_deciles.items():
            current = frame[frame["target_type"].eq(target_type)]
            x = current["return_decile"].to_numpy(dtype=np.float64)
            ax.errorbar(
                x + offsets[model],
                current["within_rank_ic_mean"],
                yerr=current["within_rank_ic_sem"],
                marker="o",
                linewidth=1.5,
                capsize=2,
                label=model,
                color=colors[model],
            )
        ax.axhline(0, color="#222222", linewidth=0.8)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Realized-return decile, L10 highest")
        ax.set_title(target_titles[target_type])
        ax.legend(frameon=False)
    axes[0].set_ylabel("Within-decile daily Rank IC")
    figure.suptitle("Prediction Rank IC inside realized-return deciles")
    figure.tight_layout()
    figure.savefig(
        figures / "actual_return_decile_rank_ic.png",
        bbox_inches="tight",
    )
    plt.close(figure)

    for source_name, destination_name in (
        ("nav_and_drawdown.png", "top30_bottom6_nav_drawdown.png"),
        ("annual_returns.png", "top30_bottom6_annual_returns.png"),
        ("offset_sensitivity.png", "top30_bottom6_offset_sensitivity.png"),
    ):
        shutil.copy2(
            backtest_analysis / source_name, figures / destination_name
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--postprocess-root", required=True, type=Path)
    parser.add_argument("--formal-run-root", required=True, type=Path)
    parser.add_argument("--postprocess-run-root", required=True, type=Path)
    parser.add_argument("--backtest-run-root", required=True, type=Path)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--plan-path", required=True, type=Path)
    parser.add_argument("--sequence-manifest", required=True, type=Path)
    parser.add_argument("--report-root", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.report_root.exists():
        if not args.force:
            raise FileExistsError(args.report_root)
        shutil.rmtree(args.report_root)
    args.report_root.mkdir(parents=True)

    evaluation = args.postprocess_root / "evaluation"
    selection = json.loads(
        (args.postprocess_root / "architecture_selection.json").read_text()
    )
    selected = selection["selected_model"]
    model_summary = pd.read_csv(evaluation / "model_summary.csv")
    ranking = pd.read_csv(
        args.postprocess_root / "validation_architecture_ranking.csv"
    )
    training = pd.read_csv(evaluation / "training_diagnostics.csv")
    perturbations = pd.read_csv(
        args.postprocess_root
        / "temporal_perturbation_analysis"
        / "perturbation_summary.csv"
    )
    backtest_root = (
        args.postprocess_root / "backtest_top30_drop6_5d_2022_2025"
    )
    training_root = args.postprocess_root.parent / "formal"
    backtest_analysis = backtest_root / "analysis"
    backtest = json.loads((backtest_analysis / "summary.json").read_text())
    baseline_metrics = json.loads(
        (
            args.baseline_root
            / "corrected_raw/ensemble_seed42_1042_10042/metrics.json"
        ).read_text()
    )
    baseline_yearly = pd.read_csv(
        args.baseline_root
        / "corrected_raw/ensemble_seed42_1042_10042/yearly_metrics.csv"
    )
    baseline_seeds = pd.read_csv(
        args.baseline_root
        / "corrected_raw/ensemble_seed42_1042_10042/seed_metrics.csv"
    )
    baseline_backtest = json.loads(
        (
            args.baseline_root
            / "corrected_raw/backtest_top30_drop6_5d_2022_2025/analysis/summary.json"
        ).read_text()
    )
    baseline_deciles = validate_deciles(
        pd.read_csv(
            args.baseline_root
            / "corrected_raw/ensemble_seed42_1042_10042/decile_metrics.csv"
        ),
        "mlp_v1",
    )
    baseline_actual_return_deciles = validate_actual_return_deciles(
        pd.read_csv(
            args.baseline_root
            / "corrected_raw/corrected_analysis"
            / "actual_return_decile_metrics.csv"
        ),
        "mlp_v1",
    )

    yearly = {"mlp_v1": baseline_yearly}
    seed_metrics = {}
    metrics = {"mlp_v1": baseline_metrics}
    deciles = {"mlp_v1": baseline_deciles}
    actual_return_deciles = {
        "mlp_v1": baseline_actual_return_deciles
    }
    for model in ("lstm", "gru"):
        root = evaluation / model / "ensemble"
        metrics[model] = json.loads((root / "metrics.json").read_text())
        yearly[model] = pd.read_csv(root / "yearly_metrics.csv")
        seed_metrics[model] = pd.read_csv(root / "seed_metrics.csv")
        deciles[model] = validate_deciles(
            pd.read_csv(root / "decile_metrics.csv"), model
        )
        actual_return_deciles[model] = validate_actual_return_deciles(
            pd.read_csv(root / "actual_return_decile_metrics.csv"),
            model,
        )
    selected_metrics = metrics[selected]
    selected_yearly = yearly[selected]
    selected_seeds = seed_metrics[selected]

    yearly_compare = selected_yearly.merge(
        baseline_yearly,
        on="test_year",
        suffixes=("_v3", "_v1"),
    )
    both_not_lower = (
        (
            yearly_compare["legacy_rank_ic_mean_v3"]
            >= yearly_compare["legacy_rank_ic_mean_v1"]
        )
        & (
            yearly_compare["exec_rank_ic_mean_v3"]
            >= yearly_compare["exec_rank_ic_mean_v1"]
        )
    )
    worst_year_delta = min(
        (
            yearly_compare["legacy_rank_ic_mean_v3"]
            - yearly_compare["legacy_rank_ic_mean_v1"]
        ).min(),
        (
            yearly_compare["exec_rank_ic_mean_v3"]
            - yearly_compare["exec_rank_ic_mean_v1"]
        ).min(),
    )
    seed_compare = selected_seeds.merge(
        baseline_seeds, on="seed", suffixes=("_v3", "_v1")
    )
    seed_broad = int(
        (
            (
                seed_compare["legacy_rank_ic_mean_v3"]
                >= seed_compare["legacy_rank_ic_mean_v1"]
            )
            & (
                seed_compare["exec_rank_ic_mean_v3"]
                >= seed_compare["exec_rank_ic_mean_v1"]
            )
        ).sum()
    )
    perturb_index = perturbations.set_index("perturbation")
    shuffle_legacy_drop = (
        float(perturb_index.loc["none", "legacy_rank_ic_mean"])
        - float(perturb_index.loc["shuffle_history", "legacy_rank_ic_mean"])
    )
    shuffle_exec_drop = (
        float(perturb_index.loc["none", "exec_rank_ic_mean"])
        - float(perturb_index.loc["shuffle_history", "exec_rank_ic_mean"])
    )
    standard = backtest["standard_cost"]
    baseline_standard = baseline_backtest["standard_cost"]
    all_shards_complete = len(training) == 24 and not training.isna().any().any()
    gates = [
        (
            "Legacy Rank IC",
            selected_metrics["legacy_rank_ic_mean"] >= V1_LEGACY_IC + 0.002,
            fmt(selected_metrics["legacy_rank_ic_mean"]),
            ">= 0.069594",
        ),
        (
            "Executable Rank IC",
            selected_metrics["exec_rank_ic_mean"] >= V1_EXEC_IC + 0.002,
            fmt(selected_metrics["exec_rank_ic_mean"]),
            ">= 0.064038",
        ),
        (
            "Legacy ICIR",
            selected_metrics["legacy_rank_ic_ir"] >= V1_LEGACY_ICIR,
            fmt(selected_metrics["legacy_rank_ic_ir"]),
            ">= 0.505329",
        ),
        (
            "Executable ICIR",
            selected_metrics["exec_rank_ic_ir"] >= V1_EXEC_ICIR,
            fmt(selected_metrics["exec_rank_ic_ir"]),
            ">= 0.463411",
        ),
        (
            "年度稳定性",
            int(both_not_lower.sum()) >= 3,
            f"{int(both_not_lower.sum())}/4",
            ">= 3/4",
        ),
        (
            "年度尾部差",
            worst_year_delta >= -0.003,
            fmt(worst_year_delta),
            ">= -0.003",
        ),
        (
            "Legacy L10-L1",
            selected_metrics["legacy_rank_l10_minus_l1"]
            >= baseline_metrics["legacy_rank_l10_minus_l1"],
            fmt(selected_metrics["legacy_rank_l10_minus_l1"]),
            f">= {fmt(baseline_metrics['legacy_rank_l10_minus_l1'])}",
        ),
        (
            "Executable L10-L1",
            selected_metrics["exec_rank_l10_minus_l1"]
            >= baseline_metrics["exec_rank_l10_minus_l1"],
            fmt(selected_metrics["exec_rank_l10_minus_l1"]),
            f">= {fmt(baseline_metrics['exec_rank_l10_minus_l1'])}",
        ),
        (
            "标准成本 Sharpe",
            standard["sharpe_ratio"] >= baseline_standard["sharpe_ratio"],
            fmt(standard["sharpe_ratio"], 3),
            f">= {fmt(baseline_standard['sharpe_ratio'], 3)}",
        ),
        (
            "最大回撤",
            standard["max_drawdown"] >= baseline_standard["max_drawdown"],
            pct(standard["max_drawdown"]),
            f">= {pct(baseline_standard['max_drawdown'])}",
        ),
        (
            "Seed 稳定性",
            all_shards_complete and seed_broad >= 2,
            f"24/24 shards; {seed_broad}/3 seeds jointly >= V1",
            "24/24 and >= 2/3",
        ),
        (
            "时序有效性",
            shuffle_legacy_drop >= 0.002 and shuffle_exec_drop >= 0.002,
            (
                f"shuffle drop Legacy={fmt(shuffle_legacy_drop)}, "
                f"Exec={fmt(shuffle_exec_drop)}"
            ),
            "both >= 0.002",
        ),
        (
            "工程稳定性",
            all_shards_complete
            and float(training["gpu_peak_memory_gib"].max()) < 80.0,
            (
                f"peak={fmt(training['gpu_peak_memory_gib'].max(), 3)} GiB; "
                f"rows/s={fmt(training['train_rows_per_second'].mean(), 0)}"
            ),
            "24/24 finite; peak < 80 GiB",
        ),
    ]
    all_gates_pass = all(item[1] for item in gates)

    integrity_rows = []
    for model in ("lstm", "gru"):
        for seed in (42, 1042, 10042):
            for fold in (2022, 2023, 2024, 2025):
                shard = training_root / model / f"seed={seed}" / f"fold={fold}"
                metadata = json.loads((shard / "metadata.json").read_text())
                success = json.loads((shard / "_SUCCESS.json").read_text())
                signature = metadata["signature"]
                integrity_rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "test_year": fold,
                        "signature_hash": signature["signature_hash"],
                        "code_hash": signature["code_hash"],
                        "config_hash": signature["config_hash"],
                        "dataset_manifest_hash": signature[
                            "dataset_manifest_hash"
                        ],
                        "fold_manifest_hash": signature["fold_manifest_hash"],
                        "sequence_manifest_hash": signature[
                            "sequence_manifest_hash"
                        ],
                        "feature_hash": signature["output_feature_hash"],
                        "checkpoint_hash": success["model_hash"],
                        "prediction_hash": success["prediction_hash"],
                    }
                )
    integrity = pd.DataFrame(integrity_rows)
    if len(integrity) != 24:
        raise ValueError("training shard integrity inventory is incomplete")
    raw_root = args.report_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    integrity_path = raw_root / "training_shard_integrity.csv"
    integrity.to_csv(integrity_path, index=False)
    code_hashes = sorted(integrity["code_hash"].unique())

    draw_figures(
        args.report_root,
        model_summary,
        yearly,
        ranking,
        perturbations,
        deciles,
        actual_return_deciles,
        backtest_analysis,
    )
    sources = [
        ("plan.md", args.plan_path),
        ("experiment_matrix.csv", args.plan_path.parent / "experiment_matrix.csv"),
        ("sequence_manifest.json", args.sequence_manifest),
        ("formal_controller_manifest.json", args.formal_run_root / "controller_manifest.json"),
        ("postprocess_controller_manifest.json", args.postprocess_run_root / "controller_manifest.json"),
        ("backtest_controller_manifest.json", args.backtest_run_root / "controller_manifest.json"),
        ("architecture_selection.json", args.postprocess_root / "architecture_selection.json"),
        ("validation_architecture_ranking.csv", args.postprocess_root / "validation_architecture_ranking.csv"),
        ("model_summary.csv", evaluation / "model_summary.csv"),
        ("training_diagnostics.csv", evaluation / "training_diagnostics.csv"),
        ("lstm_metrics.json", evaluation / "lstm/ensemble/metrics.json"),
        ("gru_metrics.json", evaluation / "gru/ensemble/metrics.json"),
        ("lstm_yearly_metrics.csv", evaluation / "lstm/ensemble/yearly_metrics.csv"),
        ("gru_yearly_metrics.csv", evaluation / "gru/ensemble/yearly_metrics.csv"),
        ("lstm_seed_metrics.csv", evaluation / "lstm/ensemble/seed_metrics.csv"),
        ("gru_seed_metrics.csv", evaluation / "gru/ensemble/seed_metrics.csv"),
        (
            "mlp_v1_decile_metrics.csv",
            args.baseline_root
            / "corrected_raw/ensemble_seed42_1042_10042/decile_metrics.csv",
        ),
        ("lstm_decile_metrics.csv", evaluation / "lstm/ensemble/decile_metrics.csv"),
        ("gru_decile_metrics.csv", evaluation / "gru/ensemble/decile_metrics.csv"),
        (
            "mlp_v1_actual_return_decile_metrics.csv",
            args.baseline_root
            / "corrected_raw/corrected_analysis"
            / "actual_return_decile_metrics.csv",
        ),
        (
            "lstm_actual_return_decile_metrics.csv",
            evaluation / "lstm/ensemble/actual_return_decile_metrics.csv",
        ),
        (
            "gru_actual_return_decile_metrics.csv",
            evaluation / "gru/ensemble/actual_return_decile_metrics.csv",
        ),
        ("perturbation_summary.csv", args.postprocess_root / "temporal_perturbation_analysis/perturbation_summary.csv"),
        ("backtest_summary.json", backtest_analysis / "summary.json"),
        ("backtest_annual_metrics.csv", backtest_analysis / "annual_metrics.csv"),
        ("backtest_phase_metrics.csv", backtest_analysis / "phase_metrics.csv"),
        ("backtest_execution_summary.csv", backtest_analysis / "execution_summary.csv"),
        ("training_shard_integrity.csv", integrity_path),
    ]
    artifact_index = copy_artifacts(sources, args.report_root / "raw")

    overall_rows = []
    for model in ("mlp_v1", "lstm", "gru"):
        item = metrics[model]
        overall_rows.append(
            [
                model,
                fmt(item["legacy_rank_ic_mean"]),
                fmt(item["exec_rank_ic_mean"]),
                fmt(item["legacy_rank_ic_ir"], 3),
                fmt(item["exec_rank_ic_ir"], 3),
                fmt(item["legacy_rank_l10_minus_l1"]),
                fmt(item["exec_rank_l10_minus_l1"]),
            ]
        )
    year_rows = []
    for _, row in yearly_compare.iterrows():
        year_rows.append(
            [
                int(row["test_year"]),
                fmt(row["legacy_rank_ic_mean_v1"]),
                fmt(row["legacy_rank_ic_mean_v3"]),
                fmt(row["exec_rank_ic_mean_v1"]),
                fmt(row["exec_rank_ic_mean_v3"]),
                "PASS" if (
                    row["legacy_rank_ic_mean_v3"]
                    >= row["legacy_rank_ic_mean_v1"]
                    and row["exec_rank_ic_mean_v3"]
                    >= row["exec_rank_ic_mean_v1"]
                ) else "FAIL",
            ]
        )
    perturb_rows = [
        [
            row["perturbation"],
            fmt(row["legacy_rank_ic_mean"]),
            fmt(row["exec_rank_ic_mean"]),
            fmt(row.get("legacy_rank_ic_mean_delta_vs_none")),
            fmt(row.get("exec_rank_ic_mean_delta_vs_none")),
        ]
        for _, row in perturbations.iterrows()
    ]
    decile_detail_tables = {}
    decile_summary_rows = []
    for model in ("mlp_v1", "lstm", "gru"):
        frame = deciles[model]
        decile_detail_tables[model] = markdown_table(
            [
                "Layer",
                "Pred mean",
                "Legacy rank",
                "Exec rank",
                "Legacy 5D return",
                "Exec 5D return",
            ],
            [
                [
                    f"L{int(row['decile'])}",
                    fmt(row["prediction_mean"]),
                    fmt(row["legacy_rank_mean"]),
                    fmt(row["exec_rank_mean"]),
                    pct(row["legacy_return_mean"], 3),
                    pct(row["exec_return_mean"], 3),
                ]
                for _, row in frame.iterrows()
            ],
        )
        first = frame.iloc[0]
        last = frame.iloc[-1]
        decile_summary_rows.append(
            [
                model,
                f"{monotonic_steps(frame, 'legacy_rank_mean')}/9",
                f"{monotonic_steps(frame, 'exec_rank_mean')}/9",
                f"{monotonic_steps(frame, 'legacy_return_mean')}/9",
                f"{monotonic_steps(frame, 'exec_return_mean')}/9",
                fmt(last["legacy_rank_mean"] - first["legacy_rank_mean"]),
                fmt(last["exec_rank_mean"] - first["exec_rank_mean"]),
                pct(last["legacy_return_mean"] - first["legacy_return_mean"], 3),
                pct(last["exec_return_mean"] - first["exec_return_mean"], 3),
            ]
        )
    actual_return_summary_rows = []
    for model in ("mlp_v1", "lstm", "gru"):
        for target_type in ("legacy", "executable"):
            current = actual_return_deciles[model]
            current = current[
                current["target_type"].eq(target_type)
            ].sort_values("return_decile")
            peak = current.loc[current["pred_rank_mean"].idxmax()]
            nonpositive = current[
                current["within_rank_ic_mean"] <= 0
            ]
            zero_cross = (
                f"L{int(nonpositive.iloc[0]['return_decile'])}"
                if len(nonpositive)
                else "none"
            )
            actual_return_summary_rows.append(
                [
                    model,
                    target_type,
                    f"L{int(peak['return_decile'])}",
                    fmt(peak["pred_rank_mean"]),
                    fmt(current.iloc[-1]["pred_rank_mean"]),
                    zero_cross,
                    fmt(current.iloc[0]["within_rank_ic_mean"]),
                    fmt(current.iloc[-1]["within_rank_ic_mean"]),
                ]
            )
    selected_actual = actual_return_deciles[selected]
    selected_actual_rows = []
    selected_legacy = selected_actual[
        selected_actual["target_type"].eq("legacy")
    ].set_index("return_decile")
    selected_exec = selected_actual[
        selected_actual["target_type"].eq("executable")
    ].set_index("return_decile")
    for layer in range(1, 11):
        legacy = selected_legacy.loc[layer]
        executable = selected_exec.loc[layer]
        selected_actual_rows.append(
            [
                f"L{layer}",
                pct(legacy["actual_return_mean"], 3),
                fmt(legacy["pred_rank_mean"]),
                fmt(legacy["within_rank_ic_mean"]),
                pct(legacy["within_rank_ic_win_rate"], 2),
                pct(executable["actual_return_mean"], 3),
                fmt(executable["pred_rank_mean"]),
                fmt(executable["within_rank_ic_mean"]),
                pct(executable["within_rank_ic_win_rate"], 2),
            ]
        )
    gate_rows = [
        [name, "PASS" if passed else "FAIL", observed, requirement]
        for name, passed, observed, requirement in gates
    ]
    ranking_rows = [
        [
            row["model"],
            fmt(row["validation_legacy_rank_ic"]),
            fmt(row["validation_exec_rank_ic"]),
            fmt(row["validation_smooth_l1"]),
            fmt(row["train_seconds"], 1),
        ]
        for _, row in ranking.iterrows()
    ]
    annual = pd.read_csv(backtest_analysis / "annual_metrics.csv")
    annual = annual[annual["scenario"] == "standard_cost"]
    annual_rows = [
        [
            int(row["year"]),
            pct(row["return"]),
            fmt(row["sharpe"], 3),
            pct(row["max_drawdown"]),
        ]
        for _, row in annual.iterrows()
    ]

    conclusion = (
        f"`{selected.upper()}` 通过全部升级门禁，可申请替换 V1 baseline。"
        if all_gates_pass
        else (
            f"`{selected.upper()}` 未通过全部升级门禁，本轮应保留为研究模型，"
            "不替换 CSM-MLP-V1 baseline。"
        )
    )
    report = f"""# CSM-V3 LSTM / GRU 训练、测试与指标分析最终报告

生成时间：`{datetime.now(timezone.utc).isoformat()}`

## 1. 最终结论

{conclusion}

本轮严格使用 `CSM-MLP-DATA-V1` 的 564 维输入，固定回看 20 个观测日；
V2 HOLD 日内数据未参与训练、选型、测试或回测。架构选择只读取 validation，
正式 OOS 结果没有用于回头调参。

## 2. Validation-only 架构选择

{markdown_table(
    ["Model", "Val Legacy IC", "Val Exec IC", "Val Smooth L1", "Train seconds"],
    ranking_rows,
)}

选中架构：`{selected.upper()}`。

![Validation architecture ranking](figures/validation_architecture_ranking.png)

## 3. 2022-2025 OOS 总体指标

{markdown_table(
    ["Model", "Legacy IC", "Exec IC", "Legacy ICIR", "Exec ICIR", "Legacy L10-L1", "Exec L10-L1"],
    overall_rows,
)}

![Overall Rank IC](figures/overall_rank_ic.png)

## 4. 年度稳定性

{markdown_table(
    ["Year", "V1 Legacy", "V3 Legacy", "V1 Exec", "V3 Exec", "Both >= V1"],
    year_rows,
)}

![Yearly Rank IC](figures/yearly_rank_ic.png)

## 5. 十层分层指标

每天按 raw ensemble prediction 从低到高分为 L1-L10，再对交易日汇总。Rank
列是该预测层内实际 5 日标签 rank 的均值；return 列是该层实际 5 日收益均值。

{markdown_table(
    [
        "Model",
        "Legacy rank mono",
        "Exec rank mono",
        "Legacy return mono",
        "Exec return mono",
        "Legacy rank L10-L1",
        "Exec rank L10-L1",
        "Legacy return L10-L1",
        "Exec return L10-L1",
    ],
    decile_summary_rows,
)}

![Ten-layer profiles](figures/decile_profiles.png)

### 5.1 CSM-MLP-V1

{decile_detail_tables["mlp_v1"]}

### 5.2 CSM-V3-LSTM

{decile_detail_tables["lstm"]}

### 5.3 CSM-V3-GRU

{decile_detail_tables["gru"]}

GRU 的 Legacy/Executable rank 均为 `9/9` 单调上升；实际收益在
L6→L7 有一次局部回落，因此两种 return 均为 `8/9` 单调。高分层没有整体反转，
但完整分层仍未弥补总体 IC 和组合回测相对 V1 的劣势。

### 5.4 按实际收益分层：Prediction Rank 与层内 Rank IC

本节使用与 V1 报告相同的反向口径：每天先按实际 5 日收益从低到高划分
L1-L10，再观察每个实际收益层的平均 prediction percentile rank，以及该层内部
prediction 与实际收益的 Spearman Rank IC。Rank IC 误差棒为逐日均值的
`±1 SEM`。

{markdown_table(
    [
        "Model",
        "Target",
        "Peak pred layer",
        "Peak pred rank",
        "L10 pred rank",
        "IC first <= 0",
        "L1 within IC",
        "L10 within IC",
    ],
    actual_return_summary_rows,
)}

![Prediction rank by realized-return decile](figures/actual_return_decile_pred_rank.png)

![Within-decile Rank IC by realized-return decile](figures/actual_return_decile_rank_ic.png)

选中模型 `{selected.upper()}` 的逐层指标：

{markdown_table(
    [
        "Return layer",
        "Legacy return",
        "Legacy pred rank",
        "Legacy within IC",
        "Legacy IC win",
        "Exec return",
        "Exec pred rank",
        "Exec within IC",
        "Exec IC win",
    ],
    selected_actual_rows,
)}

该诊断直接回答“模型是否给最高实际收益组更高分”。Pred rank 若在中间层达峰、
随后在 L10 回落，且层内 IC 在高收益层转负，就表示模型对最强赢家存在顶部饱和或
局部反转；这与全横截面 Rank IC 为正并不矛盾。

## 6. 时序有效性诊断

扰动只用于解释模型是否使用历史，不参与模型选择。`current_only` 仅保留当前日；
`shuffle_history` 打乱前 19 日但保持当前日不变；`mask_earliest_10` 遮蔽最早 10 日。

{markdown_table(
    ["Perturbation", "Legacy IC", "Exec IC", "Legacy delta", "Exec delta"],
    perturb_rows,
)}

![Temporal perturbations](figures/temporal_perturbations.png)

## 7. Top30 / Bottom6 / 5D 回测

执行口径与 V1 一致：五个 offset 等资金组合，T 日信号、T+1 开盘成交，买入
5bp、卖出 15bp、双边各 10bp slippage，并执行 ST、停牌、新股、流动性、
涨跌停、现金和 100 股整数手约束。

{markdown_table(
    ["Scenario", "Final NAV", "Annual return", "Volatility", "Sharpe", "Max drawdown"],
    [
        [
            "V3 standard cost",
            fmt(standard["final_nav"], 4),
            pct(standard["annual_return"]),
            pct(standard["annual_volatility"]),
            fmt(standard["sharpe_ratio"], 3),
            pct(standard["max_drawdown"]),
        ],
        [
            "V1 standard cost",
            fmt(baseline_standard["final_nav"], 4),
            pct(baseline_standard["annual_return"]),
            pct(baseline_standard["annual_volatility"]),
            fmt(baseline_standard["sharpe_ratio"], 3),
            pct(baseline_standard["max_drawdown"]),
        ],
    ],
)}

{markdown_table(["Year", "Return", "Sharpe", "Max drawdown"], annual_rows)}

![NAV and drawdown](figures/top30_bottom6_nav_drawdown.png)

![Annual returns](figures/top30_bottom6_annual_returns.png)

![Offset sensitivity](figures/top30_bottom6_offset_sensitivity.png)

## 8. 升级门禁

{markdown_table(["Gate", "Result", "Observed", "Requirement"], gate_rows)}

综合结果：`{"PASS" if all_gates_pass else "FAIL"}`。

其中 Seed 稳定性的可执行判定为：24/24 shard 全部完成，且至少 2/3 个 V3
对应 seed 的 Legacy/Executable IC 同时不低于 V1 同 seed；时序有效性的可执行
判定为打乱历史后双 IC 均至少下降 `0.002`。这两个数值化判定用于落实方案中的
定性要求，不参与训练或架构选择。

## 9. 训练效率与资源

- GPU worker：`1204591`，平台类型 `NVIDIA-B40`，实际 4 x
  `NVIDIA RTX PRO 6000 Blackwell Server Edition`。
- CPU worker：`1204604`，48 CPU / 200 GiB，用于序列索引与回测。
- 正式并发：4 个 GPU queue；分片 `(model, seed, fold)`，共 24 个。
- 特征：564，hash
  `a41ad6527a41046ce9a83cc570c241dc2c91371bdc8d90c47a55584861e07828`。
- Target：`legacy_label_rank_5d`；loss：日期等权 MSE。
- Seeds：`42 / 1042 / 10042`；fold：`2022 / 2023 / 2024 / 2025`。
- 平均训练吞吐：`{fmt(training["train_rows_per_second"].mean(), 0)}` rows/s。
- 峰值显存：`{fmt(training["gpu_peak_memory_gib"].max(), 3)}` GiB。
- 参数量：LSTM `456,513`；GRU `461,697`；V1 MLP `455,425`。
- 训练代码 hash：`{", ".join(code_hashes)}`。

## 10. 数据与实验边界

- Fold 合同：6 年 train + 1 年 validation + 1 年 test，无 final refit。
- Checkpoint：对应 fold 的 validation Legacy Rank IC 最优。
- OOS：仅 2022-2025；不能据此推断更长周期稳定性。
- 5 日标签相邻日期重叠；未经 HAC 或区块 bootstrap 的普通 IID 显著性不作为证据。
- V2 日内特征版本保持 HOLD，未被间接读取。
- 历史序列不足 20 日时使用实际长度，不前向填充、不跨股票、不使用未来数据。

## 11. 审计索引

本报告附带 `{len(artifact_index)}` 个小型关键原始文件的快照与 SHA256：

- [原始证据索引](raw/artifact_index.csv)
- [冻结训练方案](raw/plan.md)
- [冻结实验矩阵](raw/experiment_matrix.csv)
- [架构选型记录](raw/architecture_selection.json)
- [总体模型指标](raw/model_summary.csv)
- [逐 shard 训练诊断](raw/training_diagnostics.csv)
- [逐 shard 完整性清单](raw/training_shard_integrity.csv)
- [V1 十层分层原始指标](raw/mlp_v1_decile_metrics.csv)
- [LSTM 十层分层原始指标](raw/lstm_decile_metrics.csv)
- [GRU 十层分层原始指标](raw/gru_decile_metrics.csv)
- [V1 实际收益分层汇总](raw/mlp_v1_actual_return_decile_metrics.csv)
- [LSTM 实际收益分层汇总](raw/lstm_actual_return_decile_metrics.csv)
- [GRU 实际收益分层汇总](raw/gru_actual_return_decile_metrics.csv)
- [时序扰动汇总](raw/perturbation_summary.csv)
- [回测汇总](raw/backtest_summary.json)
- [正式训练控制器记录](raw/formal_controller_manifest.json)

大体积 checkpoint、逐行 prediction 和回测持仓明细保留在远端正式输出目录，
未复制进报告目录；其来源路径记录在原始证据索引中。
"""
    report_path = args.report_root / "CSM-V3_LSTM_GRU_最终报告.md"
    report_path.write_text(report)
    success = {
        "status": "PASS",
        "selected_model": selected,
        "baseline_upgrade_gate": "PASS" if all_gates_pass else "FAIL",
        "report_hash": sha256_file(report_path),
        "artifact_index_hash": sha256_file(
            args.report_root / "raw" / "artifact_index.csv"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.report_root / "_REPORT_SUCCESS.json", success)
    print(json.dumps(success, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
