#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def portfolio_metrics(nav: pd.Series) -> dict[str, float | int]:
    nav = nav.sort_index().astype(float)
    daily = nav.pct_change().fillna(0.0)
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    annual_return = (
        (1.0 + total_return) ** (1.0 / years) - 1.0
        if years > 0 and total_return > -1
        else -1.0
    )
    annual_volatility = float(daily.std() * math.sqrt(252))
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    trough_date = drawdown.idxmin()
    peak_date = nav.loc[:trough_date].idxmax()
    peak_nav = float(nav.loc[peak_date])
    recovered = nav.loc[trough_date:]
    recovered = recovered[recovered >= peak_nav]
    recovery_date = recovered.index[0] if len(recovered) else None
    downside = daily[daily < 0]
    downside_volatility = (
        float(downside.std() * math.sqrt(252))
        if len(downside) > 1
        else annual_volatility
    )
    return {
        "start_date": str(nav.index.min().date()),
        "end_date": str(nav.index.max().date()),
        "trading_days": int(len(nav)),
        "final_nav": float(nav.iloc[-1]),
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": (
            annual_return / annual_volatility
            if annual_volatility > 0
            else 0.0
        ),
        "sortino_ratio": (
            annual_return / downside_volatility
            if downside_volatility > 0
            else 0.0
        ),
        "max_drawdown": float(drawdown.min()),
        "max_drawdown_peak_date": str(peak_date.date()),
        "max_drawdown_trough_date": str(trough_date.date()),
        "max_drawdown_recovery_date": (
            str(recovery_date.date()) if recovery_date is not None else None
        ),
        "calmar_ratio": (
            annual_return / abs(float(drawdown.min()))
            if drawdown.min() < 0
            else 0.0
        ),
        "daily_win_rate": float((daily > 0).mean()),
    }


def load_scenario(
    root: Path,
    phases: list[int],
    top_k: int,
    drop_n: int,
    *,
    derive_zero_cost: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nav_parts = []
    phase_rows = []
    execution_rows = []
    for phase in phases:
        path = root / f"top{top_k}_drop{drop_n}_equal_phase{phase}"
        config = json.loads((path / "config.json").read_text())
        metrics = json.loads((path / "metrics.json").read_text())
        if config["drop_rule"] != "bottom_n":
            raise ValueError(f"phase={phase}: unexpected drop rule")
        if int(config["top_k"]) != top_k or int(config["drop_n"]) != drop_n:
            raise ValueError(f"phase={phase}: strategy config mismatch")
        nav = pd.read_parquet(path / "nav.parquet").reset_index()
        if "date" not in nav.columns:
            nav = nav.rename(columns={nav.columns[0]: "date"})
        nav["date"] = pd.to_datetime(nav["date"], errors="raise")
        nav = nav.set_index("date").sort_index()
        diagnostics = pd.read_parquet(path / "diagnostics.parquet")
        if derive_zero_cost:
            gross = diagnostics[["trade_date", "daily_return"]].copy()
            gross["date"] = pd.to_datetime(
                gross["trade_date"].astype(str), errors="raise"
            )
            gross = gross.set_index("date").sort_index()
            if not gross.index.equals(nav.index):
                raise ValueError(
                    f"phase={phase}: diagnostics and NAV dates differ"
                )
            nav["nav"] = (1.0 + gross["daily_return"]).cumprod()
        nav_parts.append(nav["nav"].rename(f"phase_{phase}"))
        if derive_zero_cost:
            phase_metric = portfolio_metrics(nav["nav"])
            phase_metric.update(
                {
                    "avg_turnover": metrics["avg_turnover"],
                    "avg_holdings": metrics["avg_holdings"],
                    "avg_cash_weight": metrics["avg_cash_weight"],
                    "n_optimized": metrics["n_optimized"],
                    "n_skipped": metrics["n_skipped"],
                    "total_transaction_cost": 0.0,
                    "total_fee": 0.0,
                    "total_slippage": 0.0,
                }
            )
            phase_rows.append({"phase": phase, **phase_metric})
        else:
            phase_rows.append({"phase": phase, **metrics})

        decisions = pd.read_parquet(path / "rebalance_decisions.parquet")
        post_initial = decisions.iloc[1:]
        if not post_initial.empty:
            if not post_initial["dropped_count"].eq(drop_n).all():
                raise ValueError(f"phase={phase}: did not always drop {drop_n}")
            if not decisions["selected_count"].eq(top_k).all():
                raise ValueError(f"phase={phase}: target holdings mismatch")
        trades = pd.read_parquet(path / "trades.parquet")
        holdings = pd.read_parquet(path / "actual_holdings.parquet")
        noncash = holdings[holdings["ts_code"] != "__CASH__"]
        actual_counts = noncash.groupby("trade_date").size()
        blocked = trades["blocked_reason"].fillna("")
        execution_rows.append(
            {
                "phase": phase,
                "rebalance_count": len(decisions),
                "normal_rebalance_count": len(post_initial),
                "mean_added_after_initial": (
                    float(post_initial["added_count"].mean())
                    if len(post_initial)
                    else float("nan")
                ),
                "mean_dropped_after_initial": (
                    float(post_initial["dropped_count"].mean())
                    if len(post_initial)
                    else float("nan")
                ),
                "daily_turnover_mean": float(
                    diagnostics["turnover"].mean()
                ),
                "rebalance_day_turnover_mean": float(
                    diagnostics.loc[
                        diagnostics["turnover"] > 0, "turnover"
                    ].mean()
                ),
                "annualized_turnover": float(
                    diagnostics["turnover"].mean() * 252
                ),
                "actual_holdings_mean": float(actual_counts.mean()),
                "actual_holdings_min": int(actual_counts.min()),
                "actual_holdings_max": int(actual_counts.max()),
                "actual_holdings_below_target_day_rate": float(
                    (actual_counts < top_k).mean()
                ),
                "actual_holdings_above_target_day_rate": float(
                    (actual_counts > top_k).mean()
                ),
                "cash_weight_p95": float(
                    diagnostics["cash_weight"].quantile(0.95)
                ),
                "cash_weight_max": float(diagnostics["cash_weight"].max()),
                "trade_record_count": len(trades),
                "blocked_or_rounded_trade_count": int((blocked != "").sum()),
                "buy_blocked_or_rounded_count": int(
                    blocked.eq("buy_blocked_or_rounded_to_zero").sum()
                ),
                "buy_rounded_down_count": int(
                    blocked.eq("buy_rounded_down").sum()
                ),
                "sell_blocked_count": int(
                    blocked.eq("sell_blocked_by_limit_or_suspension").sum()
                ),
            }
        )
    nav_frame = pd.concat(nav_parts, axis=1).sort_index()
    if nav_frame.isna().any().any():
        raise ValueError(f"NAV dates are not aligned under {root}")
    nav_frame["equal_sleeve_nav"] = nav_frame.mean(axis=1)
    return (
        nav_frame,
        pd.DataFrame(phase_rows).sort_values("phase"),
        pd.DataFrame(execution_rows).sort_values("phase"),
    )


def annual_metrics(nav: pd.Series) -> pd.DataFrame:
    daily = nav.sort_index().pct_change().fillna(0.0)
    rows = []
    for year, returns in daily.groupby(daily.index.year):
        year_nav = (1.0 + returns).cumprod()
        drawdown = year_nav / year_nav.cummax() - 1.0
        annual_return = float(year_nav.iloc[-1] - 1.0)
        annual_volatility = float(returns.std() * math.sqrt(252))
        rows.append(
            {
                "year": int(year),
                "return": annual_return,
                "annual_volatility": annual_volatility,
                "sharpe": (
                    annual_return / annual_volatility
                    if annual_volatility > 0
                    else 0.0
                ),
                "max_drawdown": float(drawdown.min()),
                "win_rate": float((returns > 0).mean()),
                "trading_days": int(len(returns)),
            }
        )
    return pd.DataFrame(rows)


def subperiod_metrics(nav: pd.Series) -> pd.DataFrame:
    rows = []
    for start_year in sorted(set(nav.index.year)):
        current = nav[nav.index.year >= start_year]
        if len(current) < 2:
            continue
        metrics = portfolio_metrics(current / current.iloc[0])
        rows.append({"start_year": int(start_year), **metrics})
    return pd.DataFrame(rows)


def draw_plots(
    output: Path,
    standard_nav: pd.DataFrame,
    zero_nav: pd.DataFrame,
    annual: pd.DataFrame,
    phase_metrics: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 9,
        }
    )
    combined = pd.DataFrame(
        {
            "standard_cost": standard_nav["equal_sleeve_nav"],
            "zero_cost": zero_nav["equal_sleeve_nav"],
        }
    )
    figure, axes = plt.subplots(2, 1, figsize=(10.5, 6.5), sharex=True)
    for column, color in [
        ("standard_cost", "#4c78a8"),
        ("zero_cost", "#f58518"),
    ]:
        axes[0].plot(
            combined.index,
            combined[column],
            label=column,
            color=color,
            linewidth=1.7,
        )
        drawdown = combined[column] / combined[column].cummax() - 1.0
        axes[1].plot(
            combined.index,
            drawdown,
            label=column,
            color=color,
            linewidth=1.3,
        )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NAV, log scale")
    axes[0].set_title("Top30 Bottom6: equal-sleeve portfolio")
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_xlabel("Date")
    axes[1].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "nav_and_drawdown.png", bbox_inches="tight")
    plt.close(figure)

    pivot = annual.pivot(index="year", columns="scenario", values="return")
    figure, ax = plt.subplots(figsize=(10.2, 4.2))
    x = np.arange(len(pivot))
    width = 0.36
    ax.bar(
        x - width / 2,
        pivot["standard_cost"],
        width,
        label="standard cost",
        color="#4c78a8",
    )
    ax.bar(
        x + width / 2,
        pivot["zero_cost"],
        width,
        label="zero cost",
        color="#f58518",
    )
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_xticks(x, pivot.index.astype(str))
    ax.set_ylabel("Calendar-year return")
    ax.set_title("Annual return and transaction-cost drag")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output / "annual_returns.png", bbox_inches="tight")
    plt.close(figure)

    standard = phase_metrics[phase_metrics["scenario"] == "standard_cost"]
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].bar(
        standard["phase"].astype(str),
        standard["annual_return"],
        color="#54a24b",
    )
    axes[0].set_xlabel("5-day rebalance offset")
    axes[0].set_ylabel("Annual return")
    axes[0].set_title("Offset sensitivity: annual return")
    axes[1].bar(
        standard["phase"].astype(str),
        standard["sharpe_ratio"],
        color="#b279a2",
    )
    axes[1].set_xlabel("5-day rebalance offset")
    axes[1].set_ylabel("Sharpe")
    axes[1].set_title("Offset sensitivity: Sharpe")
    figure.tight_layout()
    figure.savefig(output / "offset_sensitivity.png", bbox_inches="tight")
    plt.close(figure)


def analyze(
    standard_root: Path,
    zero_root: Path | None,
    output: Path,
    *,
    top_k: int,
    drop_n: int,
    phases: list[int],
    force: bool,
) -> dict:
    if output.exists():
        if not force:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    scenario_frames = {}
    phase_parts = []
    execution_parts = []
    combined_rows = []
    annual_parts = []
    for scenario, root, derive_zero_cost in [
        ("standard_cost", standard_root, False),
        (
            "zero_cost",
            zero_root if zero_root is not None else standard_root,
            zero_root is None,
        ),
    ]:
        nav, phase_metrics, execution = load_scenario(
            root,
            phases,
            top_k,
            drop_n,
            derive_zero_cost=derive_zero_cost,
        )
        scenario_frames[scenario] = nav
        phase_metrics.insert(0, "scenario", scenario)
        execution.insert(0, "scenario", scenario)
        phase_parts.append(phase_metrics)
        execution_parts.append(execution)
        metrics = portfolio_metrics(nav["equal_sleeve_nav"])
        combined_rows.append({"scenario": scenario, **metrics})
        yearly = annual_metrics(nav["equal_sleeve_nav"])
        yearly.insert(0, "scenario", scenario)
        annual_parts.append(yearly)
        nav.to_parquet(output / f"{scenario}_nav.parquet")

    phase_metrics = pd.concat(phase_parts, ignore_index=True)
    execution = pd.concat(execution_parts, ignore_index=True)
    combined = pd.DataFrame(combined_rows)
    annual = pd.concat(annual_parts, ignore_index=True)
    subperiod = subperiod_metrics(
        scenario_frames["standard_cost"]["equal_sleeve_nav"]
    )
    standard = combined.set_index("scenario").loc["standard_cost"]
    zero = combined.set_index("scenario").loc["zero_cost"]
    cost_drag = {
        "final_nav_drag": float(zero["final_nav"] - standard["final_nav"]),
        "total_return_drag": float(
            zero["total_return"] - standard["total_return"]
        ),
        "annual_return_drag": float(
            zero["annual_return"] - standard["annual_return"]
        ),
        "standard_to_zero_final_nav_ratio": float(
            standard["final_nav"] / zero["final_nav"]
        ),
    }
    phase_metrics.to_csv(output / "phase_metrics.csv", index=False)
    execution.to_csv(output / "execution_summary.csv", index=False)
    combined.to_csv(output / "combined_portfolio_metrics.csv", index=False)
    annual.to_csv(output / "annual_metrics.csv", index=False)
    subperiod.to_csv(output / "subperiod_metrics.csv", index=False)
    (output / "cost_drag.json").write_text(
        json.dumps(cost_drag, indent=2) + "\n"
    )
    summary = {
        "status": "PASS",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strategy": {
            "top_k": top_k,
            "drop_n": drop_n,
            "drop_rule": "bottom_n",
            "rebalance_frequency": 5,
            "phases": phases,
            "phase_aggregation": "equal-capital sleeves",
        },
        "standard_cost": combined_rows[0],
        "zero_cost": combined_rows[1],
        "cost_drag": cost_drag,
        "zero_cost_method": (
            "direct_zero_cost_backtest"
            if zero_root is not None
            else "exact_reconstruction_from_executed_holdings_daily_returns"
        ),
        "semantic_checks": {
            "all_post_initial_rebalances_drop_n": True,
            "all_targets_top_k": True,
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    draw_plots(
        output,
        scenario_frames["standard_cost"],
        scenario_frames["zero_cost"],
        annual,
        phase_metrics,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze CSM-MLP Top30 Bottom6 five-day backtests."
    )
    parser.add_argument("--standard-root", required=True, type=Path)
    parser.add_argument("--zero-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--drop-n", type=int, default=6)
    parser.add_argument("--phases", default="0,1,2,3,4")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    phases = [int(value) for value in args.phases.split(",")]
    summary = analyze(
        args.standard_root,
        args.zero_root,
        args.output,
        top_k=args.top_k,
        drop_n=args.drop_n,
        phases=phases,
        force=args.force,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
