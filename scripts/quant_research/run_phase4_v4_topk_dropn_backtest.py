from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from optimizer.run_optimizer_backtest import (
        _append_trade_records,
        _apply_board_lot,
        _apply_cash_constraint,
        _is_buy_blocked,
        _is_sell_blocked,
        _limit_threshold_for,
        _should_rebalance,
        load_list_dates,
        load_market_trading_calendar,
        load_year_bars_with_liquidity_warmup,
        validate_prediction_frame,
    )
except ModuleNotFoundError:

    def load_year_bars(bars_dir: str, year: int) -> pd.DataFrame:
        wide_dir = Path(str(bars_dir).replace("daily_bars", "wide_table_daily_bars"))
        use_wide = wide_dir.exists()
        source_dir = wide_dir if use_wide else Path(bars_dir)
        year_dir = source_dir / f"year={year}"
        if not year_dir.exists():
            return pd.DataFrame()

        all_dfs = []
        base_cols = ["trade_date", "ts_code", "pct_chg", "close", "open", "pre_close", "amount", "vol"]
        extra_cols = ["st_stock", "star_st_stock", "is_suspect"] if use_wide else []
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            for path in sorted(month_dir.glob("*.parquet")):
                df = pd.read_parquet(path)
                cols = [col for col in base_cols + extra_cols if col in df.columns]
                all_dfs.append(df[cols])
        if not all_dfs:
            return pd.DataFrame()

        full = pd.concat(all_dfs, ignore_index=True)
        full["ret"] = full["pct_chg"] / 100.0
        full["trade_date"] = full["trade_date"].astype(int)
        full["ret"] = full["ret"].clip(lower=-0.35, upper=0.6)
        full["gap_ret"] = np.where(
            (full["pre_close"].notna())
            & (full["pre_close"] > 0)
            & (full["open"].notna())
            & (full["open"] > 0),
            (full["open"] - full["pre_close"]) / full["pre_close"],
            0.0,
        )
        full["intraday_ret"] = np.where(
            (full["open"].notna())
            & (full["open"] > 0)
            & (full["close"].notna())
            & (full["close"] > 0),
            (full["close"] - full["open"]) / full["open"],
            0.0,
        )
        full["gap_ret"] = full["gap_ret"].clip(lower=-0.35, upper=0.6)
        full["intraday_ret"] = full["intraday_ret"].clip(lower=-0.35, upper=0.6)
        full["open_gap_pct"] = full["gap_ret"] * 100.0
        full = full.sort_values(["ts_code", "trade_date"])
        full["avg_amount_20d"] = full.groupby("ts_code")["amount"].transform(
            lambda values: values.rolling(20, min_periods=10).mean()
        )
        if "st_stock" in full.columns and "star_st_stock" in full.columns:
            full["is_st"] = ((full["st_stock"] == 1) | (full["star_st_stock"] == 1)).astype(int)
        elif "st_stock" in full.columns:
            full["is_st"] = (full["st_stock"] == 1).astype(int)
        else:
            full["is_st"] = 0
        if "is_suspect" not in full.columns:
            full["is_suspect"] = 0
        return full

    def load_year_bars_with_liquidity_warmup(
        bars_dir: str,
        year: int,
        lookback: int = 20,
        min_periods: int = 10,
    ) -> pd.DataFrame:
        current = load_year_bars(bars_dir, year)
        if current.empty or lookback <= 1:
            return current
        previous = load_year_bars(bars_dir, year - 1)
        if previous.empty:
            return current
        previous = (
            previous.sort_values(["ts_code", "trade_date"])
            .groupby("ts_code", sort=False)
            .tail(lookback - 1)
        )
        combined = pd.concat([previous, current], ignore_index=True)
        combined = combined.sort_values(["ts_code", "trade_date"])
        combined["avg_amount_20d"] = combined.groupby("ts_code")["amount"].transform(
            lambda values: values.rolling(lookback, min_periods=min_periods).mean()
        )
        return combined[combined["trade_date"] // 10000 == year].copy()

    def load_market_trading_calendar(bars_dir: str) -> pd.DatetimeIndex:
        wide_dir = Path(str(bars_dir).replace("daily_bars", "wide_table_daily_bars"))
        source_dir = wide_dir if wide_dir.exists() else Path(bars_dir)
        files = sorted(source_dir.glob("year=*/month=*/*.parquet"))
        if not files:
            files = sorted(source_dir.glob("**/*.parquet"))
        dates = pd.to_datetime(
            pd.Series([path.stem for path in files], dtype="string"),
            format="%Y%m%d",
            errors="coerce",
        ).dropna()
        return pd.DatetimeIndex(dates.unique()).sort_values()

    def load_list_dates(bars_dir: str) -> dict[str, pd.Timestamp]:
        bars_path = Path(bars_dir).expanduser().resolve()
        cache_key = hashlib.sha1(str(bars_path).encode("utf-8")).hexdigest()[:12]
        candidates = [
            Path.cwd() / "output" / "sharpe2_optimization" / f"derived_list_dates_{cache_key}.json",
            Path(str(bars_dir).replace("daily_bars", "wide_table_daily_bars")).parent / "list_dates.json",
            Path(bars_dir).parent / "list_dates.json",
            Path(bars_dir).parent.parent / "processd_data" / "list_dates.json",
            Path(bars_dir).parent.parent / "processed_data" / "list_dates.json",
        ]
        for path in candidates:
            if path.exists():
                raw = json.loads(path.read_text())
                return {code: pd.Timestamp(str(value)) for code, value in raw.items()}

        parquet_files = list(bars_path.glob("year=*/month=*/*.parquet"))
        if not parquet_files:
            parquet_files = list(bars_path.glob("**/*.parquet"))
        if parquet_files:
            frame = pd.read_parquet(bars_path, columns=["ts_code", "trade_date"])
            minima = frame.groupby("ts_code", sort=False)["trade_date"].min()
            first_seen = {str(code): int(trade_date) for code, trade_date in minima.items()}
            cache_path = candidates[0]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(first_seen, sort_keys=True))
            return {code: pd.Timestamp(str(trade_date)) for code, trade_date in first_seen.items()}
        return {}

    def _limit_threshold_for(instrument: str, is_st: bool = False) -> float:
        ts_code = str(instrument)
        if ts_code.startswith(("8", "92")):
            return 0.29
        if ts_code.startswith(("68", "30")):
            return 0.19
        if is_st:
            return 0.049
        return 0.095

    def _is_buy_blocked(pct_chg: float, limit: float, vol: float) -> bool:
        if pd.isna(vol) or vol <= 0:
            return True
        if pd.isna(pct_chg):
            return True
        return abs(pct_chg) >= limit

    def _is_sell_blocked(pct_chg: float, limit: float, vol: float) -> bool:
        if pd.isna(vol) or vol <= 0:
            return True
        if pd.isna(pct_chg):
            return True
        return abs(pct_chg) >= limit

    def _should_rebalance(
        day_index: int,
        last_rebalance_day_index: int | None,
        rebalance_freq: int,
        has_prediction: bool,
        rebalance_offset: int = -1,
    ) -> bool:
        if rebalance_offset < 0:
            if last_rebalance_day_index is None:
                return has_prediction
            return day_index - last_rebalance_day_index >= rebalance_freq
        return has_prediction and day_index % rebalance_freq == rebalance_offset

    def _apply_board_lot(
        target_weights: pd.Series,
        current_weights: pd.Series,
        price: pd.Series,
        nav: float,
        board_lot: int,
        reference_nav: float = 10_000_000.0,
    ) -> pd.Series:
        if board_lot <= 0 or len(target_weights) == 0:
            return target_weights
        all_codes = target_weights.index.union(current_weights.index)
        tgt = target_weights.reindex(all_codes, fill_value=0.0)
        prices = price.reindex(all_codes)
        valid = prices.notna() & (prices > 0) & (tgt > 0)
        tgt_value_ref = tgt[valid] * reference_nav
        shares_ref = np.floor(tgt_value_ref / prices[valid] / board_lot) * board_lot
        result = (shares_ref * prices[valid]) / reference_nav
        return result[result > 1e-8]

    def _apply_cash_constraint(
        requested_weights: pd.Series,
        previous_weights: pd.Series,
        *,
        date_int: int,
        eps: float = 1e-10,
    ) -> tuple[pd.Series, float, float, float]:
        all_codes = requested_weights.index.union(previous_weights.index)
        requested = requested_weights.reindex(all_codes, fill_value=0.0).astype(float).clip(lower=0.0)
        previous = previous_weights.reindex(all_codes, fill_value=0.0).astype(float).clip(lower=0.0)
        previous_sum = float(previous.sum())
        if previous_sum > 1.0 + 1e-6:
            raise ValueError(
                f"Execution state invalid before {date_int}: gross weight {previous_sum:.8f} exceeds 1.0"
            )
        raw_diff = requested - previous
        sell_released = float((-raw_diff[raw_diff < 0]).sum())
        buy_needed = float(raw_diff[raw_diff > 0].sum())
        cash_before = max(0.0, 1.0 - previous_sum)
        buy_budget = cash_before + sell_released
        buy_scale = 1.0
        if buy_needed > buy_budget + eps:
            buy_scale = max(0.0, buy_budget / buy_needed) if buy_needed > eps else 0.0
        executed_diff = raw_diff.copy()
        buy_mask = raw_diff > 0
        executed_diff.loc[buy_mask] = raw_diff.loc[buy_mask] * buy_scale
        executed = (previous + executed_diff).clip(lower=0.0)
        executed = executed[executed > 1e-8]
        executed_sum = float(executed.sum())
        if executed_sum > 1.0 + 1e-6:
            raise ValueError(
                f"Execution state invalid after {date_int}: gross weight {executed_sum:.8f} exceeds 1.0"
            )
        return executed, buy_scale, buy_needed, buy_budget

    def _append_trade_records(
        trades_list: list[dict],
        date_int: int,
        previous_weights: pd.Series,
        target_weights: pd.Series,
        requested_weights: pd.Series,
        executed_weights: pd.Series,
        buy_scale: float,
    ) -> None:
        all_codes = (
            previous_weights.index
            .union(target_weights.index)
            .union(requested_weights.index)
            .union(executed_weights.index)
        )
        prev = previous_weights.reindex(all_codes, fill_value=0.0)
        tgt = target_weights.reindex(all_codes, fill_value=0.0)
        req = requested_weights.reindex(all_codes, fill_value=0.0)
        exe = executed_weights.reindex(all_codes, fill_value=0.0)
        for code in all_codes:
            prev_w = float(prev.loc[code])
            target_w = float(tgt.loc[code])
            requested_w = float(req.loc[code])
            executed_w = float(exe.loc[code])
            target_delta = target_w - prev_w
            executed_delta = executed_w - prev_w
            if abs(target_delta) <= 1e-8 and abs(executed_delta) <= 1e-8:
                continue
            blocked_reason = ""
            if target_delta > 1e-8 and requested_w <= prev_w + 1e-8:
                blocked_reason = "buy_blocked_or_rounded_to_zero"
            elif target_delta < -1e-8 and requested_w >= prev_w - 1e-8:
                blocked_reason = "sell_blocked_by_limit_or_suspension"
            elif target_delta > 1e-8 and executed_delta < target_delta - 1e-8 and buy_scale < 1.0 - 1e-8:
                blocked_reason = "buy_cash_scaled"
            elif target_delta > 1e-8 and requested_w < target_w - 1e-8:
                blocked_reason = "buy_rounded_down"
            elif target_delta < -1e-8 and executed_delta > target_delta + 1e-8:
                blocked_reason = "sell_partially_blocked"
            trades_list.append(
                {
                    "execution_date": date_int,
                    "ts_code": code,
                    "previous_weight": prev_w,
                    "target_weight": target_w,
                    "requested_weight": requested_w,
                    "executed_weight": executed_w,
                    "target_delta": target_delta,
                    "executed_delta": executed_delta,
                    "buy_scale": float(buy_scale),
                    "blocked_reason": blocked_reason,
                }
            )

    def validate_prediction_frame(pred: pd.DataFrame, pred_path: str) -> pd.DataFrame:
        if not isinstance(pred.index, pd.MultiIndex) or pred.index.nlevels != 2:
            raise ValueError(
                f"Prediction file must use a 2-level MultiIndex (datetime, instrument): {pred_path}"
            )
        columns = [str(col) for col in pred.columns]
        forbidden_tokens = (
            "label",
            "target",
            "future",
            "forward",
            "fwd",
            "return",
            "ret_",
            "_ret",
            "rank_5d",
            "rank_10d",
        )
        leaked = [
            col
            for col in columns
            if col != "pred" and any(token in col.lower() for token in forbidden_tokens)
        ]
        if leaked:
            raise ValueError(
                "Prediction file contains forbidden leakage-prone columns: "
                f"{leaked}. Use a pure file with only the `pred` column. path={pred_path}"
            )
        if columns != ["pred"]:
            raise ValueError(
                f"Prediction file must contain exactly one column `pred`; got {columns}. "
                f"path={pred_path}"
            )
        pred = pred[["pred"]].copy()
        pred.index = pred.index.set_names(["datetime", "instrument"])
        if pred["pred"].isna().any():
            raise ValueError(f"Prediction file contains NaN pred values: {pred_path}")
        return pred


DEFAULT_ROOT = Path(
    os.environ.get(
        "ROOT",
        "/mnt/bn/aigc-algorithm-group/qyd/pp/MyMultiFactorsQuantitativeTrading",
    )
)
DEFAULT_EXP_ROOT = Path(
    os.environ.get(
        "EXP_ROOT",
        str(
            DEFAULT_ROOT
            / "output/alpha_model_v2/noleak_443_legacy_rank5d_gpu_20261010"
            / "phase4_v4_20261019_h100_1140910"
        ),
    )
)
DEFAULT_OPTIMIZER_OUT = DEFAULT_EXP_ROOT / "phase4_v4_backtest_risk_optimizer_20261019_h100_1140910"
DEFAULT_PRED_PATH = Path(
    os.environ.get(
        "PRED_PATH",
        str(DEFAULT_OPTIMIZER_OUT / "pure_predictions/v4_long_window_pure_pred.parquet"),
    )
)
DEFAULT_BARS_DIR = Path(
    os.environ.get("BARS_DIR", str(DEFAULT_ROOT / "data/cleaned_data/daily_bars"))
)
DEFAULT_OUT_ROOT = Path(
    os.environ.get(
        "OUT_ROOT",
        str(
            DEFAULT_EXP_ROOT
            / f"phase4_v4_topk_dropn_backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ),
    )
)


@dataclass
class PortfolioState:
    phase: int
    top_k: int
    drop_n: int
    current_weights: pd.Series
    target_weights: pd.Series
    model_name: str = "v4_long_window"
    gross_position: float = 1.0
    nav: float = 1.0
    total_fee: float = 0.0
    total_slippage: float = 0.0
    last_rebalance_day_index: int | None = None
    n_rebalanced: int = 0
    n_skipped: int = 0
    nav_list: list | None = None
    trades_list: list | None = None
    daily_diag: list | None = None
    actual_holdings_list: list | None = None
    rebalance_list: list | None = None

    def __post_init__(self) -> None:
        self.nav_list = []
        self.trades_list = []
        self.daily_diag = []
        self.actual_holdings_list = []
        self.rebalance_list = []

    @property
    def experiment(self) -> str:
        return f"top{self.top_k}_drop{self.drop_n}_equal"

    @property
    def key(self) -> str:
        return f"{self.experiment}_phase{self.phase}"


def parse_offsets(raw: str) -> list[int]:
    offsets = []
    for item in str(raw).split(","):
        item = item.strip()
        if item:
            offsets.append(int(item))
    return sorted(set(offsets))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V4 Top-K + Drop-N equal-weight trading backtest."
    )
    p.add_argument("--pred-path", type=Path, default=DEFAULT_PRED_PATH)
    p.add_argument("--bars-dir", type=Path, default=DEFAULT_BARS_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument(
        "--optimizer-summary-path",
        type=Path,
        default=DEFAULT_OPTIMIZER_OUT / "model_summary.csv",
    )
    p.add_argument("--top-k", type=int, default=150)
    p.add_argument("--drop-n", type=int, default=30)
    p.add_argument(
        "--drop-rule",
        choices=("rank_buffer", "bottom_n"),
        default="rank_buffer",
        help=(
            "rank_buffer keeps holdings ranked within top_k + drop_n; "
            "bottom_n keeps the best top_k - drop_n current holdings and "
            "replaces the rest with the best names outside the portfolio"
        ),
    )
    p.add_argument("--offsets", type=str, default="0,1")
    p.add_argument("--rebalance-freq", type=int, default=2)
    p.add_argument("--signal-delay", type=int, default=1)
    p.add_argument("--start-date", type=str, default="2005-01-04")
    p.add_argument("--end-date", type=str, default="2025-12-31")
    p.add_argument("--min-avg-amount-20d", type=float, default=50000)
    p.add_argument("--filter-st", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--filter-suspend", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--filter-new-stock-days", type=int, default=60)
    p.add_argument("--buy-cost", type=float, default=0.0005)
    p.add_argument("--sell-cost", type=float, default=0.0015)
    p.add_argument("--slippage", type=float, default=0.001)
    p.add_argument("--board-lot", type=int, default=100)
    p.add_argument("--gross-position", type=float, default=1.0)
    p.add_argument("--model-name", type=str, default="v4_long_window")
    p.add_argument("--target-label", type=str, default="legacy_label_rank_5d")
    p.add_argument("--loss-objective", type=str, default="reg:pseudohubererror")
    p.add_argument(
        "--random-seeds",
        type=str,
        default="42",
        help="Comma-separated training seeds recorded in the manifest.",
    )
    p.add_argument(
        "--compare-optimizer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--report-title", type=str, default="")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def shifted_predictions(pred_path: Path, signal_delay: int) -> pd.DataFrame:
    pred = pd.read_parquet(pred_path)
    pred = validate_prediction_frame(pred, str(pred_path))
    if signal_delay <= 0:
        return pred

    pred = pred.copy()
    pred_dates = pd.to_datetime(pred.index.get_level_values(0))
    unique_dates = pd.Series(pred_dates.unique()).sort_values().reset_index(drop=True)
    date_map = {
        unique_dates.iloc[i]: unique_dates.iloc[i + signal_delay]
        for i in range(len(unique_dates) - signal_delay)
    }
    mask = pred_dates.isin(date_map.keys())
    pred = pred.loc[mask].copy()
    new_dates = pred_dates[mask].map(date_map)
    instruments = pred.index.get_level_values(1)
    pred.index = pd.MultiIndex.from_arrays(
        [new_dates, instruments],
        names=pred.index.names,
    )
    return pred


def compute_metrics(
    nav_df: pd.DataFrame,
    daily_diag: pd.DataFrame,
    total_fee: float,
    total_slippage: float,
    n_rebalanced: int,
    n_skipped: int,
    elapsed: float,
) -> dict:
    nav = nav_df["nav"]
    returns = nav_df["daily_return"]
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    n_years = (nav.index[-1] - nav.index[0]).days / 365.25
    annual_return = (
        (1.0 + total_return) ** (1.0 / n_years) - 1.0
        if n_years > 0 and total_return > -1
        else -1.0
    )
    annual_vol = float(returns.std() * np.sqrt(252))
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0.0
    drawdown = nav / nav.cummax() - 1.0
    downside = returns[returns < 0]
    downside_vol = float(downside.std() * np.sqrt(252)) if len(downside) > 1 else annual_vol
    return {
        "total_return": round(total_return, 4),
        "annual_return": round(float(annual_return), 4),
        "annual_volatility": round(annual_vol, 4),
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(annual_return / downside_vol), 3)
        if downside_vol > 0
        else 0.0,
        "calmar_ratio": round(float(annual_return / abs(drawdown.min())), 3)
        if drawdown.min() < 0
        else 0.0,
        "max_drawdown": round(float(drawdown.min()), 4),
        "win_rate": round(float((returns > 0).mean()), 4),
        "avg_turnover": round(float(daily_diag["turnover"].mean()), 4)
        if not daily_diag.empty
        else 0.0,
        "avg_holdings": round(float(daily_diag["n_holdings"].mean()), 1)
        if not daily_diag.empty
        else 0.0,
        "avg_cash_weight": round(float(daily_diag["cash_weight"].mean()), 4)
        if not daily_diag.empty
        else 0.0,
        "n_trading_days": int(len(nav_df)),
        "n_optimized": int(n_rebalanced),
        "n_skipped": int(n_skipped),
        "elapsed_seconds": round(float(elapsed), 1),
        "total_fee": round(float(total_fee), 6),
        "total_slippage": round(float(total_slippage), 6),
        "total_transaction_cost": round(float(total_fee + total_slippage), 6),
    }


def build_list_pos(
    list_dates: dict[str, pd.Timestamp],
    trading_calendar: pd.DatetimeIndex,
) -> pd.Series:
    rows = {
        code: int(trading_calendar.searchsorted(list_date, side="left"))
        for code, list_date in list_dates.items()
    }
    return pd.Series(rows, dtype="float64")


def select_ranked_candidates(
    dt: pd.Timestamp,
    date_int: int,
    pred_full: pd.DataFrame,
    amt_pivot: pd.DataFrame,
    st_pivot: pd.DataFrame | None,
    suspend_pivot: pd.DataFrame | None,
    trading_calendar: pd.DatetimeIndex,
    list_pos: pd.Series,
    *,
    min_avg_amount_20d: float,
    filter_st: bool,
    filter_suspend: bool,
    filter_new_stock_days: int,
) -> pd.Series | None:
    try:
        day_pred = pred_full.xs(dt, level=0)["pred"]
    except KeyError:
        return None
    if len(day_pred) < 30 or date_int not in amt_pivot.index:
        return None

    idx = day_pred.index
    avg_amount = amt_pivot.loc[date_int].reindex(idx).fillna(0)
    mask = avg_amount >= min_avg_amount_20d

    if filter_st:
        is_st = (
            st_pivot.loc[date_int].reindex(idx).fillna(0).astype(bool)
            if st_pivot is not None and date_int in st_pivot.index
            else pd.Series(False, index=idx)
        )
        mask &= ~is_st

    if filter_suspend:
        is_suspended = (
            suspend_pivot.loc[date_int].reindex(idx).fillna(0).astype(bool)
            if suspend_pivot is not None and date_int in suspend_pivot.index
            else pd.Series(False, index=idx)
        )
        mask &= ~is_suspended

    if filter_new_stock_days > 0:
        date_pos = int(trading_calendar.searchsorted(dt, side="left"))
        stock_list_pos = list_pos.reindex(idx).fillna(0)
        list_days = date_pos - stock_list_pos
        mask &= list_days >= filter_new_stock_days

    ranked = day_pred[mask].dropna().sort_values(ascending=False)
    return ranked if not ranked.empty else None


def build_topk_dropn_target(
    ranked: pd.Series,
    current_weights: pd.Series,
    *,
    top_k: int,
    drop_n: int,
    gross_position: float,
    drop_rule: str = "rank_buffer",
) -> tuple[pd.Series, dict]:
    if drop_rule == "bottom_n":
        current_codes = [
            code
            for code in current_weights.index
            if current_weights.loc[code] > 1e-8
        ]
        keep_count = min(top_k, max(0, len(current_codes) - drop_n))
        current_scores = pd.DataFrame(
            {
                "instrument": current_codes,
                "score": ranked.reindex(current_codes)
                .fillna(-np.inf)
                .to_numpy(dtype=float),
            }
        )
        current_scores = current_scores.sort_values(
            ["score", "instrument"],
            ascending=[False, True],
            kind="mergesort",
        )
        kept = current_scores.head(keep_count)["instrument"].tolist()
        current_set = set(current_codes)
        selected = list(kept)
        for code in ranked.index:
            if len(selected) >= top_k:
                break
            if code not in current_set:
                selected.append(code)
        if not selected:
            return pd.Series(dtype=float), {
                "selected_count": 0,
                "kept_count": 0,
                "added_count": 0,
                "dropped_count": len(current_codes),
                "requested_drop_n": int(drop_n),
                "ranked_count": int(len(ranked)),
                "drop_rule": drop_rule,
            }
        target_weight = gross_position / len(selected)
        target = pd.Series(
            target_weight,
            index=pd.Index(selected, name="instrument"),
            dtype=float,
        )
        return target, {
            "selected_count": int(len(selected)),
            "kept_count": int(len(kept)),
            "added_count": int(len(selected) - len(kept)),
            "dropped_count": int(len(current_codes) - len(kept)),
            "requested_drop_n": int(drop_n),
            "ranked_count": int(len(ranked)),
            "drop_rule": drop_rule,
            "best_pred": float(ranked.iloc[0]),
            "kth_pred": float(ranked.iloc[min(top_k, len(ranked)) - 1]),
        }
    if drop_rule != "rank_buffer":
        raise ValueError(f"unsupported drop rule: {drop_rule}")

    rank_pos = pd.Series(np.arange(1, len(ranked) + 1), index=ranked.index)
    drop_rank = top_k + drop_n

    current_codes = [code for code in current_weights.index if current_weights.loc[code] > 1e-8]
    kept = [
        code
        for code in current_codes
        if code in rank_pos.index and int(rank_pos.loc[code]) <= drop_rank
    ]

    selected = list(kept)
    for code in ranked.index:
        if len(selected) >= top_k:
            break
        if code not in selected:
            selected.append(code)

    if not selected:
        return pd.Series(dtype=float), {
            "selected_count": 0,
            "kept_count": 0,
            "added_count": 0,
            "dropped_count": len(current_codes),
            "ranked_count": int(len(ranked)),
            "drop_rule": drop_rule,
        }

    target_weight = gross_position / len(selected)
    target = pd.Series(target_weight, index=pd.Index(selected, name="instrument"), dtype=float)
    return target, {
        "selected_count": int(len(selected)),
        "kept_count": int(len(kept)),
        "added_count": int(len(selected) - len(kept)),
        "dropped_count": int(len([code for code in current_codes if code not in kept])),
        "ranked_count": int(len(ranked)),
        "drop_rule": drop_rule,
        "best_pred": float(ranked.iloc[0]),
        "kth_pred": float(ranked.iloc[min(top_k, len(ranked)) - 1]),
        "drop_rank_pred": float(ranked.iloc[min(drop_rank, len(ranked)) - 1]),
    }


def execute_and_mark(
    state: PortfolioState,
    date_int: int,
    ret_pivot: pd.DataFrame,
    gap_ret_pivot: pd.DataFrame,
    intraday_ret_pivot: pd.DataFrame,
    open_gap_pivot: pd.DataFrame,
    vol_pivot: pd.DataFrame,
    open_pivot: pd.DataFrame,
    st_pivot: pd.DataFrame | None,
    *,
    buy_cost: float,
    sell_cost: float,
    slippage: float,
    board_lot: int,
) -> None:
    today_ret = ret_pivot.loc[date_int]
    today_gap_ret = gap_ret_pivot.loc[date_int]
    today_intraday_ret = intraday_ret_pivot.loc[date_int]
    prev_w = state.current_weights.copy()
    rebalanced_today = False

    if len(state.target_weights) > 0:
        all_codes_check = state.target_weights.index.union(state.current_weights.index)
        tgt = state.target_weights.reindex(all_codes_check, fill_value=0.0)
        cur = state.current_weights.reindex(all_codes_check, fill_value=0.0)
        rebalanced_today = not (abs(tgt - cur) < 1e-8).all()

    if rebalanced_today:
        day_open_gap = open_gap_pivot.loc[date_int]
        day_vol = vol_pivot.loc[date_int]
        day_st = (
            st_pivot.loc[date_int]
            if st_pivot is not None and date_int in st_pivot.index
            else pd.Series(dtype=float)
        )
        requested = state.current_weights.copy()
        all_codes = state.target_weights.index.union(state.current_weights.index)
        for code in all_codes:
            tgt_w = float(state.target_weights.get(code, 0.0))
            curr_w = float(state.current_weights.get(code, 0.0))
            gap_pct = day_open_gap.get(code, np.nan)
            vol_val = day_vol.get(code, np.nan)
            is_st = bool(day_st.get(code, 0)) if code in day_st.index else False
            limit = _limit_threshold_for(code, is_st)
            gap_dec = gap_pct / 100.0 if pd.notna(gap_pct) else 0.0
            if tgt_w > curr_w:
                requested[code] = curr_w if _is_buy_blocked(gap_dec, limit, vol_val) else tgt_w
            elif tgt_w < curr_w:
                requested[code] = curr_w if _is_sell_blocked(gap_dec, limit, vol_val) else tgt_w
            else:
                requested[code] = tgt_w

        requested = requested[requested > 1e-8]
        requested = _apply_board_lot(
            requested,
            prev_w,
            open_pivot.loc[date_int],
            state.nav,
            board_lot,
        )
        state.current_weights, buy_scale, _, _ = _apply_cash_constraint(
            requested,
            prev_w,
            date_int=date_int,
        )
        _append_trade_records(
            state.trades_list,
            date_int,
            prev_w,
            state.target_weights,
            requested,
            state.current_weights,
            buy_scale,
        )
        state.target_weights = state.current_weights.copy()

        all_cost_codes = state.current_weights.index.union(prev_w.index)
        diff = state.current_weights.reindex(all_cost_codes, fill_value=0.0) - prev_w.reindex(
            all_cost_codes,
            fill_value=0.0,
        )
        buy_amount = float(diff[diff > 0].sum()) * state.nav
        sell_amount = float((-diff[diff < 0]).sum()) * state.nav
        fee_cost = buy_amount * buy_cost + sell_amount * sell_cost
        slip_cost = (buy_amount + sell_amount) * slippage
        if fee_cost + slip_cost > 0:
            state.nav -= fee_cost + slip_cost
            state.total_fee += fee_cost
            state.total_slippage += slip_cost

    if len(state.current_weights) > 0:
        if rebalanced_today and len(prev_w) > 0:
            all_ret_codes = state.current_weights.index.union(prev_w.index)
            curr_w_ret = state.current_weights.reindex(all_ret_codes, fill_value=0.0)
            prev_w_ret = prev_w.reindex(all_ret_codes, fill_value=0.0)
            valid = curr_w_ret.index.intersection(today_gap_ret.index).intersection(
                today_intraday_ret.index
            )
            gap = today_gap_ret.loc[valid]
            intra = today_intraday_ret.loc[valid]
            curr_w_ret = curr_w_ret.loc[valid]
            prev_w_ret = prev_w_ret.loc[valid]
            hold_w = np.minimum(prev_w_ret, curr_w_ret)
            buy_w = (curr_w_ret - prev_w_ret).clip(lower=0)
            sell_w = (prev_w_ret - curr_w_ret).clip(lower=0)
            full_ret = (1.0 + gap) * (1.0 + intra) - 1.0
            day_ret = float(
                (hold_w * full_ret).sum()
                + (buy_w * intra).sum()
                + (sell_w * gap).sum()
            )
        else:
            common = state.current_weights.index.intersection(today_ret.index)
            day_ret = (
                float((state.current_weights.loc[common] * today_ret.loc[common]).sum())
                if len(common)
                else 0.0
            )
        state.nav *= 1.0 + day_ret
    else:
        day_ret = 0.0

    cash_weight = max(0.0, 1.0 - float(state.current_weights.sum()))
    state.daily_diag.append(
        {
            "trade_date": date_int,
            "daily_return": day_ret,
            "n_holdings": int((state.current_weights > 1e-8).sum()),
            "gross_weight": float(state.current_weights.sum()),
            "cash_weight": cash_weight,
            "turnover": 0.5
            * float(
                (
                    state.current_weights.reindex(
                        state.current_weights.index.union(prev_w.index),
                        fill_value=0.0,
                    )
                    - prev_w.reindex(
                        state.current_weights.index.union(prev_w.index),
                        fill_value=0.0,
                    )
                )
                .abs()
                .sum()
            )
            if rebalanced_today
            else 0.0,
        }
    )
    for code, weight in state.current_weights.items():
        if weight > 1e-8:
            state.actual_holdings_list.append(
                {
                    "trade_date": date_int,
                    "ts_code": code,
                    "weight": float(weight),
                    "cash_weight": cash_weight,
                }
            )
    state.actual_holdings_list.append(
        {
            "trade_date": date_int,
            "ts_code": "__CASH__",
            "weight": cash_weight,
            "cash_weight": cash_weight,
        }
    )
    state.nav_list.append((pd.Timestamp(str(date_int)), state.nav))


def load_completed_rows(
    output_dir: Path,
    offsets: list[int],
    top_k: int,
    drop_n: int,
    model_name: str,
) -> list[dict]:
    rows: list[dict] = []
    for phase in offsets:
        run_dir = output_dir / f"top{top_k}_drop{drop_n}_equal_phase{phase}"
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        row = {
            "model": model_name,
            "experiment": f"top{top_k}_drop{drop_n}_equal",
            "phase": phase,
            "status": "done",
        }
        row.update(metrics)
        rows.append(row)
    return rows


def run_pending(args: argparse.Namespace, pending_offsets: list[int]) -> list[dict]:
    t0 = time.time()
    pred_full = shifted_predictions(args.pred_path, args.signal_delay)
    all_dates = pd.to_datetime(pred_full.index.get_level_values(0).unique()).sort_values()
    all_dates = all_dates[(all_dates >= pd.Timestamp(args.start_date)) & (all_dates <= pd.Timestamp(args.end_date))]
    available_prediction_dates = set(pd.to_datetime(pred_full.index.get_level_values(0).unique()))
    trading_calendar = load_market_trading_calendar(str(args.bars_dir))
    if trading_calendar.empty:
        trading_calendar = pd.DatetimeIndex(all_dates)
    list_pos = build_list_pos(load_list_dates(str(args.bars_dir)), trading_calendar)

    states = [
        PortfolioState(
            phase=phase,
            top_k=args.top_k,
            drop_n=args.drop_n,
            current_weights=pd.Series(dtype=float),
            target_weights=pd.Series(dtype=float),
            model_name=args.model_name,
            gross_position=args.gross_position,
        )
        for phase in pending_offsets
    ]

    day_count = 0
    for year in sorted(all_dates.year.unique()):
        year_start = time.time()
        print(f"processing_year={year}", flush=True)
        bars_df = load_year_bars_with_liquidity_warmup(str(args.bars_dir), int(year))
        if bars_df.empty:
            print(f"missing_bars_year={year}", flush=True)
            continue

        ret_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="ret")
        gap_ret_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="gap_ret")
        intraday_ret_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="intraday_ret")
        amt_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="avg_amount_20d")
        st_pivot = (
            bars_df.pivot(index="trade_date", columns="ts_code", values="is_st")
            if "is_st" in bars_df.columns
            else None
        )
        suspend_pivot = (
            bars_df.pivot(index="trade_date", columns="ts_code", values="is_suspect")
            if "is_suspect" in bars_df.columns
            else None
        )
        open_gap_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="open_gap_pct")
        vol_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="vol")
        open_pivot = bars_df.pivot(index="trade_date", columns="ts_code", values="open")

        for dt in all_dates[all_dates.year == year]:
            date_int = int(dt.strftime("%Y%m%d"))
            if date_int not in ret_pivot.index:
                for state in states:
                    state.nav_list.append((dt, state.nav))
                day_count += 1
                continue

            for state in states:
                execute_and_mark(
                    state,
                    date_int,
                    ret_pivot,
                    gap_ret_pivot,
                    intraday_ret_pivot,
                    open_gap_pivot,
                    vol_pivot,
                    open_pivot,
                    st_pivot,
                    buy_cost=args.buy_cost,
                    sell_cost=args.sell_cost,
                    slippage=args.slippage,
                    board_lot=args.board_lot,
                )

            current_day_index = day_count
            rebalancing_states = [
                state
                for state in states
                if _should_rebalance(
                    current_day_index,
                    state.last_rebalance_day_index,
                    args.rebalance_freq,
                    dt in available_prediction_dates,
                    state.phase,
                )
            ]
            day_count += 1
            if not rebalancing_states:
                continue

            ranked = select_ranked_candidates(
                dt,
                date_int,
                pred_full,
                amt_pivot,
                st_pivot,
                suspend_pivot,
                trading_calendar,
                list_pos,
                min_avg_amount_20d=args.min_avg_amount_20d,
                filter_st=args.filter_st,
                filter_suspend=args.filter_suspend,
                filter_new_stock_days=args.filter_new_stock_days,
            )
            for state in rebalancing_states:
                state.last_rebalance_day_index = current_day_index
                if ranked is None or ranked.empty:
                    state.n_skipped += 1
                    continue
                target, rebalance_diag = build_topk_dropn_target(
                    ranked,
                    state.current_weights,
                    top_k=state.top_k,
                    drop_n=state.drop_n,
                    gross_position=state.gross_position,
                    drop_rule=args.drop_rule,
                )
                if target.empty:
                    state.n_skipped += 1
                    continue
                state.target_weights = target
                state.n_rebalanced += 1
                state.rebalance_list.append(
                    {
                        "trade_date": date_int,
                        "phase": state.phase,
                        **rebalance_diag,
                    }
                )

        print(f"done_year={year} elapsed={time.time() - year_start:.1f}s", flush=True)

    rows: list[dict] = []
    elapsed = time.time() - t0
    for state in states:
        out_dir = args.output_dir / state.key
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        nav_df = pd.DataFrame(state.nav_list, columns=["date", "nav"]).set_index("date")
        nav_df["daily_return"] = nav_df["nav"].pct_change().fillna(0.0)
        diag_df = pd.DataFrame(state.daily_diag)
        trades_df = pd.DataFrame(state.trades_list)
        actual_holdings_df = pd.DataFrame(state.actual_holdings_list)
        rebalance_df = pd.DataFrame(state.rebalance_list)
        metrics = compute_metrics(
            nav_df,
            diag_df,
            state.total_fee,
            state.total_slippage,
            state.n_rebalanced,
            state.n_skipped,
            elapsed,
        )
        nav_df.to_parquet(out_dir / "nav.parquet", compression="zstd")
        diag_df.to_parquet(out_dir / "diagnostics.parquet", compression="zstd")
        trades_df.to_parquet(out_dir / "trades.parquet", compression="zstd")
        actual_holdings_df.to_parquet(out_dir / "actual_holdings.parquet", compression="zstd")
        rebalance_df.to_parquet(out_dir / "rebalance_decisions.parquet", compression="zstd")
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "model": state.model_name,
                    "experiment": state.experiment,
                    "phase": state.phase,
                    "pred_path": str(args.pred_path),
                    "bars_dir": str(args.bars_dir),
                    "top_k": args.top_k,
                    "drop_n": args.drop_n,
                    "drop_rule": args.drop_rule,
                    "gross_position": args.gross_position,
                    "rebalance_freq": args.rebalance_freq,
                    "rebalance_offset": state.phase,
                    "signal_delay": args.signal_delay,
                    "min_avg_amount_20d": args.min_avg_amount_20d,
                    "filter_st": args.filter_st,
                    "filter_suspend": args.filter_suspend,
                    "filter_new_stock_days": args.filter_new_stock_days,
                    "buy_cost": args.buy_cost,
                    "sell_cost": args.sell_cost,
                    "slippage": args.slippage,
                    "board_lot": args.board_lot,
                    "execution": "next_open_limit_blocked_cash_constrained",
                    "target_label": args.target_label,
                    "loss_objective": args.loss_objective,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        row = {
            "model": state.model_name,
            "experiment": state.experiment,
            "phase": state.phase,
            "status": "done",
        }
        row.update(metrics)
        rows.append(row)
        print(
            f"done {state.key} annual={metrics['annual_return']} "
            f"sharpe={metrics['sharpe_ratio']}",
            flush=True,
        )
    return rows


def summarize(args: argparse.Namespace, rows: list[dict]) -> pd.DataFrame:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phase_df = pd.DataFrame(rows).sort_values(["experiment", "phase"])
    phase_df.to_csv(args.output_dir / "phase_metrics.csv", index=False)

    metric_cols = [
        "total_return",
        "annual_return",
        "annual_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown",
        "win_rate",
        "avg_turnover",
        "avg_holdings",
        "avg_cash_weight",
        "n_trading_days",
        "n_optimized",
        "n_skipped",
        "total_transaction_cost",
        "total_fee",
        "total_slippage",
    ]
    summary_rows = []
    done = phase_df[phase_df["status"].eq("done")].copy()
    for experiment, group in done.groupby("experiment", sort=True):
        item = {
            "model": args.model_name,
            "experiment": experiment,
            "phase_count": int(len(group)),
        }
        for col in metric_cols:
            if col in group.columns:
                item[col] = float(pd.to_numeric(group[col], errors="coerce").mean())
        summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    (args.output_dir / "model_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False)
    )

    comparison = summary.copy()
    if args.compare_optimizer and args.optimizer_summary_path.exists():
        opt = pd.read_csv(args.optimizer_summary_path)
        opt = opt.copy()
        opt["experiment"] = "risk_model_optimizer"
        common_cols = [col for col in comparison.columns if col in opt.columns]
        comparison = pd.concat(
            [opt[common_cols], comparison[common_cols]],
            ignore_index=True,
            sort=False,
        )
    comparison.to_csv(args.output_dir / "optimizer_vs_topk_dropn_summary.csv", index=False)

    plot_nav(args, comparison)
    write_report(args, phase_df, comparison)
    write_manifest(args)
    print(summary.to_string(index=False))
    return summary


def plot_nav(args: argparse.Namespace, comparison: pd.DataFrame) -> None:
    nav_frames = []
    top_exp = f"top{args.top_k}_drop{args.drop_n}_equal"
    for phase in parse_offsets(args.offsets):
        nav_path = args.output_dir / f"{top_exp}_phase{phase}" / "nav.parquet"
        if nav_path.exists():
            nav = pd.read_parquet(nav_path).reset_index()
            if "date" not in nav.columns:
                nav = nav.rename(columns={nav.columns[0]: "date"})
            nav["experiment"] = top_exp
            nav["phase"] = phase
            nav_frames.append(nav[["date", "nav", "experiment", "phase"]])
    if args.compare_optimizer:
        opt_root = args.optimizer_summary_path.parent
        for phase in [0, 1]:
            nav_path = opt_root / f"v4_long_window_phase{phase}" / "nav.parquet"
            if nav_path.exists():
                nav = pd.read_parquet(nav_path).reset_index()
                if "date" not in nav.columns:
                    nav = nav.rename(columns={nav.columns[0]: "date"})
                nav["experiment"] = "risk_model_optimizer"
                nav["phase"] = phase
                nav_frames.append(nav[["date", "nav", "experiment", "phase"]])

    if not nav_frames:
        return
    nav_all = pd.concat(nav_frames, ignore_index=True)
    nav_all.to_parquet(args.output_dir / "optimizer_vs_topk_dropn_nav.parquet", compression="zstd")
    avg = nav_all.groupby(["experiment", "date"], as_index=False).agg(nav=("nav", "mean"))
    fig, ax = plt.subplots(figsize=(11, 5.4))
    labels = {
        "risk_model_optimizer": "V4 risk model + optimizer",
        top_exp: f"{args.model_name} Top-{args.top_k} Drop-{args.drop_n} equal",
    }
    for experiment in ["risk_model_optimizer", top_exp]:
        g = avg[avg["experiment"].eq(experiment)]
        if not g.empty:
            ax.plot(g["date"], g["nav"], label=labels.get(experiment, experiment), linewidth=1.1)
    ax.set_yscale("log")
    ax.set_title(f"{args.model_name}: Top-K + Drop-N")
    ax.set_ylabel("NAV, log scale")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output_dir / "optimizer_vs_topk_dropn_nav_log.png", dpi=170)
    plt.close(fig)


def format_pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return ""


def format_num(value: object, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return ""


def write_report(
    args: argparse.Namespace,
    phase_df: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    top_exp = f"top{args.top_k}_drop{args.drop_n}_equal"
    report_name = (
        "V4_TOPK_DROPN_BACKTEST_REPORT.md"
        if args.model_name == "v4_long_window"
        else "TOPK_DROPN_BACKTEST_REPORT.md"
    )
    report_path = args.output_dir / report_name
    comparison_rows = []
    for _, row in comparison.iterrows():
        comparison_rows.append(
            "| {experiment} | {annual_return} | {sharpe} | {max_dd} | {vol} | {turnover} | {holdings} | {cost} |".format(
                experiment=row.get("experiment", row.get("model", "")),
                annual_return=format_pct(row.get("annual_return")),
                sharpe=format_num(row.get("sharpe_ratio")),
                max_dd=format_pct(row.get("max_drawdown")),
                vol=format_pct(row.get("annual_volatility")),
                turnover=format_num(row.get("avg_turnover"), 4),
                holdings=format_num(row.get("avg_holdings"), 1),
                cost=format_num(row.get("total_transaction_cost"), 3),
            )
        )

    phase_rows = []
    for _, row in phase_df.iterrows():
        phase_rows.append(
            "| {phase} | {annual_return} | {sharpe} | {max_dd} | {turnover} | {holdings} |".format(
                phase=int(row.get("phase", -1)),
                annual_return=format_pct(row.get("annual_return")),
                sharpe=format_num(row.get("sharpe_ratio")),
                max_dd=format_pct(row.get("max_drawdown")),
                turnover=format_num(row.get("avg_turnover"), 4),
                holdings=format_num(row.get("avg_holdings"), 1),
            )
        )

    report_title = args.report_title or f"{args.model_name} Top K + Drop N 交易回测"
    drop_rule_description = (
        f"每次保留当前持仓中预测分最高的 {args.top_k - args.drop_n} 只，"
        f"固定换出 bottom {args.drop_n}，再从未持有股票中按预测分补足至 "
        f"{args.top_k} 只"
        if args.drop_rule == "bottom_n"
        else (
            f"已有持仓只要仍在 Top {args.top_k + args.drop_n} 缓冲区内就继续"
            f"持有；跌出缓冲区后剔除"
        )
    )
    report = f"""# {report_title}

## 目标

本次回测在 `{args.model_name}` 预测分上构造纯 alpha 交易策略，评价模型排序信号在固定 TopK/DropN、执行约束和交易成本下的收益、波动、回撤和换手。

## 策略口径

- 模型：`{args.model_name}`
- 选股：Top {args.top_k} + Drop {args.drop_n}
- 持仓规则：{drop_rule_description}。
- 权重：等权，目标总仓位 {args.gross_position:.2f}
- 调仓：`rebalance_freq={args.rebalance_freq}`，offsets=`{args.offsets}`
- 信号延迟：`signal_delay={args.signal_delay}`，即 T 日信号在 T+{args.signal_delay} 日开盘执行。
- 执行约束：涨跌停/停牌不可交易、100 股手数、现金约束、买入成本 {args.buy_cost:.4f}、卖出成本 {args.sell_cost:.4f}、滑点 {args.slippage:.4f}。
- 股票过滤：20 日平均成交额 >= {args.min_avg_amount_20d:g}，过滤 ST、停牌、新股上市未满 {args.filter_new_stock_days} 个交易日。

## 核心对比

| experiment | annual return | Sharpe | max drawdown | annual vol | avg turnover | avg holdings | transaction cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(comparison_rows)}

## TopK+DropN 分 offset 结果

| phase | annual return | Sharpe | max drawdown | avg turnover | avg holdings |
| ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(phase_rows)}

## 产物

- `phase_metrics.csv`：分 offset 指标。
- `model_summary.csv`：TopK+DropN offset 均值。
- `optimizer_vs_topk_dropn_summary.csv`：TopK+DropN 与 V4 optimizer 汇总对比。
- `optimizer_vs_topk_dropn_nav.parquet`：合并 NAV 序列。
- `optimizer_vs_topk_dropn_nav_log.png`：NAV 对比图。
- `{top_exp}_phase*/`：每个 offset 的 NAV、持仓、交易、诊断和配置。
"""
    report_path.write_text(report, encoding="utf-8")


def write_manifest(args: argparse.Namespace) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "worker_type": os.environ.get("WORKER_TYPE", ""),
        "worker_id": os.environ.get("WORKER_ID", ""),
        "arnold_user_group": os.environ.get("ARNOLD_USER_GROUP", "ecom_ai_platform"),
        "concurrency_level": len(parse_offsets(args.offsets)),
        "shard_strategy": f"rebalance offsets: {args.offsets}",
        "input_path": str(args.pred_path),
        "bars_dir": str(args.bars_dir),
        "output_path": str(args.output_dir),
        "key_command": " ".join(["python", __file__]),
        "model": args.model_name,
        "top_k": args.top_k,
        "drop_n": args.drop_n,
        "drop_rule": args.drop_rule,
        "target_label": args.target_label,
        "loss_objective": args.loss_objective,
        "random_seed_list": parse_offsets(args.random_seeds),
    }
    (args.output_dir / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    offsets = parse_offsets(args.offsets)
    if args.rebalance_freq <= 0:
        raise ValueError("--rebalance-freq must be positive")
    bad_offsets = [offset for offset in offsets if offset < 0 or offset >= args.rebalance_freq]
    if bad_offsets:
        raise ValueError(f"offsets must satisfy 0 <= offset < rebalance_freq: {bad_offsets}")
    if args.top_k <= 0 or args.drop_n < 0:
        raise ValueError("--top-k must be positive and --drop-n must be non-negative")
    if args.drop_rule == "bottom_n" and args.drop_n > args.top_k:
        raise ValueError("--drop-n cannot exceed --top-k for bottom_n")
    if not args.pred_path.exists():
        raise FileNotFoundError(args.pred_path)
    if not args.bars_dir.exists():
        raise FileNotFoundError(args.bars_dir)

    completed = [] if args.force else load_completed_rows(
        args.output_dir,
        offsets,
        args.top_k,
        args.drop_n,
        args.model_name,
    )
    completed_phases = {int(row["phase"]) for row in completed}
    pending_offsets = [offset for offset in offsets if offset not in completed_phases]
    rows = list(completed)
    if pending_offsets:
        rows.extend(run_pending(args, pending_offsets))
    else:
        print("all requested offsets already completed; rebuilding summary", flush=True)
    summarize(args, rows)


if __name__ == "__main__":
    main()
