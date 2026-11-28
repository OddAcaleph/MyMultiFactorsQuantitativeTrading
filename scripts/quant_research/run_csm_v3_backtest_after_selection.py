#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from csm_mlp.runner import sha256_file, write_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(command: list[str], repo_root: Path, log_path: Path) -> None:
    with log_path.open("w") as handle:
        result = subprocess.run(
            command,
            cwd=repo_root,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode:
        raise RuntimeError(
            f"command failed rc={result.returncode}; log={log_path}"
        )


def completed_backtest(backtest_root: Path) -> bool:
    summary_path = backtest_root / "analysis" / "summary.json"
    if not summary_path.exists():
        return False
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "PASS":
        return False
    required = [
        backtest_root / f"top30_drop6_equal_phase{phase}" / "metrics.json"
        for phase in range(5)
    ]
    required.extend(
        [
            backtest_root / "analysis" / "phase_metrics.csv",
            backtest_root / "analysis" / "execution_summary.csv",
            backtest_root / "analysis" / "combined_portfolio_metrics.csv",
        ]
    )
    return all(path.exists() for path in required)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--postprocess-root", required=True, type=Path)
    parser.add_argument("--postprocess-run-root", required=True, type=Path)
    parser.add_argument("--bars-dir", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--wait-timeout-seconds", type=int, default=43200)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    state_path = args.run_root / "controller_manifest.json"
    state = {"status": "waiting_for_model_selection", "started_at": utc_now()}
    write_json(state_path, state)

    def mark_failed(exc_type, exc_value, traceback) -> None:
        state.update(
            {
                "status": "failed",
                "failed_at": utc_now(),
                "error": f"{exc_type.__name__}: {exc_value}",
            }
        )
        write_json(state_path, state)
        sys.__excepthook__(exc_type, exc_value, traceback)

    sys.excepthook = mark_failed

    deadline = time.monotonic() + args.wait_timeout_seconds
    success = args.postprocess_run_root / "_SUCCESS.json"
    postprocess_state = args.postprocess_run_root / "controller_manifest.json"
    while not success.exists():
        if postprocess_state.exists():
            observed = json.loads(postprocess_state.read_text())
            if observed.get("status") == "failed":
                raise RuntimeError("GPU postprocess controller failed")
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for model selection")
        time.sleep(60)

    selection_path = args.postprocess_root / "architecture_selection.json"
    selection = json.loads(selection_path.read_text())
    model = str(selection["selected_model"])
    prediction = (
        args.postprocess_root
        / "evaluation"
        / model
        / "ensemble"
        / "pure_predictions.parquet"
    )
    if not prediction.exists():
        raise FileNotFoundError(prediction)
    backtest_root = args.output_root / "backtest_top30_drop6_5d_2022_2025"
    backtest_is_complete = completed_backtest(backtest_root)
    state.update(
        {
            "status": (
                "reusing_completed_backtest"
                if backtest_is_complete
                else "running_backtest"
            ),
            "selected_model": model,
        }
    )
    write_json(state_path, state)
    if not backtest_is_complete:
        run(
            [
                str(args.python),
                "scripts/quant_research/run_phase4_v4_topk_dropn_backtest.py",
                "--pred-path",
                str(prediction),
                "--bars-dir",
                str(args.bars_dir),
                "--output-dir",
                str(backtest_root),
                "--top-k",
                "30",
                "--drop-n",
                "6",
                "--drop-rule",
                "bottom_n",
                "--offsets",
                "0,1,2,3,4",
                "--rebalance-freq",
                "5",
                "--signal-delay",
                "1",
                "--start-date",
                "2022-01-01",
                "--end-date",
                "2025-12-31",
                "--model-name",
                f"csm_v3_{model}_ensemble",
                "--target-label",
                "legacy_label_rank_5d",
                "--loss-objective",
                "date_balanced_mse",
                "--random-seeds",
                "42,1042,10042",
                "--no-compare-optimizer",
                "--report-title",
                f"CSM-V3 {model.upper()} Top30 Bottom6 5D",
                "--force",
            ],
            args.repo_root,
            args.run_root / "backtest.log",
        )
        run(
            [
                str(args.python),
                "scripts/quant_research/analyze_csm_mlp_top30_drop6_backtest.py",
                "--standard-root",
                str(backtest_root),
                "--output",
                str(backtest_root / "analysis"),
                "--top-k",
                "30",
                "--drop-n",
                "6",
                "--phases",
                "0,1,2,3,4",
                "--force",
            ],
            args.repo_root,
            args.run_root / "backtest_analysis.log",
        )
        write_json(
            backtest_root / "pure_prediction_manifest.json",
            {
                "source": str(prediction),
                "source_hash": sha256_file(prediction),
                "selection_hash": sha256_file(selection_path),
                "columns": ["pred"],
                "index_names": ["datetime", "instrument"],
            },
        )
    report_root = (
        args.repo_root
        / "reports/02_quant_research_exploration/01_alpha_model_research"
        / "csm_research/04_model_versions"
        / "csm_v3_lstm_gru_results_20261128"
    )
    run(
        [
            str(args.python),
            "scripts/quant_research/build_csm_v3_final_report.py",
            "--postprocess-root",
            str(args.postprocess_root),
            "--formal-run-root",
            str(args.repo_root / "run/csm_v3_20261128/formal"),
            "--postprocess-run-root",
            str(args.postprocess_run_root),
            "--backtest-run-root",
            str(args.run_root),
            "--baseline-root",
            str(
                args.repo_root
                / "reports/02_quant_research_exploration"
                / "01_alpha_model_research/csm_research/05_mlp_baseline"
                / "csm_mlp_v1_baseline_20261126"
            ),
            "--plan-path",
            str(
                args.repo_root
                / "reports/02_quant_research_exploration"
                / "01_alpha_model_research/csm_research/04_model_versions"
                / "csm_v3_lstm_gru_plan_20261128"
                / "CSM-V3_LSTM_GRU_训练方案.md"
            ),
            "--sequence-manifest",
            str(
                args.repo_root
                / "output/alpha_model_v2"
                / "csm_v3_sequence_index_l20_2014_2025/manifest.json"
            ),
            "--report-root",
            str(report_root),
            "--force",
        ],
        args.repo_root,
        args.run_root / "final_report.log",
    )
    state.update({"status": "succeeded", "completed_at": utc_now()})
    write_json(state_path, state)
    write_json(
        args.run_root / "_SUCCESS.json",
        {
            "status": "PASS",
            "selected_model": model,
            "summary_hash": sha256_file(backtest_root / "analysis" / "summary.json"),
            "report_hash": sha256_file(
                report_root / "CSM-V3_LSTM_GRU_最终报告.md"
            ),
            "completed_at": state["completed_at"],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
