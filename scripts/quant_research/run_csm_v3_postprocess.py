#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from csm_mlp.runner import sha256_file, write_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(command: list[str], repo_root: Path, log_path: Path) -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "scripts/quant_research"
    with log_path.open("w") as handle:
        result = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode:
        raise RuntimeError(
            f"command failed rc={result.returncode}; log={log_path}"
        )


def wait_for_training(
    training_success: Path,
    training_manifest: Path,
    timeout_seconds: int,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while not training_success.exists():
        if training_manifest.exists():
            manifest = json.loads(training_manifest.read_text())
            if manifest.get("status") == "failed":
                raise RuntimeError("formal training controller failed")
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for formal training")
        time.sleep(60)


def select_architecture(training_diagnostics: Path) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(training_diagnostics)
    expected = {"lstm", "gru"}
    if set(frame["model"]) != expected:
        raise ValueError(f"incomplete architecture set: {set(frame['model'])}")
    if frame.groupby("model").size().to_dict() != {"gru": 12, "lstm": 12}:
        raise ValueError("expected 12 completed shards per architecture")
    summary = (
        frame.groupby("model", as_index=False)
        .agg(
            validation_legacy_rank_ic=("validation_legacy_rank_ic", "mean"),
            validation_exec_rank_ic=("validation_exec_rank_ic", "mean"),
            validation_smooth_l1=("validation_smooth_l1", "mean"),
            train_seconds=("train_seconds", "sum"),
        )
        .sort_values(
            [
                "validation_legacy_rank_ic",
                "validation_exec_rank_ic",
                "validation_smooth_l1",
                "train_seconds",
            ],
            ascending=[False, False, True, True],
        )
        .reset_index(drop=True)
    )
    return str(summary.loc[0, "model"]), summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--training-run-root", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--sequence-index-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--gpu-count", type=int, default=4)
    parser.add_argument("--wait-timeout-seconds", type=int, default=43200)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.run_root.mkdir(parents=True, exist_ok=True)
    state_path = args.run_root / "controller_manifest.json"
    state = {"status": "waiting_for_training", "started_at": utc_now()}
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
    wait_for_training(
        args.training_run_root / "_SUCCESS.json",
        args.training_run_root / "controller_manifest.json",
        args.wait_timeout_seconds,
    )

    evaluation_root = args.output_root / "evaluation"
    state["status"] = "evaluating"
    write_json(state_path, state)
    run(
        [
            str(args.python),
            "scripts/quant_research/evaluate_csm_rnn_results.py",
            "--training-root",
            str(args.training_root),
            "--output-root",
            str(evaluation_root),
            "--force",
        ],
        args.repo_root,
        args.run_root / "evaluation.log",
    )
    selected, summary = select_architecture(
        evaluation_root / "training_diagnostics.csv"
    )
    summary.to_csv(args.output_root / "validation_architecture_ranking.csv", index=False)
    selection = {
        "selected_model": selected,
        "selection_source": "validation_only",
        "selection_order": [
            "mean validation Legacy Rank IC descending",
            "mean validation Executable Rank IC descending",
            "mean validation Smooth L1 ascending",
            "total training seconds ascending",
        ],
        "ranking_hash": sha256_file(
            args.output_root / "validation_architecture_ranking.csv"
        ),
        "created_at": utc_now(),
    }
    write_json(args.output_root / "architecture_selection.json", selection)

    state["status"] = "running_temporal_perturbations"
    state["selected_model"] = selected
    write_json(state_path, state)
    perturbation_shards = args.output_root / "perturbation_shards"
    perturbation_run = args.run_root / "perturbations"
    run(
        [
            str(args.python),
            "scripts/quant_research/run_csm_rnn_perturbations.py",
            "--repo-root",
            str(args.repo_root),
            "--python",
            str(args.python),
            "--training-root",
            str(args.training_root),
            "--dataset-root",
            str(args.dataset_root),
            "--sequence-index-root",
            str(args.sequence_index_root),
            "--output-root",
            str(perturbation_shards),
            "--run-root",
            str(perturbation_run),
            "--model-type",
            selected,
            "--gpu-count",
            str(args.gpu_count),
        ],
        args.repo_root,
        args.run_root / "perturbation_controller.log",
    )
    run(
        [
            str(args.python),
            "scripts/quant_research/aggregate_csm_rnn_perturbations.py",
            "--shard-root",
            str(perturbation_shards),
            "--evaluation-root",
            str(evaluation_root),
            "--output-root",
            str(args.output_root / "temporal_perturbation_analysis"),
            "--model-type",
            selected,
            "--force",
        ],
        args.repo_root,
        args.run_root / "perturbation_aggregate.log",
    )
    state.update({"status": "succeeded", "completed_at": utc_now()})
    write_json(state_path, state)
    write_json(
        args.run_root / "_SUCCESS.json",
        {
            "status": "PASS",
            "selected_model": selected,
            "completed_at": state["completed_at"],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
