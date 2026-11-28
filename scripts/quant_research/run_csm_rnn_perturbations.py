#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


SEEDS = (42, 1042, 10042)
FOLDS = (2022, 2023, 2024, 2025)
PERTURBATIONS = ("current_only", "shuffle_history", "mask_earliest_10")


@dataclass(frozen=True)
class Task:
    perturbation: str
    seed: int
    fold: int
    gpu: int

    @property
    def name(self) -> str:
        return f"{self.perturbation}_seed{self.seed}_fold{self.fold}"


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def run_task(task: Task, args: argparse.Namespace, logs: Path) -> dict:
    output = (
        args.output_root
        / args.model_type
        / task.perturbation
        / f"seed={task.seed}"
        / f"fold={task.fold}"
    )
    if (output / "_SUCCESS.json").exists():
        return {
            **asdict(task),
            "name": task.name,
            "status": "skipped_complete",
            "output": str(output),
        }
    command = [
        str(args.python),
        "scripts/quant_research/evaluate_csm_rnn_perturbation_shard.py",
        "--training-root",
        str(args.training_root),
        "--dataset-root",
        str(args.dataset_root),
        "--sequence-index-root",
        str(args.sequence_index_root),
        "--output-root",
        str(args.output_root),
        "--model-type",
        args.model_type,
        "--seed",
        str(task.seed),
        "--fold-year",
        str(task.fold),
        "--perturbation",
        task.perturbation,
        "--resume",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
    environment["PYTHONPATH"] = "scripts/quant_research"
    log_path = logs / f"{task.name}.log"
    with log_path.open("w") as handle:
        result = subprocess.run(
            command,
            cwd=args.repo_root,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return {
        **asdict(task),
        "name": task.name,
        "status": (
            "complete"
            if result.returncode == 0 and (output / "_SUCCESS.json").exists()
            else "failed"
        ),
        "returncode": result.returncode,
        "output": str(output),
        "log": str(log_path),
    }


def run_queue(
    tasks: list[Task], args: argparse.Namespace, logs: Path
) -> list[dict]:
    return [run_task(task, args, logs) for task in tasks]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--training-root", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--sequence-index-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--model-type", required=True, choices=("lstm", "gru"))
    parser.add_argument("--gpu-count", type=int, default=4)
    args = parser.parse_args()

    tasks = [
        Task(perturbation, seed, fold, index % args.gpu_count)
        for index, (perturbation, seed, fold) in enumerate(
            (p, s, f)
            for p in PERTURBATIONS
            for s in SEEDS
            for f in FOLDS
        )
    ]
    args.run_root.mkdir(parents=True, exist_ok=True)
    logs = args.run_root / "logs"
    logs.mkdir(exist_ok=True)
    manifest_path = args.run_root / "controller_manifest.json"
    manifest = {
        "status": "running",
        "model_type": args.model_type,
        "gpu_count": args.gpu_count,
        "concurrency": args.gpu_count,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "tasks": [],
    }
    write_json(manifest_path, manifest)
    queues = [
        [task for task in tasks if task.gpu == gpu]
        for gpu in range(args.gpu_count)
    ]
    results = []
    with ThreadPoolExecutor(max_workers=args.gpu_count) as executor:
        futures = {
            executor.submit(run_queue, queue, args, logs): gpu
            for gpu, queue in enumerate(queues)
        }
        for future in as_completed(futures):
            results.extend(future.result())
            manifest["tasks"] = sorted(results, key=lambda item: item["name"])
            write_json(manifest_path, manifest)
    failed = [item for item in results if item["status"] == "failed"]
    manifest["status"] = "failed" if failed else "succeeded"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    if failed:
        return 1
    write_json(
        args.run_root / "_SUCCESS.json",
        {
            "status": "PASS",
            "task_count": len(results),
            "completed_at": manifest["completed_at"],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
