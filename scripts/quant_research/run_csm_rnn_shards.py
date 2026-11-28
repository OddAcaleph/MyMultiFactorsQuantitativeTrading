#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


SEEDS = (42, 1042, 10042)
FOLDS = (2022, 2023, 2024, 2025)


@dataclass(frozen=True)
class Task:
    model: str
    seed: int
    fold: int
    gpu: int

    @property
    def name(self) -> str:
        return f"{self.model}_seed{self.seed}_fold{self.fold}"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    temporary.replace(path)


def task_matrix(stage: str, gpu_count: int) -> list[Task]:
    if stage == "smoke":
        raw = [
            (model, 42, fold)
            for model in ("lstm", "gru")
            for fold in (2022, 2025)
        ]
    else:
        raw = [
            (model, seed, fold)
            for model in ("lstm", "gru")
            for seed in SEEDS
            for fold in FOLDS
        ]
    return [
        Task(model, seed, fold, index % gpu_count)
        for index, (model, seed, fold) in enumerate(raw)
    ]


def run_task(
    task: Task,
    args: argparse.Namespace,
    logs: Path,
) -> dict:
    final_path = (
        args.output_root
        / task.model
        / f"seed={task.seed}"
        / f"fold={task.fold}"
    )
    if (final_path / "_SUCCESS.json").exists():
        return {
            **asdict(task),
            "name": task.name,
            "status": "skipped_complete",
            "output": str(final_path),
        }
    log_path = logs / f"{task.name}.log"
    command = [
        str(args.python),
        "scripts/quant_research/train_csm_rnn.py",
        "--dataset-root",
        str(args.dataset_root),
        "--sequence-index-root",
        str(args.sequence_index_root),
        "--output-root",
        str(args.output_root),
        "--model-type",
        task.model,
        "--fold-year",
        str(task.fold),
        "--seed",
        str(task.seed),
        "--max-epochs",
        str(args.max_epochs),
        "--min-epochs",
        str(args.min_epochs),
        "--patience",
        str(args.patience),
        "--micro-rows",
        str(args.micro_rows),
        "--predict-batch-size",
        str(args.predict_batch_size),
        "--resume",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(task.gpu)
    environment["PYTHONPATH"] = "scripts/quant_research"
    started = time.time()
    with log_path.open("w") as handle:
        process = subprocess.run(
            command,
            cwd=args.repo_root,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    status = (
        "complete"
        if process.returncode == 0 and (final_path / "_SUCCESS.json").exists()
        else "failed"
    )
    return {
        **asdict(task),
        "name": task.name,
        "status": status,
        "returncode": process.returncode,
        "elapsed_seconds": time.time() - started,
        "output": str(final_path),
        "log": str(log_path),
    }


def run_gpu_queue(
    tasks: list[Task],
    args: argparse.Namespace,
    logs: Path,
) -> list[dict]:
    return [run_task(task, args, logs) for task in tasks]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--sequence-index-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--gpu-count", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--micro-rows", type=int, default=256)
    parser.add_argument("--predict-batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.max_workers > args.gpu_count:
        raise ValueError("one process per GPU is required")
    logs = args.run_root / args.stage / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tasks = task_matrix(args.stage, args.gpu_count)
    manifest_path = args.run_root / args.stage / "controller_manifest.json"
    manifest = {
        "stage": args.stage,
        "status": "running",
        "worker_type": "GPU",
        "worker_id": os.environ.get("CSM_WORKER_ID", "unknown"),
        "gpu_type": os.environ.get("CSM_GPU_TYPE", "unknown"),
        "gpu_count": args.gpu_count,
        "concurrency": args.max_workers,
        "shard_strategy": "(model, seed, fold), one process per GPU",
        "dataset_root": str(args.dataset_root),
        "sequence_index_root": str(args.sequence_index_root),
        "output_root": str(args.output_root),
        "feature_count": 564,
        "feature_hash": (
            "a41ad6527a41046ce9a83cc570c241dc2c91371bdc8d90c47a55584861e07828"
        ),
        "target": "legacy_label_rank_5d",
        "loss": "date_balanced_mse",
        "seeds": sorted({item.seed for item in tasks}),
        "folds": sorted({item.fold for item in tasks}),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "tasks": [],
    }
    write_json(manifest_path, manifest)
    results = []
    queues = [
        [task for task in tasks if task.gpu == gpu]
        for gpu in range(args.gpu_count)
    ]
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(run_gpu_queue, queue, args, logs): gpu
            for gpu, queue in enumerate(queues)
            if queue
        }
        for future in as_completed(futures):
            for result in future.result():
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                manifest["tasks"] = sorted(
                    results, key=lambda item: item["name"]
                )
                write_json(manifest_path, manifest)
    failed = [item for item in results if item["status"] == "failed"]
    manifest["status"] = "failed" if failed else "succeeded"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    if not failed:
        write_json(
            args.run_root / args.stage / "_SUCCESS.json",
            {
                "status": "PASS",
                "task_count": len(results),
                "completed_at": manifest["completed_at"],
            },
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
