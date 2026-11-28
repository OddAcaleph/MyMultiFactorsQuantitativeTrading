#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from csm_mlp.data import MLPDataModule
from csm_mlp.runner import write_json


MODELS = ("lstm", "gru")
FOLDS = (2022, 2025)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--smoke-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--gpu-memory-gib", required=True, type=float)
    args = parser.parse_args()
    rows = []
    failures = []
    for model in MODELS:
        expected_parameters = 456_513 if model == "lstm" else 461_697
        for fold in FOLDS:
            root = args.smoke_root / model / "seed=42" / f"fold={fold}"
            name = f"{model}_seed42_fold{fold}"
            if not (root / "_SUCCESS.json").exists():
                failures.append(f"{name}: missing _SUCCESS")
                continue
            metadata = json.loads((root / "metadata.json").read_text())
            curve = pd.read_csv(root / "training" / "training_curve.csv")
            prediction = pd.read_parquet(
                root / "final" / "predictions.parquet"
            )
            expected = MLPDataModule(
                args.dataset_root, fold, "recommended"
            ).test().selected_index()
            key_equal = prediction[["datetime", "instrument"]].equals(
                expected[["datetime", "instrument"]]
            )
            peak = float(curve["gpu_peak_memory_gib"].max())
            checks = {
                "epochs": len(curve) == 2,
                "finite_curve": bool(
                    np.isfinite(
                        curve.select_dtypes("number").to_numpy()
                    ).all()
                ),
                "row_count": len(prediction) == len(expected),
                "row_order": key_equal,
                "parameter_count": (
                    metadata["model"]["parameter_count"] == expected_parameters
                ),
                "checkpoint_direct": metadata["model"][
                    "checkpoint_reused_directly_for_test"
                ],
                "memory_below_85pct": peak < args.gpu_memory_gib * 0.85,
            }
            for key, passed in checks.items():
                if not passed:
                    failures.append(f"{name}: {key}")
            rows.append(
                {
                    "task": name,
                    "rows": len(prediction),
                    "epochs": len(curve),
                    "peak_gpu_memory_gib": peak,
                    **checks,
                }
            )
    logs = args.run_root / "logs"
    forbidden = (
        "No visible GPU",
        "setting device to CPU",
        "Device is changed from GPU to CPU",
        "non-finite",
        "Traceback",
    )
    for path in sorted(logs.glob("*.log")):
        text = path.read_text(errors="replace")
        for phrase in forbidden:
            if phrase.lower() in text.lower():
                failures.append(f"{path.name}: contains {phrase}")
    result = {
        "status": "PASS" if not failures else "FAIL",
        "tasks": rows,
        "failures": failures,
    }
    write_json(args.run_root / "validation.json", result)
    pd.DataFrame(rows).to_csv(
        args.run_root / "validation_tasks.csv", index=False
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
