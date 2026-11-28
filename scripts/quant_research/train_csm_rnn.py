#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from csm_rnn.config import RNNExperimentConfig
from csm_rnn.runner import RNNFoldRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one CSM-V3 RNN fold.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--sequence-index-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model-type", required=True, choices=("lstm", "gru"))
    parser.add_argument("--fold-year", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--dates-per-batch", type=int, default=16)
    parser.add_argument("--train-rows-per-date", type=int, default=500)
    parser.add_argument("--micro-rows", type=int, default=256)
    parser.add_argument("--predict-batch-size", type=int, default=1024)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = RNNExperimentConfig(
        dataset_root=args.dataset_root,
        sequence_index_root=args.sequence_index_root,
        output_root=args.output_root,
        model_type=args.model_type,
        seed=args.seed,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        patience=args.patience,
        dates_per_batch=args.dates_per_batch,
        train_rows_per_date=args.train_rows_per_date,
        micro_rows=args.micro_rows,
        predict_batch_size=args.predict_batch_size,
        precision=args.precision,
    )
    result = RNNFoldRunner(config).run(args.fold_year, resume=args.resume)
    print(
        json.dumps(
            {
                "test_year": result.test_year,
                "status": result.status,
                "output_path": str(result.output_path),
                "metrics": result.metrics,
                "resumed": result.resumed,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
