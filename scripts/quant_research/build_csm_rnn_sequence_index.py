#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from csm_mlp.data import sha256_file
from csm_mlp.runner import write_json


def build_index(
    dataset_root: Path,
    output_root: Path,
    sequence_length: int = 20,
    first_year: int = 2014,
    last_year: int = 2025,
) -> dict:
    if sequence_length != 20:
        raise ValueError("CSM-V3 index is frozen at 20 observations")
    if output_root.exists():
        success = output_root / "_SUCCESS.json"
        if success.exists():
            return json.loads((output_root / "manifest.json").read_text())
        raise FileExistsError(f"incomplete output exists: {output_root}")
    staging = output_root.with_name(f".{output_root.name}.partial.{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    sources = []
    frames = []
    offset = 0
    for year in range(first_year, last_year + 1):
        relative = Path("canonical") / f"year={year}"
        root = dataset_root / relative
        manifest_path = root / "manifest.json"
        if not (root / "_SUCCESS.json").exists():
            raise ValueError(f"incomplete canonical year: {year}")
        manifest = json.loads(manifest_path.read_text())
        index = pd.read_parquet(
            root / "row_index.parquet", columns=["datetime", "instrument"]
        )
        rows = len(index)
        if rows != int(manifest["rows"]):
            raise ValueError(f"canonical rows mismatch: {year}")
        current = index.copy()
        current["global_id"] = np.arange(offset, offset + rows, dtype=np.int32)
        frames.append(current)
        sources.append(
            {
                "year": year,
                "rows": rows,
                "global_offset": offset,
                "canonical_path": str(relative),
                "canonical_manifest_hash": sha256_file(manifest_path),
                "row_index_hash": sha256_file(root / "row_index.parquet"),
            }
        )
        offset += rows
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(["instrument", "datetime"]).any():
        raise ValueError("duplicate instrument-date keys in sequence universe")
    ordered = combined.sort_values(
        ["instrument", "datetime"], kind="mergesort"
    ).reset_index(drop=True)
    gids = ordered["global_id"].to_numpy(dtype=np.int32)
    instruments = ordered["instrument"].to_numpy()
    boundaries = np.flatnonzero(instruments[1:] != instruments[:-1]) + 1
    starts = np.empty(len(ordered), dtype=np.int32)
    for start, end in zip(
        np.concatenate(([0], boundaries)),
        np.concatenate((boundaries, [len(ordered)])),
    ):
        starts[start:end] = start
    positions = np.arange(len(ordered), dtype=np.int32)
    within = positions - starts
    sequence = np.full(
        (len(ordered), sequence_length), -1, dtype=np.int32
    )
    for lag in range(sequence_length):
        valid = within >= lag
        sequence[gids[valid], sequence_length - 1 - lag] = gids[
            positions[valid] - lag
        ]
    lengths = np.minimum(within + 1, sequence_length).astype(np.uint8)
    lengths_by_gid = np.empty_like(lengths)
    lengths_by_gid[gids] = lengths
    dates = combined["datetime"].to_numpy(dtype="datetime64[ns]")
    for source in sources:
        year = int(source["year"])
        begin = int(source["global_offset"])
        end = begin + int(source["rows"])
        part = staging / f"year={year}"
        part.mkdir()
        current_sequence = sequence[begin:end]
        current_lengths = lengths_by_gid[begin:end]
        np.save(part / "sequence_indices.int32.npy", current_sequence)
        np.save(part / "sequence_lengths.uint8.npy", current_lengths)
        current_gid = np.arange(begin, end, dtype=np.int32)
        for column in range(sequence_length):
            history_gid = current_sequence[:, column]
            valid = history_gid >= 0
            if np.any(dates[history_gid[valid]] > dates[current_gid[valid]]):
                raise ValueError(f"future sequence row detected: {year}")
        write_json(
            part / "_SUCCESS.json",
            {
                "year": year,
                "rows": int(source["rows"]),
                "indices_hash": sha256_file(
                    part / "sequence_indices.int32.npy"
                ),
                "lengths_hash": sha256_file(
                    part / "sequence_lengths.uint8.npy"
                ),
            },
        )
    manifest = {
        "schema_version": 1,
        "experiment": "CSM-V3-LSTM-GRU",
        "sequence_contract": "same_instrument_last_20_observed_days_including_current",
        "sequence_length": sequence_length,
        "padding": "right_zero_with_explicit_length",
        "first_year": first_year,
        "last_year": last_year,
        "total_rows": len(combined),
        "sources": sources,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(staging / "manifest.json", manifest)
    write_json(
        staging / "_SUCCESS.json",
        {
            "status": "PASS",
            "manifest_hash": sha256_file(staging / "manifest.json"),
            "year_count": len(sources),
            "total_rows": len(combined),
        },
    )
    staging.replace(output_root)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--first-year", type=int, default=2014)
    parser.add_argument("--last-year", type=int, default=2025)
    args = parser.parse_args()
    print(
        json.dumps(
            build_index(
                args.dataset_root,
                args.output_root,
                args.sequence_length,
                args.first_year,
                args.last_year,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
