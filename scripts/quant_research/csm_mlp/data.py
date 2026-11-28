from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_array(path: Path, dtype: str, ndim: int) -> np.ndarray:
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.dtype != np.dtype(dtype) or values.ndim != ndim:
        raise ValueError(
            f"{path}: expected dtype={dtype}, ndim={ndim}; "
            f"got dtype={values.dtype}, ndim={values.ndim}"
        )
    return values


@dataclass(frozen=True)
class MLPFeatureView:
    mode: str
    continuous_indices: np.ndarray
    binary_indices: np.ndarray
    missing_indices: np.ndarray
    continuous_features: tuple[str, ...]
    binary_features: tuple[str, ...]
    missing_features: tuple[str, ...]
    output_features: tuple[str, ...]
    output_feature_hash: str

    @property
    def input_count(self) -> int:
        return len(self.output_features)

    @classmethod
    def from_manifest(cls, manifest: dict, mode: str) -> "MLPFeatureView":
        view = manifest["mode_views"][mode]
        if int(view["model_input_count"]) != len(view["output_features"]):
            raise ValueError(f"{mode}: model input count mismatch")
        return cls(
            mode=mode,
            continuous_indices=np.asarray(
                view["continuous_indices"], dtype=np.int64
            ),
            binary_indices=np.asarray(view["binary_indices"], dtype=np.int64),
            missing_indices=np.asarray(view["missing_indices"], dtype=np.int64),
            continuous_features=tuple(view["continuous_features"]),
            binary_features=tuple(view["binary_features"]),
            missing_features=tuple(view["missing_features"]),
            output_features=tuple(view["output_features"]),
            output_feature_hash=str(view["output_feature_hash"]),
        )


class YearTensor:
    def __init__(self, dataset_root: Path, relative_path: str, expected_hash: str):
        self.path = dataset_root / relative_path
        manifest_path = self.path / "manifest.json"
        if not (self.path / "_SUCCESS.json").exists():
            raise ValueError(f"incomplete canonical year: {self.path}")
        if sha256_file(manifest_path) != expected_hash:
            raise ValueError(f"canonical manifest hash mismatch: {self.path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.manifest_hash = expected_hash
        self.continuous = _load_array(
            self.path / "X_continuous.float32.npy", "float32", 2
        )
        self.binary = _load_array(
            self.path / "X_binary.uint8.npy", "uint8", 2
        )
        self.missing = _load_array(
            self.path / "X_missing.uint8.npy", "uint8", 2
        )
        self.target = _load_array(self.path / "y.float32.npy", "float32", 1)
        self.target_valid = _load_array(
            self.path / "y_valid.uint8.npy", "uint8", 1
        )
        rows = int(self.manifest["rows"])
        if not all(
            len(values) == rows
            for values in (
                self.continuous,
                self.binary,
                self.missing,
                self.target,
                self.target_valid,
            )
        ):
            raise ValueError(f"canonical row count mismatch: {self.path}")
        self._row_index: pd.DataFrame | None = None
        self.cached_in_memory = False

    @property
    def row_index(self) -> pd.DataFrame:
        if self._row_index is None:
            frame = pd.read_parquet(self.path / "row_index.parquet")
            frame["datetime"] = pd.to_datetime(frame["datetime"], errors="raise")
            self._row_index = frame
        return self._row_index

    def cache_in_memory(self) -> int:
        if self.cached_in_memory:
            return 0
        attributes = (
            "continuous",
            "binary",
            "missing",
            "target",
            "target_valid",
        )
        total_bytes = 0
        for attribute in attributes:
            values = np.array(
                getattr(self, attribute),
                copy=True,
                order="C",
            )
            setattr(self, attribute, values)
            total_bytes += int(values.nbytes)
        _ = self.row_index
        self.cached_in_memory = True
        return total_bytes


@dataclass(frozen=True)
class DateSlice:
    shard_index: int
    date: pd.Timestamp
    rows: np.ndarray


@dataclass(frozen=True)
class BatchPlan:
    date_slices: tuple[DateSlice, ...]
    sampled_rows: int


@dataclass
class MLPBatchCPU:
    continuous: np.ndarray
    binary: np.ndarray
    missing: np.ndarray
    target: np.ndarray
    target_valid: np.ndarray
    date_offsets: np.ndarray


@dataclass
class MLPBatch:
    continuous: torch.Tensor
    binary: torch.Tensor
    missing: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    date_offsets: torch.Tensor

    @property
    def rows(self) -> int:
        return int(self.target.shape[0])


@dataclass
class SplitYear:
    year: int
    tensor: YearTensor
    selected_rows: np.ndarray


class MLPFoldTensorStore:
    def __init__(
        self,
        dataset_root: Path,
        fold_year: int,
        phase: str,
        split: str,
        mode: str,
        tensor_cache: dict[str, YearTensor] | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.fold_year = int(fold_year)
        self.phase = phase
        self.split = split
        fold_path = self.dataset_root / "folds" / f"fold={fold_year}"
        if not (fold_path / "_SUCCESS.json").exists():
            raise ValueError(f"incomplete fold: {fold_path}")
        self.fold_manifest = json.loads(
            (fold_path / "manifest.json").read_text()
        )
        self.feature_view = MLPFeatureView.from_manifest(
            self.fold_manifest, mode
        )
        split_manifest = self.fold_manifest["phases"][phase]["splits"][split]
        self.expected_rows = int(split_manifest["rows"])
        self.tensor_cache = tensor_cache if tensor_cache is not None else {}
        self.years: list[SplitYear] = []
        for reference in split_manifest["year_references"]:
            cache_key = str(reference["canonical_path"])
            if cache_key not in self.tensor_cache:
                self.tensor_cache[cache_key] = YearTensor(
                    self.dataset_root,
                    reference["canonical_path"],
                    reference["canonical_manifest_hash"],
                )
            tensor = self.tensor_cache[cache_key]
            if tensor.manifest_hash != reference["canonical_manifest_hash"]:
                raise ValueError(
                    f"conflicting canonical hash: {reference['canonical_path']}"
                )
            selection = reference["selection"]
            if selection["kind"] == "all":
                selected = np.arange(selection["rows"], dtype=np.int64)
            elif selection["kind"] == "row_indices":
                path = self.dataset_root / selection["row_indices_path"]
                if sha256_file(path) != selection["row_indices_hash"]:
                    raise ValueError(f"selection hash mismatch: {path}")
                selected = np.load(path, allow_pickle=False)
                if selected.dtype != np.int64 or selected.ndim != 1:
                    raise ValueError(f"invalid selection array: {path}")
            else:
                raise ValueError(f"unsupported selection: {selection['kind']}")
            if len(selected) != int(selection["selected_rows"]):
                raise ValueError(f"selection row count mismatch year={reference['year']}")
            self.years.append(
                SplitYear(int(reference["year"]), tensor, selected)
            )
        if sum(len(item.selected_rows) for item in self.years) != self.expected_rows:
            raise ValueError(
                f"split row count mismatch fold={fold_year} {phase}/{split}"
            )
        self._date_slices: list[DateSlice] | None = None

    @property
    def rows(self) -> int:
        return self.expected_rows

    def date_slices(self, valid_targets_only: bool = True) -> list[DateSlice]:
        if self._date_slices is not None and valid_targets_only:
            return self._date_slices
        result: list[DateSlice] = []
        for shard_index, item in enumerate(self.years):
            selected = item.selected_rows
            if valid_targets_only:
                valid = np.asarray(item.tensor.target_valid[selected]).astype(bool)
                selected = selected[valid]
            if not len(selected):
                continue
            dates = item.tensor.row_index.iloc[selected]["datetime"].to_numpy(
                dtype="datetime64[ns]"
            )
            boundaries = np.flatnonzero(dates[1:] != dates[:-1]) + 1
            offsets = np.concatenate(([0], boundaries, [len(selected)]))
            for start, end in zip(offsets[:-1], offsets[1:]):
                rows = selected[int(start) : int(end)]
                result.append(
                    DateSlice(
                        shard_index=shard_index,
                        date=pd.Timestamp(dates[int(start)]),
                        rows=rows,
                    )
                )
        result.sort(key=lambda item: item.date)
        if valid_targets_only:
            self._date_slices = result
        return result

    def take(self, slices: Sequence[DateSlice]) -> MLPBatchCPU:
        continuous_parts = []
        binary_parts = []
        missing_parts = []
        target_parts = []
        valid_parts = []
        offsets = [0]
        view = self.feature_view
        for date_slice in slices:
            item = self.years[date_slice.shard_index]
            rows = date_slice.rows
            continuous_parts.append(
                np.asarray(
                    item.tensor.continuous[rows][:, view.continuous_indices],
                    dtype=np.float32,
                )
            )
            binary_parts.append(
                np.asarray(
                    item.tensor.binary[rows][:, view.binary_indices],
                    dtype=np.float32,
                )
            )
            missing_parts.append(
                np.asarray(
                    item.tensor.missing[rows][:, view.missing_indices],
                    dtype=np.float32,
                )
            )
            target_parts.append(
                np.asarray(item.tensor.target[rows], dtype=np.float32)
            )
            valid_parts.append(
                np.asarray(item.tensor.target_valid[rows], dtype=np.uint8)
            )
            offsets.append(offsets[-1] + len(rows))
        if not offsets[-1]:
            raise ValueError("empty batch plan")
        return MLPBatchCPU(
            continuous=np.concatenate(continuous_parts),
            binary=np.concatenate(binary_parts),
            missing=np.concatenate(missing_parts),
            target=np.concatenate(target_parts),
            target_valid=np.concatenate(valid_parts),
            date_offsets=np.asarray(offsets, dtype=np.int64),
        )

    def iter_prediction_chunks(
        self, batch_size: int
    ) -> Iterator[tuple[MLPBatchCPU, pd.DataFrame]]:
        view = self.feature_view
        for item in self.years:
            selected = item.selected_rows
            for start in range(0, len(selected), batch_size):
                rows = selected[start : start + batch_size]
                batch = MLPBatchCPU(
                    continuous=np.asarray(
                        item.tensor.continuous[rows][:, view.continuous_indices],
                        dtype=np.float32,
                    ),
                    binary=np.asarray(
                        item.tensor.binary[rows][:, view.binary_indices],
                        dtype=np.float32,
                    ),
                    missing=np.asarray(
                        item.tensor.missing[rows][:, view.missing_indices],
                        dtype=np.float32,
                    ),
                    target=np.asarray(item.tensor.target[rows], dtype=np.float32),
                    target_valid=np.asarray(
                        item.tensor.target_valid[rows], dtype=np.uint8
                    ),
                    date_offsets=np.asarray([0, len(rows)], dtype=np.int64),
                )
                index = item.tensor.row_index.iloc[rows].reset_index(drop=True)
                yield batch, index

    def selected_index(self) -> pd.DataFrame:
        parts = [
            item.tensor.row_index.iloc[item.selected_rows].copy()
            for item in self.years
        ]
        return pd.concat(parts, ignore_index=True)


class DateBalancedBatchSampler:
    def __init__(
        self,
        store: MLPFoldTensorStore,
        dates_per_batch: int,
        rows_per_date: int,
        seed: int,
    ) -> None:
        self.store = store
        self.dates_per_batch = int(dates_per_batch)
        self.rows_per_date = int(rows_per_date)
        self.seed = int(seed)
        self.groups = store.date_slices(valid_targets_only=True)
        if not self.groups:
            raise ValueError("training split has no valid dates")

    def __len__(self) -> int:
        return math.ceil(len(self.groups) / self.dates_per_batch)

    def plans(self, epoch: int) -> Iterator[BatchPlan]:
        rng = np.random.default_rng(self.seed + int(epoch) * 1_000_003)
        order = rng.permutation(len(self.groups))
        for start in range(0, len(order), self.dates_per_batch):
            selected_groups = []
            sampled_rows = 0
            for position in order[start : start + self.dates_per_batch]:
                group = self.groups[int(position)]
                rows = group.rows
                if len(rows) > self.rows_per_date:
                    date_seed = (
                        self.seed
                        + int(epoch) * 1_000_003
                        + int(group.date.value // 86_400_000_000_000)
                    )
                    date_rng = np.random.default_rng(date_seed)
                    rows = np.sort(
                        date_rng.choice(
                            rows,
                            size=self.rows_per_date,
                            replace=False,
                        )
                    )
                selected_groups.append(
                    DateSlice(group.shard_index, group.date, rows)
                )
                sampled_rows += len(rows)
            yield BatchPlan(tuple(selected_groups), sampled_rows)


class MLPDataBatcher:
    def __init__(self, store: MLPFoldTensorStore, device: torch.device):
        self.store = store
        self.device = device

    def _tensor(self, values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(values)).to(dtype=dtype)
        if self.device.type == "cuda":
            tensor = tensor.pin_memory().to(self.device, non_blocking=True)
        else:
            tensor = tensor.to(self.device)
        return tensor

    def load(self, plan: BatchPlan) -> MLPBatch:
        batch = self.store.take(plan.date_slices)
        return MLPBatch(
            continuous=self._tensor(batch.continuous, torch.float32),
            binary=self._tensor(batch.binary, torch.float32),
            missing=self._tensor(batch.missing, torch.float32),
            target=self._tensor(batch.target, torch.float32),
            target_valid=self._tensor(batch.target_valid, torch.bool),
            date_offsets=torch.from_numpy(
                np.ascontiguousarray(batch.date_offsets)
            ).to(dtype=torch.int64),
        )

    def prediction_batch(self, batch: MLPBatchCPU) -> MLPBatch:
        return MLPBatch(
            continuous=self._tensor(batch.continuous, torch.float32),
            binary=self._tensor(batch.binary, torch.float32),
            missing=self._tensor(batch.missing, torch.float32),
            target=self._tensor(batch.target, torch.float32),
            target_valid=self._tensor(batch.target_valid, torch.bool),
            date_offsets=torch.from_numpy(
                np.ascontiguousarray(batch.date_offsets)
            ).to(dtype=torch.int64),
        )


class MLPDataModule:
    def __init__(self, dataset_root: Path, fold_year: int, mode: str):
        self.dataset_root = Path(dataset_root)
        self.fold_year = int(fold_year)
        self.mode = mode
        self._stores: dict[tuple[str, str], MLPFoldTensorStore] = {}
        self._tensor_cache: dict[str, YearTensor] = {}

    def store(self, phase: str, split: str) -> MLPFoldTensorStore:
        key = (phase, split)
        if key not in self._stores:
            self._stores[key] = MLPFoldTensorStore(
                self.dataset_root,
                self.fold_year,
                phase,
                split,
                self.mode,
                tensor_cache=self._tensor_cache,
            )
        return self._stores[key]

    def train(self) -> MLPFoldTensorStore:
        return self.store("tuning", "train")

    def tuning_train(self) -> MLPFoldTensorStore:
        return self.train()

    def validation(self) -> MLPFoldTensorStore:
        return self.store("tuning", "validation")

    def test(self) -> MLPFoldTensorStore:
        return self.store("evaluation", "test")

    def cache_all_in_memory(self) -> dict:
        for phase, split in (
            ("tuning", "train"),
            ("tuning", "validation"),
            ("evaluation", "test"),
        ):
            self.store(phase, split)
        rows = 0
        bytes_loaded = 0
        years = []
        for key in sorted(self._tensor_cache):
            tensor = self._tensor_cache[key]
            loaded = tensor.cache_in_memory()
            bytes_loaded += loaded
            rows += int(tensor.manifest["rows"])
            years.append(int(tensor.manifest["source_year"]))
            print(
                {
                    "event": "cache_year",
                    "year": int(tensor.manifest["source_year"]),
                    "rows": int(tensor.manifest["rows"]),
                    "loaded_gib": loaded / (1024**3),
                },
                flush=True,
            )
        return {
            "years": years,
            "year_count": len(years),
            "rows": rows,
            "loaded_bytes": bytes_loaded,
            "loaded_gib": bytes_loaded / (1024**3),
        }
