from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import torch

from csm_mlp.data import (
    BatchPlan,
    DateSlice,
    MLPDataModule,
    MLPFoldTensorStore,
    YearTensor,
    sha256_file,
)


@dataclass
class RNNBatchCPU:
    values: np.ndarray
    lengths: np.ndarray
    target: np.ndarray
    target_valid: np.ndarray
    date_offsets: np.ndarray


@dataclass
class RNNBatch:
    values: torch.Tensor
    lengths: torch.Tensor
    target: torch.Tensor
    target_valid: torch.Tensor
    date_offsets: torch.Tensor

    @property
    def rows(self) -> int:
        return int(self.target.shape[0])


class SequenceUniverse:
    def __init__(
        self,
        dataset_root: Path,
        index_root: Path,
        sequence_length: int,
        tensor_cache: dict[str, YearTensor],
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.index_root = Path(index_root)
        success_path = self.index_root / "_SUCCESS.json"
        manifest_path = self.index_root / "manifest.json"
        if not success_path.exists() or not manifest_path.exists():
            raise ValueError(f"incomplete sequence index: {self.index_root}")
        success = json.loads(success_path.read_text())
        if sha256_file(manifest_path) != success["manifest_hash"]:
            raise ValueError("sequence index manifest hash mismatch")
        self.manifest = json.loads(manifest_path.read_text())
        if int(self.manifest["sequence_length"]) != int(sequence_length):
            raise ValueError("sequence length differs from frozen index")
        self.sequence_length = int(sequence_length)
        self.sources = self.manifest["sources"]
        self.offsets = np.asarray(
            [int(item["global_offset"]) for item in self.sources]
            + [int(self.manifest["total_rows"])],
            dtype=np.int64,
        )
        self.tensors: list[YearTensor] = []
        self.indices: dict[int, np.ndarray] = {}
        self.lengths: dict[int, np.ndarray] = {}
        for source in self.sources:
            relative = str(source["canonical_path"])
            if relative not in tensor_cache:
                tensor_cache[relative] = YearTensor(
                    self.dataset_root,
                    relative,
                    str(source["canonical_manifest_hash"]),
                )
            self.tensors.append(tensor_cache[relative])
            year = int(source["year"])
            index_path = self.index_root / f"year={year}" / "sequence_indices.int32.npy"
            length_path = self.index_root / f"year={year}" / "sequence_lengths.uint8.npy"
            indices = np.load(index_path, mmap_mode="r", allow_pickle=False)
            lengths = np.load(length_path, mmap_mode="r", allow_pickle=False)
            if indices.dtype != np.int32 or indices.shape != (
                int(source["rows"]),
                self.sequence_length,
            ):
                raise ValueError(f"invalid sequence indices: {index_path}")
            if lengths.dtype != np.uint8 or len(lengths) != int(source["rows"]):
                raise ValueError(f"invalid sequence lengths: {length_path}")
            self.indices[year] = indices
            self.lengths[year] = lengths

    def sequence_refs(
        self, years: np.ndarray, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        result = np.full(
            (len(rows), self.sequence_length), -1, dtype=np.int32
        )
        lengths = np.zeros(len(rows), dtype=np.uint8)
        for year in np.unique(years):
            mask = years == year
            selected = rows[mask]
            result[mask] = self.indices[int(year)][selected]
            lengths[mask] = self.lengths[int(year)][selected]
        return result, lengths

    def gather_values(
        self,
        global_ids: np.ndarray,
        lengths: np.ndarray,
        feature_view,
    ) -> np.ndarray:
        rows, width = global_ids.shape
        shifted = np.full_like(global_ids, -1)
        columns = np.arange(width)[None, :]
        source_columns = columns + (width - lengths[:, None])
        valid = columns < lengths[:, None]
        row_grid = np.broadcast_to(
            np.arange(rows)[:, None], (rows, width)
        )
        shifted[valid] = global_ids[
            row_grid[valid], source_columns[valid]
        ]
        flat = shifted.reshape(-1)
        values = np.zeros(
            (len(flat), feature_view.input_count), dtype=np.float32
        )
        present = flat >= 0
        slots = np.searchsorted(self.offsets[1:], flat[present], side="right")
        present_positions = np.flatnonzero(present)
        c_end = len(feature_view.continuous_features)
        b_end = c_end + len(feature_view.binary_features)
        for slot in np.unique(slots):
            selected = slots == slot
            positions = present_positions[selected]
            local_rows = flat[positions] - self.offsets[int(slot)]
            tensor = self.tensors[int(slot)]
            values[positions, :c_end] = tensor.continuous[local_rows][
                :, feature_view.continuous_indices
            ]
            values[positions, c_end:b_end] = tensor.binary[local_rows][
                :, feature_view.binary_indices
            ]
            values[positions, b_end:] = tensor.missing[local_rows][
                :, feature_view.missing_indices
            ]
        return values.reshape(rows, width, feature_view.input_count)


class RNNFoldTensorStore:
    def __init__(
        self, base: MLPFoldTensorStore, universe: SequenceUniverse
    ) -> None:
        self.base = base
        self.universe = universe
        self.feature_view = base.feature_view

    @property
    def rows(self) -> int:
        return self.base.rows

    def date_slices(self, valid_targets_only: bool = True) -> list[DateSlice]:
        return self.base.date_slices(valid_targets_only)

    def _take_rows(
        self, shard_indices: np.ndarray, rows: np.ndarray, offsets: np.ndarray
    ) -> RNNBatchCPU:
        years = np.asarray(
            [self.base.years[int(slot)].year for slot in shard_indices],
            dtype=np.int16,
        )
        refs, lengths = self.universe.sequence_refs(years, rows)
        values = self.universe.gather_values(
            refs, lengths, self.feature_view
        )
        targets = np.empty(len(rows), dtype=np.float32)
        valid = np.empty(len(rows), dtype=np.uint8)
        for slot in np.unique(shard_indices):
            mask = shard_indices == slot
            tensor = self.base.years[int(slot)].tensor
            targets[mask] = tensor.target[rows[mask]]
            valid[mask] = tensor.target_valid[rows[mask]]
        return RNNBatchCPU(values, lengths, targets, valid, offsets)

    def take(self, slices: Sequence[DateSlice]) -> RNNBatchCPU:
        shard_indices = np.concatenate(
            [
                np.full(len(item.rows), item.shard_index, dtype=np.int16)
                for item in slices
            ]
        )
        rows = np.concatenate([item.rows for item in slices])
        offsets = np.cumsum(
            [0] + [len(item.rows) for item in slices], dtype=np.int64
        )
        return self._take_rows(shard_indices, rows, offsets)

    def iter_date_microbatches(
        self, plan: BatchPlan, micro_rows: int
    ) -> Iterator[tuple[RNNBatchCPU, int, int]]:
        date_count = len(plan.date_slices)
        for item in plan.date_slices:
            valid_total = int(
                np.asarray(
                    self.base.years[item.shard_index]
                    .tensor.target_valid[item.rows]
                ).sum()
            )
            if valid_total < 1:
                continue
            for start in range(0, len(item.rows), micro_rows):
                current = DateSlice(
                    item.shard_index,
                    item.date,
                    item.rows[start : start + micro_rows],
                )
                yield self.take((current,)), valid_total, date_count

    def iter_prediction_chunks(
        self, batch_size: int
    ) -> Iterator[tuple[RNNBatchCPU, pd.DataFrame]]:
        for shard_index, item in enumerate(self.base.years):
            selected = item.selected_rows
            for start in range(0, len(selected), batch_size):
                rows = selected[start : start + batch_size]
                shard_indices = np.full(
                    len(rows), shard_index, dtype=np.int16
                )
                batch = self._take_rows(
                    shard_indices,
                    rows,
                    np.asarray([0, len(rows)], dtype=np.int64),
                )
                index = item.tensor.row_index.iloc[rows].reset_index(drop=True)
                yield batch, index

    def selected_index(self) -> pd.DataFrame:
        return self.base.selected_index()


class RNNDataModule:
    def __init__(
        self,
        dataset_root: Path,
        index_root: Path,
        fold_year: int,
        mode: str,
        sequence_length: int,
    ) -> None:
        self.base = MLPDataModule(dataset_root, fold_year, mode)
        self.universe = SequenceUniverse(
            dataset_root,
            index_root,
            sequence_length,
            self.base._tensor_cache,
        )
        self._stores: dict[str, RNNFoldTensorStore] = {}

    def _store(self, name: str, base: MLPFoldTensorStore) -> RNNFoldTensorStore:
        if name not in self._stores:
            self._stores[name] = RNNFoldTensorStore(base, self.universe)
        return self._stores[name]

    def train(self) -> RNNFoldTensorStore:
        return self._store("train", self.base.train())

    def validation(self) -> RNNFoldTensorStore:
        return self._store("validation", self.base.validation())

    def test(self) -> RNNFoldTensorStore:
        return self._store("test", self.base.test())

    def cache_all_in_memory(self) -> dict:
        self.train()
        self.validation()
        self.test()
        rows = 0
        years = []
        for tensor in self.universe.tensors:
            rows += int(tensor.manifest["rows"])
            years.append(int(tensor.manifest["source_year"]))
            _ = tensor.row_index
        return {
            "strategy": "shared_read_only_memmap",
            "years": years,
            "year_count": len(years),
            "rows": rows,
            "loaded_bytes": 0,
            "loaded_gib": 0.0,
        }


class RNNDataBatcher:
    def __init__(self, device: torch.device):
        self.device = device

    def _tensor(self, values: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(values)).to(dtype=dtype)
        if self.device.type == "cuda":
            return tensor.pin_memory().to(self.device, non_blocking=True)
        return tensor.to(self.device)

    def load(self, batch: RNNBatchCPU) -> RNNBatch:
        return RNNBatch(
            values=self._tensor(batch.values, torch.float32),
            lengths=torch.from_numpy(
                np.ascontiguousarray(batch.lengths.astype(np.int64))
            ),
            target=self._tensor(batch.target, torch.float32),
            target_valid=self._tensor(batch.target_valid, torch.bool),
            date_offsets=torch.from_numpy(
                np.ascontiguousarray(batch.date_offsets)
            ).to(dtype=torch.int64),
        )
