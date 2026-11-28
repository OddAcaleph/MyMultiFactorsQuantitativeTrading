from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_csm_rnn_sequence_index import build_index  # noqa: E402
from aggregate_csm_rnn_perturbations import (  # noqa: E402
    BASELINE_INVARIANTS,
    ensemble,
)
from csm_rnn.model import RecurrentRegressor  # noqa: E402
from csm_mlp.trainer import date_balanced_mse  # noqa: E402
from run_csm_v3_postprocess import select_architecture  # noqa: E402
from run_csm_v3_backtest_after_selection import completed_backtest  # noqa: E402
from build_csm_v3_final_report import (  # noqa: E402
    monotonic_steps,
    validate_actual_return_deciles,
    validate_deciles,
)


def _canonical_year(
    root: Path, year: int, rows: list[tuple[str, str]]
) -> None:
    target = root / "canonical" / f"year={year}"
    target.mkdir(parents=True)
    frame = pd.DataFrame(rows, columns=["datetime", "instrument"])
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame.to_parquet(target / "row_index.parquet", index=False)
    (target / "manifest.json").write_text(
        json.dumps({"rows": len(frame), "source_year": year}) + "\n"
    )
    (target / "_SUCCESS.json").write_text("{}\n")


def test_sequence_index_crosses_year_and_never_uses_future(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _canonical_year(
        dataset,
        2020,
        [
            ("2020-12-29", "AAA"),
            ("2020-12-29", "BBB"),
            ("2020-12-30", "AAA"),
            ("2020-12-31", "AAA"),
        ],
    )
    _canonical_year(
        dataset,
        2021,
        [
            ("2021-01-04", "AAA"),
            ("2021-01-04", "BBB"),
            ("2021-01-05", "AAA"),
        ],
    )
    output = tmp_path / "sequence"
    manifest = build_index(dataset, output, 20, 2020, 2021)
    assert manifest["total_rows"] == 7
    indices = np.load(
        output / "year=2021" / "sequence_indices.int32.npy"
    )
    lengths = np.load(
        output / "year=2021" / "sequence_lengths.uint8.npy"
    )
    assert lengths.tolist() == [4, 2, 5]
    assert indices[0, -4:].tolist() == [0, 2, 3, 4]
    assert indices[1, -2:].tolist() == [1, 5]
    assert indices[2, -5:].tolist() == [0, 2, 3, 4, 6]
    assert np.all(indices[:, :-5] == -1)


def test_parameter_budget_and_right_padding_are_stable() -> None:
    torch.manual_seed(42)
    for kind, hidden, expected in (
        ("lstm", 152, 456_513),
        ("gru", 192, 461_697),
    ):
        model = RecurrentRegressor(564, kind, hidden).eval()
        assert model.parameter_count == expected
        observed = torch.randn(3, 7, 564)
        short = model(observed, torch.tensor([7, 7, 7]))
        padded = torch.zeros(3, 20, 564)
        padded[:, :7] = observed
        long = model(padded, torch.tensor([7, 7, 7]))
        assert torch.allclose(short, long, atol=1e-6, rtol=1e-6)


def test_microbatch_date_loss_has_same_gradient_as_full_loss() -> None:
    prediction = torch.tensor(
        [0.2, -0.3, 0.8, 0.5, -0.7, 0.1],
        dtype=torch.float64,
        requires_grad=True,
    )
    target = torch.tensor(
        [0.0, -0.1, 0.4, 0.6, -0.4, 0.2], dtype=torch.float64
    )
    valid = torch.ones(6, dtype=torch.bool)
    offsets = torch.tensor([0, 4, 6])
    full = date_balanced_mse(prediction, target, valid, offsets)
    full.backward()
    expected = prediction.grad.detach().clone()

    chunked_prediction = prediction.detach().clone().requires_grad_(True)
    for start, end, date_rows in ((0, 2, 4), (2, 4, 4), (4, 6, 2)):
        error = chunked_prediction[start:end] - target[start:end]
        loss = (error * error).sum() / (date_rows * 2)
        loss.backward()
    assert torch.allclose(chunked_prediction.grad, expected, atol=1e-12)


def test_perturbation_ensemble_preserves_contract_and_averages() -> None:
    base = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2022-01-04", "2022-01-05"]),
            "instrument": ["AAA", "BBB"],
            "end_5d_date": pd.to_datetime(["2022-01-11", "2022-01-12"]),
            "legacy_label_rank_5d": [0.1, 0.9],
            "legacy_label_5d": [-0.02, 0.03],
            "exec_ret_rank_5d": [0.2, 0.8],
            "exec_ret_5d": [-0.01, 0.02],
            "source_year": [2022, 2022],
            "y": [-0.8, 0.8],
            "y_valid": [1, 1],
            "test_year": [2022, 2022],
            "sequence_length": [20, 20],
        }
    )
    frames = {}
    for seed, predictions in (
        (42, [0.1, 0.7]),
        (1042, [0.2, 0.8]),
        (10042, [0.3, 0.9]),
    ):
        frames[seed] = base.assign(pred=predictions)
    result = ensemble(frames)
    assert result["pred"].tolist() == pytest.approx([0.2, 0.8])
    assert result[["datetime", "instrument"]].equals(
        base[["datetime", "instrument"]]
    )
    perturbed = result.copy()
    perturbed["sequence_length"] = 1
    assert perturbed[BASELINE_INVARIANTS].equals(
        result[BASELINE_INVARIANTS]
    )


def test_architecture_selection_uses_validation_only(tmp_path: Path) -> None:
    rows = []
    for model, legacy, executable, smooth, test_ic in (
        ("lstm", 0.051, 0.047, 0.44, -0.10),
        ("gru", 0.049, 0.050, 0.42, 0.20),
    ):
        for fold in range(12):
            rows.append(
                {
                    "model": model,
                    "validation_legacy_rank_ic": legacy,
                    "validation_exec_rank_ic": executable,
                    "validation_smooth_l1": smooth,
                    "train_seconds": 100 + fold,
                    "test_legacy_rank_ic": test_ic,
                }
            )
    source = tmp_path / "training_diagnostics.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    selected, ranking = select_architecture(source)
    assert selected == "lstm"
    assert ranking["model"].tolist() == ["lstm", "gru"]


def test_completed_backtest_requires_all_five_phases(tmp_path: Path) -> None:
    root = tmp_path / "backtest"
    analysis = root / "analysis"
    analysis.mkdir(parents=True)
    (analysis / "summary.json").write_text('{"status": "PASS"}\n')
    for name in (
        "phase_metrics.csv",
        "execution_summary.csv",
        "combined_portfolio_metrics.csv",
    ):
        (analysis / name).write_text("value\n1\n")
    for phase in range(5):
        phase_root = root / f"top30_drop6_equal_phase{phase}"
        phase_root.mkdir()
        (phase_root / "metrics.json").write_text("{}\n")
    assert completed_backtest(root)
    (root / "top30_drop6_equal_phase4" / "metrics.json").unlink()
    assert not completed_backtest(root)


def test_decile_validation_and_monotonicity() -> None:
    frame = pd.DataFrame(
        {
            "decile": range(1, 11),
            "date_count": [20] * 10,
            "rows_mean": [80.0] * 10,
            "prediction_mean": np.linspace(-0.2, 0.2, 10),
            "legacy_rank_mean": np.linspace(0.45, 0.55, 10),
            "exec_rank_mean": np.linspace(0.46, 0.54, 10),
            "legacy_return_mean": np.linspace(-0.02, 0.03, 10),
            "exec_return_mean": np.linspace(-0.02, 0.02, 10),
        }
    )
    validated = validate_deciles(frame.sample(frac=1, random_state=42), "test")
    assert validated["decile"].tolist() == list(range(1, 11))
    assert monotonic_steps(validated, "legacy_rank_mean") == 9
    validated.loc[6, "legacy_rank_mean"] = validated.loc[5, "legacy_rank_mean"] - 0.01
    assert monotonic_steps(validated, "legacy_rank_mean") == 8


def test_actual_return_decile_validation() -> None:
    rows = []
    for target_type, return_column in (
        ("legacy", "legacy_label_5d"),
        ("executable", "exec_ret_5d"),
    ):
        for layer in range(1, 11):
            rows.append(
                {
                    "target_type": target_type,
                    "return_column": return_column,
                    "return_decile": layer,
                    "date_count": 20,
                    "rows_mean": 80.0,
                    "pred_rank_mean": 0.4 + layer / 100,
                    "pred_rank_std": 0.1,
                    "pred_mean": 0.01,
                    "actual_return_mean": -0.05 + layer / 100,
                    "within_rank_ic_mean": 0.1 - layer / 100,
                    "within_rank_ic_std": 0.12,
                    "within_rank_ic_sem": 0.01,
                    "within_rank_ic_ir": 0.5,
                    "within_rank_ic_win_rate": 0.6,
                    "within_rank_ic_date_count": 20,
                }
            )
    result = validate_actual_return_deciles(pd.DataFrame(rows), "test")
    assert len(result) == 20
    assert result.groupby("target_type").size().to_dict() == {
        "executable": 10,
        "legacy": 10,
    }
