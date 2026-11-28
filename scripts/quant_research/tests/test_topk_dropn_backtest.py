from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "run_phase4_v4_topk_dropn_backtest.py"
SPEC = importlib.util.spec_from_file_location("topk_dropn_backtest_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_top30_drop6_rank_buffer_keeps_rank35_and_drops_rank37() -> None:
    codes = [f"{value:06d}.SZ" for value in range(1, 51)]
    ranked = pd.Series(
        np.linspace(1.0, 0.0, len(codes)),
        index=codes,
        dtype=float,
    )
    current = pd.Series(
        1.0 / 30,
        index=[*codes[:28], codes[34], codes[36]],
        dtype=float,
    )

    target, diagnostics = MODULE.build_topk_dropn_target(
        ranked,
        current,
        top_k=30,
        drop_n=6,
        gross_position=1.0,
        drop_rule="rank_buffer",
    )

    assert codes[34] in target.index
    assert codes[36] not in target.index
    assert len(target) == 30
    assert np.isclose(target.sum(), 1.0)
    assert np.allclose(target.to_numpy(), 1.0 / 30)
    assert diagnostics["kept_count"] == 29
    assert diagnostics["added_count"] == 1
    assert diagnostics["dropped_count"] == 1


def test_top30_drop6_bottom_n_replaces_six_current_holdings() -> None:
    codes = [f"{value:06d}.SZ" for value in range(1, 61)]
    ranked = pd.Series(
        np.linspace(1.0, 0.0, len(codes)),
        index=codes,
        dtype=float,
    )
    current_codes = [*codes[:20], *codes[30:40]]
    current = pd.Series(1.0 / 30, index=current_codes, dtype=float)

    target, diagnostics = MODULE.build_topk_dropn_target(
        ranked,
        current,
        top_k=30,
        drop_n=6,
        gross_position=1.0,
        drop_rule="bottom_n",
    )

    expected_kept = set([*codes[:20], *codes[30:34]])
    expected_added = set(codes[20:26])
    assert set(target.index) == expected_kept | expected_added
    assert not set(codes[34:40]).intersection(target.index)
    assert len(target) == 30
    assert np.isclose(target.sum(), 1.0)
    assert np.allclose(target.to_numpy(), 1.0 / 30)
    assert diagnostics["kept_count"] == 24
    assert diagnostics["added_count"] == 6
    assert diagnostics["dropped_count"] == 6
    assert diagnostics["drop_rule"] == "bottom_n"


def test_bottom_n_still_drops_six_when_execution_left_29_holdings() -> None:
    codes = [f"{value:06d}.SZ" for value in range(1, 61)]
    ranked = pd.Series(
        np.linspace(1.0, 0.0, len(codes)),
        index=codes,
        dtype=float,
    )
    current = pd.Series(1.0 / 29, index=codes[:29], dtype=float)

    target, diagnostics = MODULE.build_topk_dropn_target(
        ranked,
        current,
        top_k=30,
        drop_n=6,
        gross_position=1.0,
        drop_rule="bottom_n",
    )

    assert len(target) == 30
    assert diagnostics["kept_count"] == 23
    assert diagnostics["dropped_count"] == 6
    assert diagnostics["added_count"] == 7
