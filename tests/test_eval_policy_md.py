"""Tests for the policy evaluation pipeline: checkpoint choice and episode endpoints."""
from __future__ import annotations

import pytest

from scripts.paired_stats import horizon_endpoints
from scripts.runs import resolve_checkpoint


def test_latest_checkpoint_is_chosen_by_step_number(tmp_path):
    """As text, step_50000 sorts after step_450000."""
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    for n in (50000, 100000, 450000):
        (ck / f"step_{n}.pkl").write_bytes(b"")
    assert resolve_checkpoint(tmp_path).name == "step_450000.pkl"
    (ck / "final.pkl").write_bytes(b"")
    assert resolve_checkpoint(tmp_path).name == "final.pkl"


def test_horizon_endpoints_survival_and_solver_failure():
    full = horizon_endpoints([1.0] * 4, [0.0] * 4, 4, 4, 25.0, "horizon")
    assert full["survived"] and full["zero_violation_day"]
    assert full["band_horizon"] == 1.0 and full["band_deficit_horizon"] == 0.0

    # a solver failure after 2 of 4 steps: the dead steps are out of band and at the cap
    dead = horizon_endpoints([1.0, 0.5], [0.0, 2.0], 2, 4, 25.0, "pda_failure")
    assert not dead["survived"] and not dead["zero_violation_day"]
    assert dead["band_horizon"] == pytest.approx(1.5 / 4)
    assert dead["band_deficit_live"] == pytest.approx(1.0)
    assert dead["band_deficit_horizon"] == pytest.approx((2.0 + 2 * 25.0) / 4)
