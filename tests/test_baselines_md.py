"""Tests for multi-discrete baseline policies."""
from __future__ import annotations

import pytest

from scripts.eval_baselines import aggregate_baseline_results

# =============================================================================
# Aggregation tests
# =============================================================================


class TestAggregation:
    def test_aggregate_handles_convergence_failures(self):
        """Convergence failures should be separated in aggregation."""
        # Only the keys aggregate_baseline_results reads (a failed row: convergence_failure, episode_return).
        ok = {
            "tier": 1, "episode_return": -5.0, "episode_length": 10, "violation_steps": 2,
            "fire_ratio": 0.9, "min_pressure_m": 30.0, "mean_min_pressure_m": 50.0,
            "pressure_p5_m": 35.0, "tank_min_frac": 0.3, "tank_final_frac": 0.5,
            "convergence_failure": False, "deficit_auc": 10.0,
            "actuators_changed_per_step": 3.0,
        }
        results = [ok, {**ok, "episode_return": -100.0, "convergence_failure": True}]

        agg = aggregate_baseline_results(results)
        assert agg["n_episodes"] == 2
        assert agg["n_convergence_failures"] == 1
        assert agg["n_valid_episodes"] == 1
        assert agg["mean_actions_changed_per_step"] == 3.0
        assert agg["violation_mean"] == pytest.approx(0.2)
        assert agg["return_all_mean"] == pytest.approx(-52.5)
        assert agg["per_tier"][1]["n_episodes"] == 1
