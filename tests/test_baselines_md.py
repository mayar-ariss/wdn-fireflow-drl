"""Tests for multi-discrete baseline policies."""
from __future__ import annotations

import numpy as np
import pytest

from scripts import ROOT
from scripts.eval_baselines import aggregate_baseline_results
from scripts.eval_baselines import (
    DoNothingPolicyMD,
    MaxPumpsValvesPolicyMD,
)

# =============================================================================
# DoNothingPolicyMD
# =============================================================================


class TestDoNothingPolicyMD:
    def test_holds_every_actuator(self, catalog):
        action = DoNothingPolicyMD(catalog.n_actuators).select_action(None, {})
        assert action.shape == (catalog.n_actuators,) and action.dtype == np.int32
        assert not action.any()


# =============================================================================
# MaxPumpsValvesPolicyMD
# =============================================================================


class TestMaxPumpsValvesPolicyMD:
    def test_max_at_step_0_then_hold_until_reset(self, catalog):
        """Step 0: every pump at its top speed, every PRV at its top setpoint."""
        policy = MaxPumpsValvesPolicyMD(catalog)
        first = policy.select_action(None, {})
        top = [np.nanmax(catalog.values[k, 1:n]) for k, n in enumerate(catalog.action_nvec)]
        np.testing.assert_array_equal(catalog.values[np.arange(catalog.n_actuators), first], top)
        np.testing.assert_array_equal(policy.select_action(None, {}), np.zeros(catalog.n_actuators, np.int32))
        policy.reset()
        np.testing.assert_array_equal(policy.select_action(None, {}), first)


# =============================================================================
# Integration tests (require real EPANET env)
# =============================================================================


class TestBaselineIntegration:
    @pytest.mark.slow
    @pytest.mark.parametrize("name", ["do_nothing", "max_pumps_valves"])
    def test_policy_runs_without_crash(self, name):
        """Run each POLICIES baseline on the real env for 3 episodes, verify no crashes."""
        from scripts.common import load_config
        from scripts.eval_baselines import _worker_run_chunk
        from wds.scenarios.library import load_scenarios

        config_path = ROOT / "data" / "networks" / "morganfield" / "configs" / "h1_bar.yaml"
        scenarios_path = ROOT / "data" / "networks" / "morganfield" / "scenarios" / "eval" / "scenarios.jsonl"
        scenarios = load_scenarios(scenarios_path)[:3]

        for result in _worker_run_chunk(load_config(config_path), name, scenarios):
            assert np.isfinite(result["episode_return"])
            assert result["episode_length"] > 0
            if name == "max_pumps_valves":
                # MaxPumps should have changed actions at step 0
                assert result["actuators_changed_per_step"] > 0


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
