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

# Try loading the real catalog — skip integration tests if not available
MD_CAT_PATH = ROOT / "data" / "networks" / "morganfield" / "specs" / "multi_discrete" / "action_catalog_md.json"
INP_PATH = ROOT / "data" / "networks" / "morganfield" / "morganfield.inp"

has_catalog = MD_CAT_PATH.exists()
has_epanet = INP_PATH.exists()

skip_no_catalog = pytest.mark.skipif(not has_catalog, reason="Multi-discrete catalog not found")
skip_no_epanet = pytest.mark.skipif(
    not has_catalog or not has_epanet,
    reason="EPANET INP or multi-discrete catalog not found"
)


def _load_catalog():
    from wds.envs.catalog import MultiDiscreteActionCatalog
    return MultiDiscreteActionCatalog.from_json(str(MD_CAT_PATH))


# =============================================================================
# DoNothingPolicyMD
# =============================================================================


class TestDoNothingPolicyMD:
    def test_returns_all_zeros(self):
        policy = DoNothingPolicyMD(n_actuators=16)
        obs = np.zeros(100, dtype=np.float32)
        mask = np.ones((16, 16), dtype=bool)
        action = policy.select_action(obs, mask)
        np.testing.assert_array_equal(action, np.zeros(16, dtype=np.int32))

    def test_shape_and_dtype(self):
        policy = DoNothingPolicyMD(n_actuators=16)
        action = policy.select_action(np.zeros(10), np.ones((16, 16), dtype=bool))
        assert action.shape == (16,)
        assert action.dtype == np.int32

    def test_consistent_across_steps(self):
        policy = DoNothingPolicyMD(n_actuators=16)
        obs = np.zeros(10)
        mask = np.ones((16, 16), dtype=bool)
        for _ in range(10):
            action = policy.select_action(obs, mask)
            assert np.all(action == 0)


# =============================================================================
# MaxPumpsValvesPolicyMD
# =============================================================================


class TestMaxPumpsValvesPolicyMD:
    @skip_no_catalog
    def test_step_0_returns_max_action(self):
        catalog = _load_catalog()
        policy = MaxPumpsValvesPolicyMD(catalog)
        obs = np.zeros(100)
        mask = catalog.static_valid_mask()

        action = policy.select_action(obs, mask)
        # Should be non-zero for most actuators
        assert np.sum(action != 0) > 0

    @skip_no_catalog
    def test_step_1_returns_hold(self):
        catalog = _load_catalog()
        policy = MaxPumpsValvesPolicyMD(catalog)
        obs = np.zeros(100)
        mask = catalog.static_valid_mask()

        _ = policy.select_action(obs, mask)  # Step 0
        action = policy.select_action(obs, mask)  # Step 1
        np.testing.assert_array_equal(action, np.zeros(catalog.n_actuators, dtype=np.int32))

    @skip_no_catalog
    def test_after_reset_step_0_returns_max_again(self):
        catalog = _load_catalog()
        policy = MaxPumpsValvesPolicyMD(catalog)
        obs = np.zeros(100)
        mask = catalog.static_valid_mask()

        first_action = policy.select_action(obs, mask)  # Step 0
        _ = policy.select_action(obs, mask)  # Step 1

        policy.reset()
        action_after_reset = policy.select_action(obs, mask)  # Step 0 again
        np.testing.assert_array_equal(action_after_reset, first_action)

    @skip_no_catalog
    def test_max_action_correctness(self):
        """Verify max action: pumps at max speed, PRV at max setpoint."""
        catalog = _load_catalog()
        from wds.envs.catalog import make_max_action
        max_action = make_max_action(catalog)

        for k in range(catalog.n_actuators):
            n_real = int(catalog.action_nvec[k])
            idx = int(max_action[k])

            if n_real <= 1:
                continue

            assert idx == n_real - 1, f"Actuator {k}: expected {n_real - 1}, got {idx}"


# =============================================================================
# Integration tests (require real EPANET env)
# =============================================================================


class TestBaselineIntegration:
    @skip_no_epanet
    @pytest.mark.slow
    @pytest.mark.parametrize("name", ["do_nothing", "max_pumps_valves"])
    def test_policy_runs_without_crash(self, name):
        """Run each POLICIES baseline on the real env for 3 episodes, verify no crashes."""
        from scripts.common import load_config
        from scripts.eval_baselines import POLICIES, load_scenarios_from_path, run_episode
        from wds.envs.env import make_env

        config_path = ROOT / "data" / "networks" / "morganfield" / "configs" / "1_mlp_ppo_small_md.yaml"
        if not config_path.exists():
            pytest.skip("Multi-discrete config not found")

        env = make_env(load_config(config_path))
        policy = POLICIES[name](env.catalog)

        # Load a few scenarios (multi-network layout)
        scenarios_path = ROOT / "data" / "networks" / "morganfield" / "scenarios" / "eval" / "scenarios.jsonl"
        if not scenarios_path.exists():
            pytest.skip("Eval scenarios not found")

        scenarios = load_scenarios_from_path(scenarios_path)[:3]

        for scenario in scenarios:
            # Read horizon from the scenario so the test reflects production dt/horizon.
            max_steps = int(scenario.get("horizon_steps", 288))
            result = run_episode(env, policy, scenario, max_steps=max_steps)
            assert np.isfinite(result["episode_return"])
            assert result["steps"] > 0
            if name == "max_pumps_valves":
                # MaxPumps should have changed actions at step 0
                assert result["mean_actions_changed_per_step"] > 0


# =============================================================================
# Aggregation tests
# =============================================================================


class TestAggregation:
    def test_aggregate_handles_convergence_failures(self):
        """Convergence failures should be separated in aggregation."""
        # Only the keys aggregate_baseline_results reads (a failed row: convergence_failure, episode_return).
        ok = {
            "tier": 1, "episode_return": -5.0, "violation_frac": 0.1,
            "fire_ratio": 0.9, "fire_ratio_when_active": 0.9,
            "fire_active": True, "fire_curtailment": True,
            "mean_pressure": 50.0, "min_pressure": 30.0,
            "tank_final_level": 0.5, "tank_worst_level": 0.3,
            "convergence_failure": False,
            "deficit_auc": 10.0, "violation_duration": 0.2, "pressure_p5": 35.0,
            "mean_actions_changed_per_step": 3.0,
        }
        results = [ok, {**ok, "episode_return": -100.0, "convergence_failure": True}]

        agg = aggregate_baseline_results(results)
        assert agg["n_episodes"] == 2
        assert agg["n_convergence_failures"] == 1
        assert agg["n_valid_episodes"] == 1
        assert "mean_actions_changed_per_step" in agg
