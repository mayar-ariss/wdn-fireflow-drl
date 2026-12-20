"""The definitions every evaluator shares: scripts.episodes.play_episode on a scripted env."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.episodes import play_episode
from scripts.paired_stats import survived

_BASE = {"band_fraction": 1.0, "band_deficit_m": 0.0, "hinge_cap_m": 25.0, "service_min_pressure_m": 30.0,
         "service_violation_count": 0, "service_deficit_sum_m": 0.0, "tank_min_level_frac": 0.5,
         "fire_injected_total_lps": 0.0, "fire_flow_served_ratio": 1.0}


class _ScriptEnv:
    """Replays one info dict per step. The reset state is out of band at -99 m, so
    any metric that counts it comes out wrong."""

    def __init__(self, steps, reason="horizon"):
        self.steps, self.reason = steps, reason

    def reset(self, options):
        self.i = 0
        return np.zeros(1), {**_BASE, "band_fraction": 0.0, "service_min_pressure_m": -99.0}

    def step(self, action):
        info = {**_BASE, **self.steps[self.i]}
        self.i += 1
        done = self.i == len(self.steps)
        if done:
            info["termination_reason"] = self.reason
        return np.zeros(1), -1.0, done, False, info


def test_a_full_day_skips_the_reset_state_and_splits_fire_steps():
    fire_no_water = {"band_fraction": 0.5, "fire_injected_total_lps": 10.0, "fire_flow_served_ratio": 0.0}
    fire_served = {"fire_injected_total_lps": 10.0, "fire_flow_served_ratio": 0.8}
    env = _ScriptEnv([{}, fire_no_water, fire_served, {}])
    seen = []

    def act(obs, info):
        seen.append(info)
        return np.array([0, 2, 0])

    row = play_episode(env, act, {"scenario_id": "s", "horizon_steps": 4})

    assert seen[0]["band_fraction"] == 0.0              # act sees the reset info (the first mask)
    assert row["episode_length"] == 4 and row["survived"] and survived(row)
    assert row["band_full"] == pytest.approx(3.5 / 4)   # 0.7 if the reset state counted
    assert row["band_horizon"] == pytest.approx(3.5 / 4)
    assert row["band_quiet"] == 1.0                      # the two steps without fire flow
    assert row["fire_ratio"] == pytest.approx(0.4)       # a requested fire that got no water counts as 0
    assert row["min_pressure_m"] == 30.0                 # -99 if the reset state counted
    assert row["zero_violation_day"] is False
    assert row["actuators_changed_per_step"] == 1.0      # discrete: nonzero levels


@pytest.mark.parametrize("reason, alive", [("terminate_below_m", False), ("pda_failure", None)])
def test_an_early_end_scores_dead_steps_at_the_cap(reason, alive):
    env = _ScriptEnv([{"band_deficit_m": 2.0, "n_actuators_changed": 3}] * 2, reason)
    row = play_episode(env, lambda obs, info: np.zeros(3), {"scenario_id": "s", "horizon_steps": 4})

    assert row["band_horizon"] == pytest.approx(0.5)                    # 2 live steps of 4
    assert row["band_deficit_horizon"] == pytest.approx((2 + 2 + 2 * 25) / 4)
    assert row["fire_ratio"] is None                                     # no fire flowed
    assert row["actuators_changed_per_step"] == 3.0                      # continuous: the env's count
    # a solver failure is neither a death nor a survival
    assert survived(row) is alive and row["convergence_failure"] is (reason == "pda_failure")
