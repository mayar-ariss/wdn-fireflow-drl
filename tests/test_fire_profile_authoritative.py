"""A present per-step fire profile is authoritative: unscripted steps carry NO fire.

Every propagation burst has ``t_end_step = 288`` but scripts only
``[t_start, fire_fighting_end_step)`` and also carries the static
``requested_lps_by_junction`` at the full per-node flow. A lookup that fell
through to that dict on an unscripted step would re-light the fire at FULL PEAK
from the end of its ramp-down to the horizon, and the scenario's own ramp-down
would never take effect.
"""
from pathlib import Path

import pytest

from conftest import core_env


def test_unscripted_steps_carry_no_fire():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    env = core_env(
        "morganfield",
        service_pressure_min_m=20.0, initial_actuation_mode="max",
        initial_tank_mode="full", step_penalty_clip=30.0,
    )
    # profile: steps 1-3 at 3 L/s, ramp to 1 L/s at step 4, NOTHING after;
    # static dict + t_end_step=288 exactly as the generator writes them.
    burst = {
        "burst_id": "t", "junction_ids": ["J-53"], "t_start_step": 1, "t_end_step": 288,
        "fire_fighting_end_step": 5,
        "requested_lps_by_junction": {"J-53": 31.5451},
        "per_step_requested_lps": {"1": {"J-53": 3.0}, "2": {"J-53": 3.0},
                                   "3": {"J-53": 3.0}, "4": {"J-53": 1.0}},
    }
    scenario = {"scenario_id": "profile", "seed": 42, "dt_minutes": 5,
                "horizon_steps": 288, "demand": {"type": "none"}, "controls": {},
                "fire": {"mode": "bursts", "bursts": [burst]}}
    try:
        env.reset_with_scenario(scenario)
        # the lookup itself
        assert env._burst_request_by_junction(burst, 2) == {"J-53": 3.0}
        assert env._burst_request_by_junction(burst, 4) == {"J-53": 1.0}
        assert env._burst_request_by_junction(burst, 6) == {}, "unscripted step must carry no fire"
        assert env._burst_request_by_junction(burst, 200) == {}
        # a burst without a profile uses its static dict
        legacy = {"junction_ids": ["J-53"], "requested_lps_by_junction": {"J-53": 2.0}}
        assert env._burst_request_by_junction(legacy, 6) == {"J-53": 2.0}
        # and the injected flow follows the profile end to end
        injected = []
        for _ in range(8):
            out = env.step(0)
            injected.append(float(out[-1].get("fire_injected_total_lps", 0.0)))
            if out[2]:
                break
        assert max(injected[5:]) < 1e-6, f"fire re-lit after the profile ended: {injected}"
        assert max(injected[:4]) > 0.5, f"scripted fire not injected: {injected}"
    finally:
        env.close()
