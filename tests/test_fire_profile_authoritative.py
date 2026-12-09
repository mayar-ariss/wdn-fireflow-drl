"""The per-step fire profile is authoritative: unscripted steps carry NO fire.

A burst has ``t_end_step = 288`` but scripts only its active steps; nothing may
re-light it up to the horizon.
"""
from pathlib import Path

import pytest

from conftest import core_env


def test_unscripted_steps_carry_no_fire():
    if not Path("data/networks/morganfield/specs/customer_junctions.json").exists():
        pytest.skip("morganfield specs not generated")
    env = core_env(
        "morganfield",
        service_pressure_min_m=20.0, initial_tank_mode="full", step_penalty_clip=30.0,
    )
    # profile: steps 1-3 at 3 L/s, ramp to 1 L/s at step 4, NOTHING after;
    # t_end_step=288 exactly as the generator writes it.
    burst = {
        "burst_id": "t", "junction_ids": ["J-53"], "t_start_step": 1, "t_end_step": 288,
        "fire_fighting_end_step": 5,
        "per_step_requested_lps": {"1": {"J-53": 3.0}, "2": {"J-53": 3.0},
                                   "3": {"J-53": 3.0}, "4": {"J-53": 1.0}},
    }
    scenario = {"scenario_id": "profile", "seed": 42, "dt_minutes": 5,
                "horizon_steps": 288, "demand": {"type": "none"}, "controls": {},
                "fire": {"mode": "profile", "bursts": [burst]}}
    try:
        env.reset_with_scenario(scenario)
        # the lookup itself
        assert env._fire_request_by_junction(2) == {"J-53": 3.0}
        assert env._fire_request_by_junction(4) == {"J-53": 1.0}
        assert env._fire_request_by_junction(6) == {}, "unscripted step must carry no fire"
        assert env._fire_request_by_junction(200) == {}
        # and the injected flow follows the profile end to end
        injected = []
        for _ in range(8):
            out = env.step()
            injected.append(float(out[-1].get("fire_injected_total_lps", 0.0)))
            if out[2]:
                break
        assert max(injected[5:]) < 1e-6, f"fire re-lit after the profile ended: {injected}"
        assert max(injected[:4]) > 0.5, f"scripted fire not injected: {injected}"
    finally:
        env.close()
