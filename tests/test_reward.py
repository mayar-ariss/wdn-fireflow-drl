"""Hinge reward: -w_b x the demand-weighted band deficit (metres).

Bounded in [-w_b x hinge_cap_m, 0]; negative pressure terminates via the
absorbing gate.
"""
from pathlib import Path

import pytest

from conftest import core_env


def _env(fire_lps, **kw):
    env = core_env(
        "morganfield",
        # [14, 70]: the shipped morganfield design holds 25.089-53.640 m, inside it
        service_pressure_min_m=14.0, initial_tank_mode="full", step_penalty_clip=30.0,
        in_band_bonus_weight=1.0,
        service_pressure_max_m=70.0, **kw,
    )
    scenario = {"scenario_id": "reward", "seed": 42, "dt_minutes": 5,
                "horizon_steps": 288, "demand": {"type": "none"}, "controls": {},
                "fire": {"mode": "profile", "bursts": [{
                    "burst_id": "t", "junction_ids": ["J-53"],
                    "t_start_step": 0, "t_end_step": 288, "fire_fighting_end_step": 60,
                    "per_step_requested_lps": {str(t): {"J-53": fire_lps}
                                               for t in range(60)},
                }]} if fire_lps > 0 else {}}
    env.reset_with_scenario(scenario)
    return env


def test_components_and_zero_nominal():
    if not Path("data/networks/morganfield/specs/customer_junctions.json").exists():
        pytest.skip("morganfield specs not generated")
    env = _env(0.0)
    try:
        out = env.step()
        r, comps = float(out[1]), out[-1]["reward_components"]
        assert set(comps) == {"in_band_income", "step_clip_correction", "pressure_invalid",
                              "pda_convergence_failure", "early_termination"}, sorted(comps)
        assert abs(sum(comps.values()) - r) < 1e-6
        assert r == 0.0, f"a nominal step fully in band should cost nothing, got {r}"
    finally:
        env.close()


def test_live_reward_bounded():
    if not Path("data/networks/morganfield/specs/customer_junctions.json").exists():
        pytest.skip("morganfield specs not generated")
    env = _env(20.0)
    try:
        for _ in range(10):
            out = env.step()
            if out[2]:
                break
            assert -25.0 - 1e-9 <= float(out[1]) <= 1e-9, out[1]
    finally:
        env.close()
