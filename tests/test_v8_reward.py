"""Income reward: in-band income + fire-delivery income + hard backflow gate.

reward_live = w_b x band_fraction + w_f x (delivered/requested on fire steps),
bounded in [0, w_b + w_f]; negative pressure terminates via the absorbing gate.
"""
from pathlib import Path

import pytest

from conftest import core_env


def _env(fire_lps, **kw):
    env = core_env(
        "morganfield",
        # [14, 70]: the shipped morganfield design holds 25.089-53.640 m, inside it
        service_pressure_min_m=14.0, initial_actuation_mode="max",
        initial_tank_mode="full", step_penalty_clip=30.0,
        in_band_bonus_weight=2.0, fire_reward_weight=10.0,
        service_pressure_max_m=70.0, **kw,
    )
    scenario = {"scenario_id": "v8", "seed": 42, "dt_minutes": 5,
                "horizon_steps": 288, "demand": {"type": "none"}, "controls": {},
                "fire": {"mode": "bursts", "bursts": [{
                    "burst_id": "t", "junction_ids": ["J-53"],
                    "t_start_step": 0, "t_end_step": 288, "fire_fighting_end_step": 60,
                    "per_step_requested_lps": {str(t): {"J-53": fire_lps}
                                               for t in range(60)},
                }]} if fire_lps > 0 else {}}
    env.reset_with_scenario(scenario)
    return env


def test_components_and_positive_nominal():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    env = _env(0.0)
    try:
        out = env.step(0)
        r, comps = float(out[1]), out[-1]["reward_components"]
        assert set(comps) == {"in_band_income", "storage_tte", "fire_income", "step_clip_correction",
                              "pressure_invalid", "pda_convergence_failure",
                              "early_termination", "terminate_tank"}, sorted(comps)
        assert abs(sum(comps.values()) - r) < 1e-6
        assert comps["in_band_income"] > 1.8       # nominal fully in band
        assert comps["fire_income"] == 0.0         # no fire
        assert r > 0.0, f"nominal step should be positive income, got {r}"
    finally:
        env.close()


def test_fire_income_is_ratio_scaled():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    env = _env(3.0)   # small fire, fully servable at 5 L/s scale
    try:
        best = 0.0
        for _ in range(6):
            out = env.step(0)
            comps = out[-1]["reward_components"]
            best = max(best, comps["fire_income"])
            if out[2]:
                break
        assert 0.0 < best <= 10.0 + 1e-9
        assert best > 9.0, f"a fully-served small fire should earn ~w_f, got {best}"
    finally:
        env.close()


def test_live_reward_bounded():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    env = _env(20.0)
    try:
        for _ in range(10):
            out = env.step(0)
            if out[2]:
                break
            assert -1e-9 <= float(out[1]) <= 12.0 + 1e-9, out[1]
    finally:
        env.close()
