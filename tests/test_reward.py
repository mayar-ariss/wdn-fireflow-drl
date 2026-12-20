"""Hinge reward: -w_b x the demand-weighted band deficit (metres).

Bounded in [-w_b x hinge_cap_m, 0]; negative pressure terminates via the
absorbing gate.
"""
from conftest import burst_scenario, core_env


def test_components_and_zero_nominal():
    # the constructor defaults are the shipped band [25, 55]; the design holds 25.089-53.640 m
    env = core_env("morganfield")
    try:
        env.reset_with_scenario(burst_scenario("reward", 0.0))
        out = env.step()
        r, comps = float(out[1]), out[-1]["reward_components"]
        assert set(comps) == {"in_band_income", "step_clip_correction", "pressure_invalid",
                              "pda_convergence_failure", "early_termination"}, sorted(comps)
        assert abs(sum(comps.values()) - r) < 1e-6
        assert r == 0.0, f"a nominal step fully in band should cost nothing, got {r}"
    finally:
        env.close()
