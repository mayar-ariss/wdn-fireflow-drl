"""Fire injection must compensate for [OPTIONS] DEMAND MULTIPLIER.

EPANET computes ``actual = BASEDEMAND x pattern(t) x demand_multiplier``. The
env injects fire by adding to BASEDEMAND, so without compensation the fire is
scaled by the multiplier too.

``_apply_fire_uplift`` divides the fire term by BOTH the pattern and the
multiplier, so ``actual_fire = (fire / pat / mult) x pat x mult = fire``.
The base term is left alone — scaling the base IS the multiplier's job.

This test runs the env on a copy of the shipped morganfield model with DEMAND
MULTIPLIER set to 5 (morganfield itself ships 1.0, under which the fixed and
buggy predictions coincide), and asserts the injected fire lands ABSOLUTE.
"""
import re
from pathlib import Path

import pytest

from conftest import burst_scenario, core_env


def test_fire_injection_compensates_demand_multiplier(tmp_path):
    shipped = Path("data/networks/morganfield/morganfield.inp")
    specs = Path("data/networks/morganfield/specs")
    if not shipped.exists():
        pytest.skip(f"shipped model not found: {shipped}")
    if not (specs / "action_catalog.json").exists():
        pytest.skip("morganfield specs not generated (run onboard_network.py)")
    text, n = re.subn(r"(?m)^DEMAND MULTIPLIER\s+\S+", "DEMAND MULTIPLIER    5",
                      shipped.read_text(encoding="utf-8"))
    assert n == 1, "expected one [OPTIONS] DEMAND MULTIPLIER line"
    inp_path = tmp_path / "morganfield_mult5.inp"
    inp_path.write_text(text, encoding="utf-8")

    FIRE_J = "J-53"
    FIRE_LPS = 10.0

    env = core_env(
        "morganfield", inp_path=str(inp_path),
        service_pressure_min_m=20.0,
        initial_actuation_mode="fixed",
        initial_tank_mode="full",
    )
    scenario = burst_scenario("test_fire_mult", FIRE_LPS, FIRE_J)
    try:
        env.reset_with_scenario(scenario)

        mult = float(getattr(env, "_demand_multiplier", 1.0))
        assert mult > 4.0, (
            f"the morganfield copy must carry DEMAND MULTIPLIER 5, env cached {mult}"
        )

        idx = env._junction_index.get(FIRE_J)
        assert idx is not None, f"{FIRE_J} not in the model"
        base_lps = float(env._base_demands_m3s[idx]) * 1000.0
        pat = (float(env._junction_pattern_mults[idx, 0])
               if env._junction_pattern_mults is not None else 1.0)

        from wntr.epanet.util import EN
        # EN.DEMAND is what EPANET applied (curtailed under PDA), in the .inp's flow unit
        actual_lps = env._q_to_si(float(env._tk.ENgetnodevalue(
            int(env._junction_node_idx[idx]), int(EN.DEMAND)))) * 1000.0

        # base is multiplied (that is the knob's job); fire must be ABSOLUTE.
        expected_fixed = base_lps * pat * mult + FIRE_LPS
        expected_buggy = base_lps * pat * mult + FIRE_LPS * mult

        err_fixed = abs(actual_lps - expected_fixed)
        err_buggy = abs(actual_lps - expected_buggy)
        print(f"\n{FIRE_J}: base {base_lps:.3f} L/s x pat {pat:.4f} x mult {mult:g}; "
              f"fire {FIRE_LPS} L/s -> actual {actual_lps:.3f} L/s "
              f"(fixed predicts {expected_fixed:.3f}, buggy {expected_buggy:.3f})")

        # PDA can curtail a little; the fixed/buggy predictions differ by
        # (mult-1) x FIRE_LPS = 40 L/s, so a 20 % tolerance separates them.
        assert err_fixed < err_buggy, (
            f"fire looks multiplier-scaled: actual {actual_lps:.2f} is closer to "
            f"the buggy prediction {expected_buggy:.2f} than to {expected_fixed:.2f}"
        )
        assert err_fixed <= 0.2 * FIRE_LPS + 0.5, (
            f"injected fire off by {err_fixed:.2f} L/s (>20 % of {FIRE_LPS} L/s)"
        )

        # And the attribution must score against the SCENARIO's fire, with the
        # multiplied base in the denominator (a ratio > 1 would betray a
        # multiplier-inflated fire). Call the metric routine directly — the
        # cached attributes are only refreshed inside step().
        m = env._compute_fire_delivery_metrics(env._read_junction_pressures(), 0)
        assert abs(m["fire_req_total_lps"] - FIRE_LPS) < 1e-6
        assert m["fire_flow_served_ratio"] <= 1.0 + 1e-9
        print(f"attribution: req {m['fire_req_total_lps']:.3f} L/s, "
              f"served ratio {m['fire_flow_served_ratio']:.4f}")
    finally:
        env.close()
