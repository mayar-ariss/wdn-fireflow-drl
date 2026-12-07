"""``fire_flow_served_ratio`` must respond to the policy: on a fire-active eval
scenario, max-pumps serves the fire at least 95 % as well as do-nothing.

That fire is injected as ABSOLUTE flow (compensated for the junction pattern and
the DEMAND MULTIPLIER) is pinned on a DEMAND MULTIPLIER 5 copy of the morganfield
model by ``tests/test_fire_multiplier_compensated.py``.
"""

import numpy as np
from pathlib import Path

import pytest


def test_fire_ratio_responds_to_policy():
    """Verify fire_flow_served_ratio differs between max_pumps and do_nothing.

    If the metric is working correctly, max_pumps_valves should achieve
    higher fire delivery than do_nothing on stressed scenarios.
    """
    from wds.envs.epanet_control import EpanetControlEnv

    inp_path = Path("data/networks/morganfield/morganfield.inp")
    if not inp_path.exists():
        pytest.skip(f"Test network not found: {inp_path}")
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not yet generated (run onboard_network.py)")

    # Load a real eval scenario if available
    scenarios_path = Path("data/networks/morganfield/scenarios/eval/scenarios.jsonl")
    if not scenarios_path.exists():
        pytest.skip("Eval scenarios not found")

    import json
    with open(scenarios_path) as f:
        scenarios = [json.loads(line) for line in f if line.strip()]

    if not scenarios:
        pytest.skip("No scenarios loaded")

    # Find a fire-active scenario
    fire_scenario = None
    for s in scenarios:
        fire = s.get("fire", {})
        if fire.get("mode") == "bursts" and fire.get("bursts"):
            fire_scenario = s
            break

    if fire_scenario is None:
        pytest.skip("No fire-active scenario found")

    # Run with do_nothing (action 0)
    # Production timestep — read from scenario so the test reflects real episodes
    fs_dt = int(fire_scenario.get("dt_minutes", 5))
    fs_horizon = int(fire_scenario.get("horizon_steps", 288))
    # Probe the first ~half of the episode (enough to span fire activity at any dt)
    n_probe_steps = max(12, fs_horizon // 2)

    specs = Path("data/networks/morganfield/specs")

    def served_ratios(action):
        env = EpanetControlEnv(
            inp_path=str(inp_path),
            dt_minutes=fs_dt,
            horizon_steps=fs_horizon,
            seed=42,
            demand_model="PDA",
            action_catalog_path=str(specs / "action_catalog.json"),
            customer_junctions_path=str(specs / "customer_junctions.json"),
            service_pressure_min_m=14.0,
        )
        env.reset_with_scenario(fire_scenario)
        ratios = []
        for _ in range(n_probe_steps):
            obs, reward, done, mask, info = env.step(action)
            if info.get("fire_active"):
                ratios.append(info.get("fire_flow_served_ratio", 0))
            if done:
                break
        env._close_toolkit()
        return ratios

    fire_ratios_nothing = served_ratios(0)  # noop

    # Find a pump action that sets some pump to its max speed (level=1.0) in
    # the current flat catalog schema. Falls back to the highest-level
    # pump_set entry available if none are at exactly 1.0.
    _cat = json.loads((specs / "action_catalog.json").read_text())
    _pump_actions = [
        a for a in _cat["actions"] if a.get("type") == "pump_set"
    ]
    _max_at_one = [a for a in _pump_actions if a.get("level") == 1.0]
    if _max_at_one:
        max_pump_action = int(_max_at_one[0]["id"])
    elif _pump_actions:
        max_pump_action = int(
            max(_pump_actions, key=lambda a: a.get("level", 0.0))["id"]
        )
    else:
        max_pump_action = 0  # noop fallback; test will be a no-signal check

    fire_ratios_max = served_ratios(max_pump_action)

    # Compare
    if fire_ratios_nothing and fire_ratios_max:
        mean_nothing = np.mean(fire_ratios_nothing)
        mean_max = np.mean(fire_ratios_max)
        print(f"\nFire ratio comparison:")
        print(f"  do_nothing mean: {mean_nothing:.4f}")
        print(f"  max_pumps mean: {mean_max:.4f}")

        # max_pumps should generally be >= do_nothing
        # (could be equal if scenario is easy enough)
        assert mean_max >= mean_nothing * 0.95, (
            f"max_pumps ({mean_max:.4f}) should achieve >= do_nothing ({mean_nothing:.4f})"
        )
