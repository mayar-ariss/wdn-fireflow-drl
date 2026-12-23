"""Demand patterns follow EPANET's clock, not the step counter, and the last step is solved."""
from __future__ import annotations

import json

import pytest


def test_patterns_follow_the_clock_across_tank_events(tmp_path):
    """The tank drains and refills within the day, and ENnextH stops at each event, so
    the counter runs ahead. The reward weights and the fire delivery must use the
    demand EPANET solved, at an off-grid stop just before a pattern change too."""
    import wntr
    from wntr.epanet.util import EN

    from wds.envs.epanet_control import EpanetControlEnv

    h = 60
    wn = wntr.network.WaterNetworkModel()
    wn.add_reservoir("R", base_head=60.0)
    wn.add_pattern("day", [1.0, 3.0, 0.5, 2.0])      # hourly
    wn.add_junction("A", base_demand=0.001)
    wn.add_junction("B", base_demand=0.010, demand_pattern="day")
    wn.add_tank("T", elevation=45.0, init_level=3.0, min_level=0.0, max_level=6.0, diameter=2.65)
    wn.add_pipe("r", "R", "A", length=2500.0, diameter=0.2, roughness=100.0)
    wn.add_pipe("p", "A", "B", length=50.0, diameter=0.3, roughness=120.0)
    wn.add_pipe("t", "B", "T", length=20.0, diameter=0.3, roughness=120.0)
    wntr.network.write_inpfile(wn, str(tmp_path / "m.inp"))
    (tmp_path / "c.json").write_text(json.dumps({"junction_ids": ["B"]}))
    core = EpanetControlEnv(inp_path=str(tmp_path / "m.inp"), customer_junctions_path=str(tmp_path / "c.json"),
                            dt_minutes=5, horizon_steps=h)
    core.reset_with_scenario({"scenario_id": "s", "dt_minutes": 5, "horizon_steps": h, "fire": {
        "mode": "profile", "bursts": [{"per_step_requested_lps": {str(k): {"B": 1.0} for k in range(h + 1)}}]}})
    counter_wrong = rounding_wrong = 0
    for step in range(1, h + 1):
        *_, info = core.step()
        assert info["junction_pressure_m"][1] > 25.0              # full delivery, so demand = request
        solved = core._q_to_si(core._tk.ENgetnodevalue(int(core._junction_node_idx[1]), EN.DEMAND)) * 1000
        assert core._step_weights_lps()[1] == pytest.approx(solved, rel=1e-3), (step, core._t_sec)
        assert info["fire_flow_served_ratio"] == pytest.approx(1.0, rel=1e-3), (step, core._t_sec)
        mults, t = core._junction_pattern_mults[1], core._t_sec
        solved = mults[core._pattern_column(t)]
        counter_wrong += mults[core._pattern_column(step * 300)] != solved
        rounding_wrong += mults[core._pattern_column(round(t / 300) * 300)] != solved
    core.close()
    assert counter_wrong and rounding_wrong, "the tank events missed the pattern changes: nothing was tested"


def test_the_last_step_is_solved(tiny_cfg):
    """A fire that starts at the last step must show in that step's pressures."""
    from wds.envs.env import make_env

    env = make_env(tiny_cfg)
    env.reset(options={"scenario": {"scenario_id": "s", "dt_minutes": 5, "horizon_steps": 4, "fire": {
        "mode": "profile", "bursts": [{"per_step_requested_lps": {"4": {"J3": 400.0}}}]}}})
    low = [env.step([0, 0])[-1]["service_min_pressure_m"] for _ in range(4)]
    env.close()
    assert low[3] < low[2] - 5.0


def test_a_day_longer_than_the_clock_input_is_refused(tiny_cfg):
    """After 24 h the sin/cos clock repeats, and a terminal end of day is no longer learnable."""
    from wds.envs.env import make_env

    env = make_env(tiny_cfg)
    day = {"scenario_id": "s", "dt_minutes": 5, "horizon_steps": 288, "fire": {"mode": "none"}}
    env.reset(options={"scenario": day})
    with pytest.raises(ValueError, match="longer than 24 h"):
        env.reset(options={"scenario": {**day, "horizon_steps": 289}})
    env.close()
