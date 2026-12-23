"""The simulator's own rules, each checked against what EPANET solves on the 4-junction model."""
from __future__ import annotations

import pytest

from tests.test_derived_specs import _model
from tests.test_input_checks import _core, _day


def _strong():
    """A model that keeps every junction above the floor, so that what is asked for is delivered."""
    wn = _model()
    wn.get_node("R").base_head = 60.0
    wn.get_link("V").initial_setting = 40.0
    for name in "abcV":
        wn.get_link(name).diameter = 0.5
    return wn


def _drawn(core, junction=3):
    from wntr.epanet.util import EN

    return core._q_to_si(core._tk.ENgetnodevalue(int(core._junction_node_idx[junction]), int(EN.DEMAND))) * 1000.0


@pytest.mark.parametrize("setting,base", [
    ("multiplier", [12.0, 12.0]),       # J3 asks for 6 L/s
    ("zero", [0.3, 0.3]),               # a pattern of 0 counts as 0.05, or EPANET would multiply the fire by 0
    ("start", [1.2, 1.2]),              # PATTERN START skips the first hour
    ("short period", [1.2, 6.0])])      # EPANET stops at each 5-minute period of the 10-minute step
def test_a_fire_gets_its_flow_whatever_the_demand_settings(tmp_path, setting, base):
    wn, dt = _strong(), 5
    wn.add_pattern("day", {"multiplier": [1.0], "zero": [0.0]}.get(setting, [1.0, 0.2]))
    wn.get_node("J3").demand_timeseries_list[0].pattern_name = "day"
    if setting == "multiplier":
        wn.options.hydraulic.demand_multiplier = 2.0
    elif setting == "start":
        wn.options.time.pattern_start = 3600
    elif setting == "short period":
        wn.options.time.pattern_timestep, dt = 300, 10
    core = _core(tmp_path, wn)
    core.reset_with_scenario({**_day(5.0), "dt_minutes": dt})
    for want in base:
        info = core.step()[3]
        assert _drawn(core) == pytest.approx(want + 5.0, rel=1e-3)
        assert core._step_weights_lps()[3] == pytest.approx(want + 5.0, rel=1e-3)
        assert info["fire_flow_served_ratio"] == pytest.approx(1.0, rel=1e-3)
    core.close()


def test_demand_the_env_would_misread_is_refused(tmp_path):
    wn = _model()
    wn.get_node("J3").add_demand(0.004, None, "industry")
    with pytest.raises(ValueError, match="more than one demand category.*J3"):
        _core(tmp_path, wn).reset_with_scenario(_day())
    wn = _model()
    wn.options.time.start_clocktime = 8 * 3600
    with pytest.raises(ValueError, match="START CLOCKTIME 8 h"):
        _core(tmp_path, wn).reset_with_scenario(_day())
