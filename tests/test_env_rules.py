"""The simulator's own rules, each checked against what EPANET solves on the 4-junction model."""
from __future__ import annotations

import numpy as np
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


def test_a_closed_leak_stops_drawing(tmp_path):
    """At coefficient 0 EPANET 2.2 keeps reporting the leak's last flow as demand."""
    core, day = _core(tmp_path, _strong()), _day()
    day["fire"]["impacts"] = {"leaks": [{"junction": "J3", "start_step": 1, "end_step": 3, "coef_si": 5e-4,
                                         "n_services_lost": 0, "n_services": 1}]}
    core.reset_with_scenario(day)
    drawn = []
    for _ in range(3):
        core.step()
        drawn.append(_drawn(core))
    core.close()
    assert drawn[0] > 7.0 and drawn[1] > 7.0 and drawn[2] == pytest.approx(6.0, rel=1e-3)


def test_a_pump_without_power_stays_off_then_takes_the_last_command(tmp_path):
    from wntr.epanet.util import EN

    from wds.envs.catalog import ACTUATOR_TYPE_PUMP, write_setting

    core, day = _core(tmp_path, _strong()), _day()
    day["fire"]["impacts"] = {"pumps": [{"pump": "P", "start_step": 1, "end_step": 3}]}
    core.reset_with_scenario(day)
    seen = []
    for command in (0.9, 0.95, None):       # the second comes while the power is out
        if command:
            write_setting(core, "P", ACTUATOR_TYPE_PUMP, command)
        core.step()
        link = core._link_index["P"]
        seen.append((core._tk.ENgetlinkvalue(link, int(EN.STATUS)), core._tk.ENgetlinkvalue(link, int(EN.SETTING))))
    core.close()
    assert [on for on, _speed in seen] == [0.0, 0.0, 1.0]
    assert seen[2][1] == pytest.approx(0.95)


def test_the_ends_of_a_pump_or_valve_cannot_end_the_day(tmp_path):
    """J1 is scored and feeds the PRV: its pressure is a solver artifact."""
    wn = _strong()
    wn.get_node("J1").elevation = 75.0
    core = _core(tmp_path, wn)
    core.terminate_below_m = 30.0
    core.reset_with_scenario(_day())
    _obs, _reward, done, info = core.step()
    assert 0.0 < info["junction_pressure_m"][1] < 30.0 < info["junction_pressure_m"][3] and not done
    core.terminate_below_m = info["junction_pressure_m"][3] + 5.0       # now J3 is below too
    assert core.step()[2]
    core.close()


@pytest.mark.parametrize("bypass_head_m,open_levels", [(0.0, [1, 1, 3]), (1000.0, [4, 4, 4])])
def test_a_changed_pump_waits_out_its_dwell_unless_pressure_is_low(tiny_cfg, bypass_head_m, open_levels):
    """Two steps of rest after a change; in an emergency there is no wait, and twice the reach."""
    from wds.envs.env import make_env

    limits = {**tiny_cfg["masking"]["rate_limits"], "pump_dwell_steps": 2,
              "emergency_bypass_head_m": bypass_head_m, "emergency_delta_multiplier": 2.0}
    env = make_env({**tiny_cfg, "masking": {"rate_limits": limits}})
    env.reset(options={"scenario": _day()})
    move = int(np.flatnonzero(np.isclose(env.catalog.values[0], 0.95))[0])
    seen = [int(env.step([level, 0])[-1]["action_mask"][0, 1:].sum()) for level in (move, 0, 0)]
    env.close()
    assert seen == open_levels


@pytest.mark.parametrize("when,call,code", [
    ("reset", "ENgetcount", "CONTROLCOUNT"), ("reset", "ENgetnodevalue", "BASEDEMAND"),
    ("reset", "ENgetlinkvalue", "SETTING"), ("reset", "ENsetlinkvalue", "STATUS"),
    ("step", "ENgetnodevalue", "HEAD"), ("step", "ENgetnodevalue", "DEMAND"),
    ("step", "ENgetlinkvalue", "SETTING"), ("step", "ENgetlinkvalue", "STATUS")])
def test_one_failed_epanet_call_stops_the_run(tmp_path, monkeypatch, when, call, code):
    """Hidden, it read as an empty tank, a closed valve or a junction with no demand."""
    from wntr.epanet.toolkit import ENepanet
    from wntr.epanet.util import EN

    from wds.envs.env import build_observation_map

    real, failed = getattr(ENepanet, call), []

    def broken(self, *args):
        if (not failed and int(getattr(EN, code)) in args[-2:]
                and ("link" not in call or args[0] == self.ENgetlinkindex("V"))):
            failed.append(args)
            raise RuntimeError("no such value")
        return real(self, *args)

    core = _core(tmp_path, _strong())
    core.observation_map = build_observation_map(tmp_path / "m.inp")
    if when == "step":
        core.reset_with_scenario(_day(5.0))
    monkeypatch.setattr(ENepanet, call, broken)
    with pytest.raises(RuntimeError, match="no such value"):
        core.step() if when == "step" else core.reset_with_scenario(_day(5.0))
    core.close()


def test_the_agent_can_tell_every_valve_level_apart(tmp_path):
    from wds.envs.catalog import ACTUATOR_TYPE_PRV, write_setting
    from wds.envs.env import build_observation_map

    core = _core(tmp_path, _strong())
    core.observation_map = build_observation_map(tmp_path / "m.inp")
    core.reset_with_scenario(_day())
    at = next(f["index"] for f in core.observation_map["features"] if f["name"] == "valve_settings/V")
    seen = []
    for setpoint_m in (2.0, 9.25, 31.0, 60.0):
        write_setting(core, "V", ACTUATOR_TYPE_PRV, setpoint_m)
        seen.append(core._build_observation(core._read_junction_pressures())[at])
    core.close()
    assert seen == pytest.approx([-1.0, -0.75, 0.0, 1.0], abs=1e-4)


def test_only_scored_junctions_count_and_an_impossible_pressure_ends_the_day(tmp_path, monkeypatch):
    core = _core(tmp_path, _strong())           # J1 and J3 are scored
    core.reset_with_scenario(_day())
    now = np.array([5.0, 15.0, 5.0, 30.0], dtype=np.float32)
    monkeypatch.setattr(core, "_read_junction_pressures_raw", lambda: now)
    _obs, _reward, done, info = core.step()
    assert not done and [info[k] for k in ("service_min_pressure_m", "service_deficit_sum_m", "service_violation_count",
                                           "band_fraction")] == [15.0, 10.0, 1.0, 0.5]
    now[0] = np.nan
    _obs, _reward, done, info = core.step()
    core.close()
    assert done and info["termination_reason"] == "pressure_invalid" and info["reward_components"]["pressure_invalid"] < 0
