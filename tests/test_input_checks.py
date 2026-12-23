"""A model, junction file or corpus that would give quiet nonsense is refused or told apart."""
from __future__ import annotations

import json

import pytest

from tests.test_derived_specs import _model


def _core(d, wn, scored=("J1", "J3"), horizon=4):
    import wntr

    from wds.envs.epanet_control import EpanetControlEnv

    wntr.network.write_inpfile(wn, str(d / "m.inp"))
    (d / "c.json").write_text(json.dumps({"junction_ids": list(scored)}))
    return EpanetControlEnv(inp_path=str(d / "m.inp"), customer_junctions_path=str(d / "c.json"),
                            dt_minutes=5, horizon_steps=horizon)


def _day(lps=0.0, at="J3", horizon=4):
    return {"scenario_id": "s", "dt_minutes": 5, "horizon_steps": horizon, "fire": {"mode": "profile", "bursts": [
        {"per_step_requested_lps": {str(k): {at: lps} for k in range(horizon)} if lps else {}}]}}


@pytest.mark.parametrize("scored,fire_at,error", [
    (["J1", "typo"], "J3", "typo"), (["typo"], "J3", "typo"), ([], "J3", "empty"), (["J1"], "gone", "fire at gone")])
def test_a_junction_the_model_lacks_is_refused(tmp_path, scored, fire_at, error):
    """Skipped, a scored one read as in band and a fire drew nothing."""
    with pytest.raises(ValueError, match=error):
        _core(tmp_path, _model(), scored).reset_with_scenario(_day(5.0, fire_at))


def test_a_model_that_overrides_the_agent_is_refused(tmp_path):
    """EPANET's rules and pump patterns rewrite the agent's settings; simple controls are removed."""
    from wntr.epanet.util import EN
    from wntr.network.controls import Control, ControlAction, Rule, SimTimeCondition

    for kind in ("rule", "pattern", "control"):
        wn = _model()
        pump, at = wn.get_link("P"), SimTimeCondition(wn, ">=" if kind == "rule" else "=", 600)
        if kind == "pattern":
            wn.add_pattern("half", [1.0, 0.5])
            pump.speed_pattern_name = "half"
        else:
            wn.add_control("shut", (Rule if kind == "rule" else Control)(at, ControlAction(pump, "status", 0)))
        core = _core(tmp_path, wn)
        if kind == "control":
            core.reset_with_scenario(_day())
            assert core._tk.ENgetcount(EN.CONTROLCOUNT) == 0
        else:
            with pytest.raises(ValueError, match="override the agent"):
                core.reset_with_scenario(_day())
        core.close()


def test_an_edited_scenario_changes_the_corpus_hash(tmp_path):
    from wds.scenarios.library import load_scenarios, scenario_list_hash
    from wds.scenarios.scenario_spec import ScenarioSpec

    path, hashes = tmp_path / "scenarios.jsonl", []
    day = ScenarioSpec.from_dict(_day(5.0)).to_dict()
    for lps in (5.0, 5.0, 999.0):
        day["fire"]["bursts"][0]["per_step_requested_lps"]["1"]["J3"] = lps      # its stored hash stays
        path.write_text(json.dumps(day) + "\n")
        hashes.append(scenario_list_hash(load_scenarios(path)))
    assert hashes[0] == hashes[1] != hashes[2]


@pytest.mark.parametrize("source", ["pump", "high pump", "gravity"])
def test_no_day_the_network_serves_is_labelled_impossible(tmp_path, source):
    from wds.scenarios.severity import conveyance_labels

    wn = _model()
    wn.get_node("R").base_head = 5.0 if source == "pump" else 60.0
    wn.get_link("V").initial_setting = 60.0
    wn.get_node("T").init_level = 0.0           # the env fills it
    for p in ("a", "b", "c"):
        wn.get_link(p).diameter = 0.6           # so that supply, not friction, is the limit
    wn.add_pattern("night", [0.1])
    wn.get_node("J2").demand_timeseries_list[0].pattern_name = "night"
    if source == "pump":                        # a shut bypass is no gravity supply
        wn.add_pipe("shut", "R", "J0", length=10.0, diameter=0.6, roughness=130.0, initial_status="CLOSED")
    if source == "gravity":
        wn.remove_link("P")
        wn.add_pipe("g", "R", "J0", length=10.0, diameter=0.6, roughness=130.0)
    core, limited = _core(tmp_path, wn, horizon=48), []
    for lps in range(10, 121, 10):
        day = _day(float(lps), horizon=48)
        core.reset_with_scenario(day)
        served = all(core.step()[3]["fire_flow_served_ratio"] > 0.999 for _ in range(47))
        limited.append(conveyance_labels([day], tmp_path / "m.inp")["scenarios"]["s"]["conveyance_limited"])
        assert not (served and limited[-1]), lps
    core.close()
    assert any(limited) == (source != "gravity")


def test_the_volumes_behind_the_label(tmp_path):
    """Demand and pumps run on between two fire steps; a home the fire takes stops drawing."""
    import wntr

    from wds.scenarios.severity import conveyance_labels

    wn = _model()
    wn.add_pattern("half", [9.0, 0.5])
    wn.options.time.pattern_start = 3600        # the day begins in the second hour of the pattern
    wn.get_node("J2").demand_timeseries_list[0].pattern_name = "half"
    wntr.network.write_inpfile(wn, str(tmp_path / "m.inp"))
    day = _day()
    day["horizon_steps"], day["fire"]["bursts"] = 12, [{"per_step_requested_lps": {"2": {"J3": 10.0}, "5": {"J3": 10.0}}}]
    day["fire"]["impacts"] = {"leaks": [{"junction": "J3", "n_services_lost": 1, "n_services": 3}]}
    out = conveyance_labels([day], tmp_path / "m.inp")
    row, cap = out["scenarios"]["s"], out["capacity"]
    base = 0.0 + 2.0 + 4.0 * 0.5 + 6.0 * 2 / 3      # L/s at J0 to J3
    assert row["required_volume_m3"] == pytest.approx((2 * 10.0 + 4 * base) * 300 / 1000, abs=0.05)
    assert row["available_volume_m3"] == pytest.approx(
        cap["tank_usable_m3"] + cap["pump_max_lps"] * 4 * 300 / 1000, abs=0.05)
