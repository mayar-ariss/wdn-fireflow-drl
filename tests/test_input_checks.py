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
