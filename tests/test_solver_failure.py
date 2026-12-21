"""A failed EPANET solve is neither a survived day nor a pressure collapse."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.paired_stats import survived

H, CHARGE = 6, 25.0


@pytest.fixture
def make_core(tmp_path):
    """A pump, a PRV and a tank, so a solve needs several trials; ``options`` are hydraulic options."""
    import wntr

    from wds.envs.epanet_control import EpanetControlEnv

    cores = []

    def make(truncation, **options):
        wn = wntr.network.WaterNetworkModel()
        wn.add_reservoir("R", base_head=40.0)
        for name in "ABC":
            wn.add_junction(name, base_demand=0.002, elevation=5.0)
        wn.add_tank("T", elevation=30.0, init_level=3.0, max_level=6.0, diameter=10.0)
        wn.add_curve("c", "HEAD", [(0.02, 30.0)])
        wn.add_pump("P", "R", "A", pump_type="HEAD", pump_parameter="c")
        wn.add_pipe("p", "A", "B", length=300.0, diameter=0.2, roughness=100.0)
        wn.add_valve("V", "B", "C", diameter=0.2, valve_type="PRV", initial_setting=30.0)
        wn.add_pipe("q", "C", "T", length=50.0, diameter=0.2, roughness=100.0)
        for k, v in options.items():
            setattr(wn.options.hydraulic, k, v)
        wntr.network.write_inpfile(wn, str(tmp_path / "m.inp"))
        (tmp_path / "c.json").write_text(json.dumps({"junction_ids": ["B"]}))
        core = EpanetControlEnv(
            inp_path=str(tmp_path / "m.inp"), customer_junctions_path=str(tmp_path / "c.json"),
            dt_minutes=5, horizon_steps=H, terminate_below_m=0.0, absorbing_charge_per_step=CHARGE,
            solver_failure_is_truncation=truncation)
        cores.append(core)
        core.reset_with_scenario({"scenario_id": "s", "dt_minutes": 5, "horizon_steps": H,
                                  "fire": {"mode": "profile", "bursts": []}})
        return core

    yield make
    for core in cores:
        core.close()


def _charged(info):
    """What the step paid beyond its live reward."""
    parts = info["reward_components"]
    return parts["pressure_invalid"] + parts["pda_convergence_failure"] + parts["early_termination"]


def _assert_solver_failure(info, truncation):
    assert info["termination_reason"] == "pda_failure" and survived(info) is None
    assert info["solver_failure_truncated"] is truncation
    # charged once for the H - 1 steps left, or not at all
    assert _charged(info) == (0.0 if truncation else -CHARGE * (H - 1))


def test_a_healthy_day_reaches_the_horizon(make_core):
    core = make_core(True)
    for step in range(1, H + 1):
        *_, done, info = core.step()
        assert done == (step == H)
    assert info["termination_reason"] == "horizon" and survived(info) is True


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("unbalanced", [("STOP", None), ("CONTINUE", 1)])
def test_an_unbalanced_solve_is_a_failure_not_a_survived_day(make_core, unbalanced, truncation):
    """EPANET only warns about it. Under STOP it then halts, which read as the
    horizon; under CONTINUE the day ran on with the pressures of no solution."""
    core = make_core(truncation, trials=1, unbalanced=unbalanced[0], unbalanced_value=unbalanced[1])
    *_, done, info = core.step()
    assert done
    _assert_solver_failure(info, truncation)


@pytest.mark.parametrize("truncation", [True, False])
@pytest.mark.parametrize("left_over", [-5.0, np.nan])
def test_pressures_left_by_a_failed_solve_are_not_a_collapse(make_core, monkeypatch, left_over, truncation):
    """-5 m is below the pressure floor and NaN trips the invalid-read guard."""
    core = make_core(truncation)

    def fail():
        raise RuntimeError("EPANET error 110")

    monkeypatch.setattr(core._tk, "ENrunH", fail)
    monkeypatch.setattr(core, "_read_junction_pressures_raw", lambda: np.full(3, left_over, dtype=np.float32))
    *_, done, info = core.step()
    assert done
    _assert_solver_failure(info, truncation)
