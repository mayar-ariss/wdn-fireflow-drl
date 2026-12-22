"""The wildfire impact chain (wds/fire): Behave parity, scenario sampling on the
landscape, and the env applying ``fire.impacts``."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from wds.fire.chain import iso_needed_fire_flow_lps, meter_coef_si
from wds.fire.surface import FTMIN_PER_MS, KW_PER_M_PER_BTU_FT_S, surface_fire, surface_rates

REF = Path(__file__).resolve().parents[1] / "scripts/validation/behave_reference/surface_reference.csv"


def test_surface_fire_matches_behave():
    rows = list(csv.DictReader(REF.open()))
    assert len(rows) > 400
    for r in rows:
        out = surface_fire(
            int(r["fm"]), tuple(float(r[k]) for k in ("m1", "m10", "m100", "mh", "mw")),
            float(r["wind_mph"]) * 0.44704, wind_height={"0": "midflame", "1": "20ft"}[r["wind_mode"]],
            wind_dir_from_upslope_deg=float(r["wind_dir"]),
            slope_rise_over_run=float(r["slope_pct"]) / 100.0)
        got = {"ros_ftmin": out.ros_head_m_s * FTMIN_PER_MS,
               "back_ftmin": out.ros_back_m_s * FTMIN_PER_MS,
               "lb": out.length_to_width,
               "ib_btuftps": out.fireline_intensity_kw_m / KW_PER_M_PER_BTU_FT_S,
               "fl_ft": out.flame_length_m / 0.3048,
               "dir_max": out.direction_of_max_spread_deg}
        for k, v in got.items():
            assert v == pytest.approx(float(r[k]), rel=1e-7, abs=1e-9), (r["fm"], k, r)


def test_surface_rates_matches_behave_for_many_fuels_at_once():
    groups = {}
    for r in csv.DictReader(REF.open()):
        if r["wind_mode"] == "1" and int(r["fm"]) >= 100:     # 20-ft wind, burnable
            m = tuple(float(r[k]) for k in ("m1", "m10", "m100", "mh", "mw"))
            groups.setdefault((m, float(r["wind_mph"])), []).append(r)
    assert sum(map(len, groups.values())) > 100 and max(map(len, groups.values())) > 1
    for (m, mph), rs in groups.items():
        col = lambda k: np.array([float(r[k]) for r in rs])        # noqa: E731
        head, back, lb, dirn = surface_rates(col("fm").astype(int), m, mph * 0.44704, col("slope_pct") / 100.0,
                                             col("wind_dir"))
        for k, got in (("ros_ftmin", head * FTMIN_PER_MS), ("back_ftmin", back * FTMIN_PER_MS), ("lb", lb),
                       ("dir_max", dirn)):
            assert got == pytest.approx(col(k), rel=1e-7, abs=1e-9), (m, mph, k)


def test_non_burnable_fuel_does_not_spread():
    out = surface_fire("NB1", (0.06, 0.07, 0.08, 0.6, 0.9), 10.0)
    assert out.ros_head_m_s == 0.0 and out.fireline_intensity_kw_m == 0.0


def test_service_flow_and_needed_fire_flow():
    c = meter_coef_si(20.0, 15.0)
    assert c * math.sqrt(15.0 * 0.70307) * 1000.0 == pytest.approx(20.0 * 0.0630901964, rel=1e-9)
    assert iso_needed_fire_flow_lps(150.0) == pytest.approx(500 * 0.0630901964)
    assert iso_needed_fire_flow_lps(5.0) == pytest.approx(1500 * 0.0630901964)


def test_wind_follows_a_record_from_the_ignitions_hour_scaled_to_the_tier():
    from wds.fire.chain import draw_wind
    # three days of reports: 3 m/s from the south, then a calm hour, then from the west
    hours = np.arange(72) + 400_000 * 24
    u = np.tile(np.r_[np.full(10, 3.0), 0.0, np.full(13, 4.0)], 3)
    frm = np.where(u > 0, np.tile(np.r_[np.full(11, 180.0), np.full(13, 270.0)], 3), np.nan)
    u[30] = np.nan                                  # day 2 misses a report at 06:00
    obs = np.c_[hours, u, frm]
    rng = np.random.default_rng(0)
    for _ in range(20):
        w, h, rec = draw_wind(rng, obs, 8.5 * 3600, 6.0, 4, nearest=50)
        assert rec.endswith("T08")
        assert w == pytest.approx([6.0, 6.0, 0.0, 8.0]) and h == [0.0, 0.0, 0.0, 90.0]
    # a 6-hour stretch from 05:00 crosses day 2's gap: only days 1 and 3 qualify
    recs = {draw_wind(rng, obs, 5 * 3600, 3.0, 6, nearest=50)[2] for _ in range(30)}
    assert len(recs) == 2


@pytest.mark.parametrize("exponent, refused", [(0.5, False), (1.0, True)])
def test_fire_leaks_refuse_another_emitter_exponent(tmp_path, exponent, refused) -> None:
    """EPANET applies one emitter exponent to every emitter; leaks are sized for 0.5."""
    import json

    import wntr

    from wds.envs.epanet_control import EpanetControlEnv

    wn = wntr.network.WaterNetworkModel()
    wn.add_reservoir("R", base_head=50.0)
    wn.add_junction("J", base_demand=0.001)
    wn.add_pipe("p", "R", "J")
    wn.options.hydraulic.emitter_exponent = exponent
    wntr.network.write_inpfile(wn, str(tmp_path / "m.inp"))
    (tmp_path / "c.json").write_text(json.dumps({"junction_ids": ["J"]}))
    env = EpanetControlEnv(inp_path=str(tmp_path / "m.inp"), customer_junctions_path=str(tmp_path / "c.json"),
                           dt_minutes=5, horizon_steps=2)
    leak = {"junction": "J", "start_step": 0, "end_step": 2, "coef_si": 1e-3,
            "n_services_lost": 1, "n_services": 1}
    spec = {"scenario_id": "s", "dt_minutes": 5, "horizon_steps": 2,
            "fire": {"mode": "profile", "bursts": [], "impacts": {"leaks": [leak]}}}

    def run():          # a leak from step 0 is applied at reset
        env.reset_with_scenario(spec)
        env.step()

    if refused:
        with pytest.raises(ValueError, match="EMITTER EXPONENT 0.5"):
            run()
    else:
        run()


def test_the_reward_weights_are_the_demand_the_simulator_was_given(tiny_cfg):
    """Burned homes stop drawing water, so they must stop counting in the reward."""
    from wntr.epanet.util import EN

    from wds.envs.env import make_env

    env = make_env(tiny_cfg)
    leak = {"junction": "J3", "start_step": 2, "end_step": 3, "coef_si": 1e-4, "n_services_lost": 3, "n_services": 4}
    env.reset(options={"scenario": {
        "scenario_id": "s", "dt_minutes": 5, "horizon_steps": 4,
        "fire": {"mode": "profile", "bursts": [{"per_step_requested_lps": {"3": {"J1": 1.0}}}],
                 "impacts": {"leaks": [leak]}}}})
    core, j3 = env.core, []
    for _ in range(3):
        env.step([0, 0])
        given = [core._q_to_si(core._tk.ENgetnodevalue(int(n), EN.BASEDEMAND)) * 1000 for n in core._junction_node_idx]
        weights = core._step_weights_lps()
        assert weights == pytest.approx(given, abs=1e-4)
        j3.append(weights[3])
    env.close()
    assert j3 == pytest.approx([6.0, 1.5, 1.5], abs=1e-4)      # the leak is closed at step 3; the homes stay lost


def test_epanet_holds_this_steps_demand_on_every_step_and_after_reset(tiny_cfg):
    """Only changed demands are written, so a fire that moves, stops or ends with its day must be undone."""
    from wntr.epanet.util import EN

    from wds.envs.env import make_env

    env = make_env(tiny_cfg)
    core = env.core
    lps = lambda: np.array([core._q_to_si(core._tk.ENgetnodevalue(int(n), int(EN.BASEDEMAND)))      # noqa: E731
                            for n in core._junction_node_idx]) * 1000.0
    day = {"scenario_id": "s", "dt_minutes": 5, "horizon_steps": 4, "fire": {"mode": "profile", "bursts": [
        {"per_step_requested_lps": {"0": {"J1": 0.3}, "1": {"J3": 0.2}, "3": {"J3": 0.4}}}]}}
    env.reset(options={"scenario": {**day, "fire": {"mode": "none"}}})
    clean = lps()
    for _ in range(2):          # the second day reuses the open model
        env.reset(options={"scenario": day})
        for step in range(4):
            want = clean.copy()
            for jid, q in day["fire"]["bursts"][0]["per_step_requested_lps"].get(str(step), {}).items():
                want[core._junction_index[jid]] += q
            np.testing.assert_allclose(lps(), want, rtol=1e-6)
            if step < 3:
                env.step(np.zeros(2, dtype=np.int32))
    env.reset(options={"scenario": {**day, "fire": {"mode": "none"}}})
    assert core._model_reuse
    np.testing.assert_allclose(lps(), clean, rtol=1e-6)
    env.close()
