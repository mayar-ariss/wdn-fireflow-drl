"""The wildfire impact chain (wds/fire): Behave parity, the analytic ellipse,
scenario sampling, and the env applying ``fire.impacts``."""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import INP_PATH, burst_scenario, core_env
from wds.fire.chain import (EllipseFire, build_chain_fire, iso_needed_fire_flow_lps,
                            load_geometry, meter_coef_si)
from wds.fire.surface import FTMIN_PER_MS, KW_PER_M_PER_BTU_FT_S, surface_fire

REF = Path(__file__).resolve().parents[1] / "scripts/validation/behave_reference/surface_reference.csv"
CFG = Path(__file__).resolve().parents[1] / "data/networks/morganfield/scenario_config.yaml"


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


def test_non_burnable_fuel_does_not_spread():
    out = surface_fire("NB1", (0.06, 0.07, 0.08, 0.6, 0.9), 10.0)
    assert out.ros_head_m_s == 0.0 and out.fireline_intensity_kw_m == 0.0


def test_ellipse_arrival_matches_behave_ray_spread():
    surf = surface_fire("GR2", (0.06, 0.07, 0.08, 0.6, 0.9), 6.0)
    assert surf.length_to_width > 1.5
    fire = EllipseFire.from_surface(surf, 100.0, 200.0, t0_s=600.0, t_stop_s=1e9, heading_deg=30.0)
    for off_deg in (0.0, 45.0, 90.0, 135.0, 180.0, 250.0):
        d = 500.0
        bearing = math.radians(30.0 + off_deg)
        pt = (100.0 + d * math.sin(bearing), 200.0 + d * math.cos(bearing))
        want = 600.0 + d / surf.ros_towards(math.radians(off_deg))
        assert fire.arrival_s(pt)[0] == pytest.approx(want, rel=1e-9)
    # growth stops at t_stop: the far head point is never reached
    stopped = EllipseFire.from_surface(surf, 0.0, 0.0, 0.0, t_stop_s=60.0, heading_deg=0.0)
    assert np.isinf(stopped.arrival_s((0.0, surf.ros_head_m_s * 61.0)))[0]


def test_service_flow_and_needed_fire_flow():
    c = meter_coef_si(20.0, 15.0)
    assert c * math.sqrt(15.0 * 0.70307) * 1000.0 == pytest.approx(20.0 * 0.0630901964, rel=1e-9)
    assert iso_needed_fire_flow_lps(150.0) == pytest.approx(31.5451, rel=1e-5)
    assert iso_needed_fire_flow_lps(5.0) == pytest.approx(1500 * 0.0630901964)


@pytest.fixture(scope="module")
def chain_setup():
    import wntr

    cfg = yaml.safe_load(CFG.read_text())["fire"]["chain"]
    cfg["tiers"] = {int(k): v for k, v in cfg["tiers"].items()}
    wn = wntr.network.WaterNetworkModel(INP_PATH)
    geo = load_geometry(INP_PATH, [j for j in wn.junction_name_list if j.startswith("J-")])
    return cfg, geo


def test_chain_scenario_is_deterministic_and_consistent(chain_setup):
    cfg, geo = chain_setup
    a = build_chain_fire(np.random.default_rng(7), cfg, 2, geo, 288, 5)
    b = build_chain_fire(np.random.default_rng(7), cfg, 2, geo, 288, 5)
    assert a == b
    junctions = set(geo.junctions)
    lost = {}
    for lk in a["impacts"]["leaks"]:
        assert lk["junction"] in junctions and 0 <= lk["start_step"] < 288 < lk["end_step"] + 288
        lost[lk["junction"]] = lost.get(lk["junction"], 0) + lk["n_services_lost"]
        assert lost[lk["junction"]] <= lk["n_services"]
    for p in a["impacts"]["pumps"]:
        assert p["pump"] in geo.pumps and p["start_step"] < p["end_step"]
    meta = a["metadata"]
    assert meta["n_reached_junctions"] >= 1 and meta["fire_model"] == "chain"
    engines = meta["n_engines"]
    eng = cfg["response"]["engines"]
    assert (eng[0] <= engines <= eng[1]) if isinstance(eng, list) else engines == eng
    for row in a["bursts"][0]["per_step_requested_lps"].values():
        assert len(row) <= engines


def test_services_add_up_to_the_sdwis_connection_count(chain_setup):
    cfg, geo = chain_setup
    base = geo.base_lps[geo.consumer]
    per = base.sum() / cfg["damage"]["service_connections"]
    total = sum(max(1, round(float(b) / per)) for b in base)
    assert abs(total - cfg["damage"]["service_connections"]) <= 0.02 * cfg["damage"]["service_connections"]


def test_engines_never_start_after_the_site_burned_out_and_pumps_trip_at_first_contact(chain_setup):
    cfg, geo = chain_setup
    dt_s, step = 300.0, lambda t: int(math.ceil(t / 300.0 - 1e-9))
    pts = np.vstack(geo.catch_pts)
    splits = np.cumsum([len(c) for c in geo.catch_pts])[:-1]
    idx = {j: i for i, j in enumerate(geo.junctions)}
    th = np.linspace(0.0, 2.0 * math.pi, 20000, endpoint=False)
    buf = cfg["damage"]["power_loss_buffer_m"]
    rim = buf * np.c_[np.sin(th), np.cos(th)]
    late = step(max(cfg["damage"]["structure_burn_hours"]) * 3600.0) + 1      # rounding of arrival + burn
    n_pumps = 0
    for seed in range(40):
        out = build_chain_fire(np.random.default_rng(seed), cfg, 3, geo, 288, 5)
        h = out["metadata"]["hazard"]
        fire = EllipseFire(**{k: h[k] for k in EllipseFire.__dataclass_fields__})
        first = [a.min() for a in np.split(fire.arrival_s(pts), splits)]
        start = {}
        for s, row in out["bursts"][0]["per_step_requested_lps"].items():
            for j in row:
                start[j] = min(start.get(j, 288), int(s))
        for j, s in start.items():
            assert s - step(first[idx[j]]) <= late, (seed, j)
        got = {p["pump"]: p["start_step"] for p in out["impacts"]["pumps"]}
        for p, xy in zip(geo.pumps, geo.pump_xy):
            t = (fire.t0_s if math.hypot(fire.x0 - xy[0], fire.y0 - xy[1]) <= buf
                 else float(fire.arrival_s(xy + rim).min()))
            assert got.get(p) == (step(t) if t < 288 * dt_s else None), (seed, p)
            n_pumps += p in got
    assert n_pumps > 0                       # tier 3 on 40 seeds trips some station


# ---------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------
def _env():
    if not Path("data/networks/morganfield/specs/customer_junctions.json").exists():
        pytest.skip("morganfield specs not generated")
    return core_env("morganfield", service_pressure_min_m=20.0, initial_tank_mode="full", step_penalty_clip=30.0)


def _a_pump(env):
    env.reset_with_scenario(burst_scenario("probe", 0.0))
    return env._pump_ids[0]


def _with_impacts(sid, impacts):
    sc = burst_scenario(sid, 0.0)
    sc["fire"] = {"mode": "profile", "bursts": [], "impacts": impacts}
    return sc


def test_env_leak_is_c_sqrt_p_and_replaces_domestic_demand():
    from wntr.epanet.util import EN

    env = _env()
    try:
        coef = 4 * meter_coef_si(20.0, 15.0)
        env.reset_with_scenario(_with_impacts("leak", {"leaks": [
            {"junction": "J-53", "start_step": 1, "end_step": 3, "coef_si": coef,
             "n_services_lost": 5, "n_services": 5}]}))
        i = env._junction_index["J-53"]
        node = int(env._junction_node_idx[i])
        for step in (1, 2, 3):
            _, _, _, info = env.step()
            p = float(info["junction_pressure_m"][i])
            demand_lps = env._q_to_si(env._tk.ENgetnodevalue(node, int(EN.DEMAND))) * 1000.0
            leak = coef * math.sqrt(max(p, 0.0)) * 1000.0 if step < 3 else 0.0
            # every structure lost: no domestic demand, the node draws only its leak;
            # once isolated, EN.DEMAND must not keep the last emitter flow (EPANET 2.2
            # does at coefficient 0), short of the solver's tolerance on a ~0 emitter
            assert demand_lps == pytest.approx(leak, abs=1e-2), step
            assert info["leak_total_lps"] == pytest.approx(leak, abs=1e-6)
    finally:
        env.close()


def test_env_pump_outage_holds_the_command_and_restores_it():
    from wntr.epanet.util import EN

    from wds.envs.catalog import ACTUATOR_TYPE_PUMP, write_setting

    env = _env()
    try:
        pump = _a_pump(env)
        env.reset_with_scenario(_with_impacts("pump", {"pumps": [
            {"pump": pump, "start_step": 2, "end_step": 4, "cause": "power"}]}))
        link = int(env._tk.ENgetlinkindex(pump))

        def setting():
            return float(env._tk.ENgetlinkvalue(link, int(EN.SETTING)))

        before = setting()
        assert before > 0.0
        env.step()
        assert setting() == before and env._pumps_out == {}
        env.step()                                   # power lost
        assert setting() == 0.0 and env._pumps_out == {pump: before}
        write_setting(env, pump, ACTUATOR_TYPE_PUMP, 0.8)   # the agent commands it meanwhile
        assert setting() == 0.0 and env._pumps_out[pump] == 0.8
        env.step()
        _, _, _, info = env.step()                # power back: the latest command
        assert setting() == pytest.approx(0.8) and info["n_pumps_out"] == 0
    finally:
        env.close()


def test_env_reuse_after_impacts_leaks_nothing():
    env_fresh = _env()

    from wntr.epanet.util import EN

    def run(env, sc, n=4):
        # EN.DEMAND where the leak was: a stale emitter flow shows up only there
        env.reset_with_scenario(sc)
        node = int(env._junction_node_idx[env._junction_index["J-53"]])
        return [(env.step()[1], env._tk.ENgetnodevalue(node, int(EN.DEMAND))) for _ in range(n)]

    try:
        ref = run(env_fresh, burst_scenario("B", 3.0))
    finally:
        env_fresh.close()
    env = _env()
    try:
        dirty = copy.deepcopy(burst_scenario("A", 3.0))
        dirty["fire"]["impacts"] = {
            "leaks": [{"junction": "J-53", "start_step": 0, "end_step": 288, "coef_si": 0.01,
                       "n_services_lost": 3, "n_services": 10}],
            "pumps": [{"pump": _a_pump(env), "start_step": 0, "end_step": 288, "cause": "power"}]}
        run(env, dirty)
        got = run(env, burst_scenario("B", 3.0))
        assert env._model_reuse
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)
    finally:
        env.close()
