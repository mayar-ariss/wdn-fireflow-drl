"""The wildfire impact chain (wds/fire): Behave parity, scenario sampling on the
landscape, and the env applying ``fire.impacts``."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import INP_PATH, burst_scenario, core_env
from wds.fire.chain import build_chain_fire, iso_needed_fire_flow_lps, load_geometry, meter_coef_si, replay_fire
from wds.fire.surface import FTMIN_PER_MS, KW_PER_M_PER_BTU_FT_S, surface_fire, surface_rates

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


@pytest.fixture(scope="module")
def chain_setup():
    import wntr

    cfg = yaml.safe_load(CFG.read_text())["fire"]["chain"]
    cfg["tiers"] = {int(k): v for k, v in cfg["tiers"].items()}
    from scripts.data.generate_scenarios import _landscape

    wn = wntr.network.WaterNetworkModel(INP_PATH)
    geo = load_geometry(INP_PATH, [j for j in wn.junction_name_list if j.startswith("J-")])
    return cfg, geo, _landscape(CFG.parent, cfg["landscape"])


def test_chain_scenario_is_consistent(chain_setup):
    # determinism: test_corpus_reproducible.py regenerates the corpus byte for byte
    cfg, geo, land = chain_setup
    a = build_chain_fire(np.random.default_rng(0), cfg, 3, geo, land, 288, 5)
    # the ignition burns and the front reaches a consumer junction in time
    h = a["metadata"]["hazard"]
    (r,), (c,) = land.rowcol((h["x0"], h["y0"]))
    assert land.burnable[r, c] and land.fuel[r, c] == h["ignition_fuel"]
    fire = replay_fire(cfg, land, h)
    assert fire.burned_ha(288 * 300.0) == pytest.approx(h["burned_ha"])
    assert fire.buildings_burned(288 * 300.0) == h["buildings_burned"]
    t = fire.arrival_s(np.vstack([geo.catch_pts[i] for i in np.flatnonzero(geo.consumer)])).min()
    assert t < 288 * 300.0 - (math.ceil(max(cfg["response"]["response_minutes"]) / 5) + 1) * 300.0
    junctions = set(geo.junctions)
    assert a["impacts"]["leaks"] and a["impacts"]["pumps"]          # so the loops below check something
    lost = {}
    for lk in a["impacts"]["leaks"]:
        assert lk["junction"] in junctions and 0 <= lk["start_step"] < min(288, lk["end_step"])
        lost[lk["junction"]] = lost.get(lk["junction"], 0) + lk["n_services_lost"]
        assert lost[lk["junction"]] <= lk["n_services"]
    for p in a["impacts"]["pumps"]:
        assert p["pump"] in geo.pumps and p["start_step"] < p["end_step"]
    meta = a["metadata"]
    assert meta["fire_model"] == "chain"
    engines = meta["n_engines"]
    eng = cfg["response"]["engines"]
    assert (eng[0] <= engines <= eng[1]) if isinstance(eng, list) else engines == eng
    # this fire reaches more junctions than there are engines, so the cap binds
    assert meta["n_reached_junctions"] > engines
    assert max(map(len, a["bursts"][0]["per_step_requested_lps"].values())) == engines


def test_inp_demands_round_to_the_sdwis_connection_count(chain_setup):
    # build_chain_fire's per-junction service count, over every consumer
    cfg, geo, _ = chain_setup
    base = geo.base_lps[geo.consumer]
    per = base.sum() / cfg["damage"]["service_connections"]
    total = sum(max(1, round(float(b) / per)) for b in base)
    assert abs(total - cfg["damage"]["service_connections"]) <= 0.02 * cfg["damage"]["service_connections"]


@pytest.mark.slow       # 16 tier-3 fires, each built and replayed hour by hour: about 5 min
def test_engines_never_start_after_the_site_burned_out_and_pumps_trip_at_first_contact(chain_setup):
    cfg, geo, land = chain_setup
    dt_s, step = 300.0, lambda t: int(math.ceil(t / 300.0 - 1e-9))
    pts = np.vstack(geo.catch_pts)
    splits = np.cumsum([len(c) for c in geo.catch_pts])[:-1]
    idx = {j: i for i, j in enumerate(geo.junctions)}
    buf = cfg["damage"]["power_loss_buffer_m"]
    grid = np.mgrid[-buf:buf:5.0, -buf:buf:5.0].reshape(2, -1).T
    disk = grid[np.hypot(*grid.T) <= buf]
    late = step(max(cfg["damage"]["structure_burn_hours"]) * 3600.0) + 1      # rounding of arrival + burn
    n_pumps = 0
    for seed in range(16):
        out = build_chain_fire(np.random.default_rng(seed), cfg, 3, geo, land, 288, 5)
        fire = replay_fire(cfg, land, out["metadata"]["hazard"])
        first = [a.min() for a in np.split(fire.arrival_s(pts), splits)]
        start = {}
        for s, row in out["bursts"][0]["per_step_requested_lps"].items():
            for j in row:
                start[j] = min(start.get(j, 288), int(s))
        for j, s in start.items():
            assert s - step(first[idx[j]]) <= late, (seed, j)
        got = {p["pump"]: p["start_step"] for p in out["impacts"]["pumps"]}
        for p, xy in zip(geo.pumps, geo.pump_xy):
            t = float(fire.arrival_s(xy, buf)[0])
            assert got.get(p) == (step(t) if t < 288 * dt_s else None), (seed, p)
            # no point within the buffer burns before the trip
            r, c = land.rowcol(xy + disk)
            assert t <= fire.t0_s + fire.tau[r, c].min(), (seed, p)
            n_pumps += p in got
    assert n_pumps > 0                       # tier 3 on 16 seeds trips some station


# ---------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------
def _env():
    return core_env("morganfield", service_pressure_min_m=20.0, step_penalty_clip=30.0)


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
        dirty = burst_scenario("A", 3.0)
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
