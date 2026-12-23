"""The observation map and the GNN graph are built from the model, never kept as files."""
from __future__ import annotations

import json

import numpy as np
import pytest


def _model():
    import wntr

    wn = wntr.network.WaterNetworkModel()
    wn.add_reservoir("R", base_head=40.0)
    for i, z in enumerate((10.0, 12.0, 5.0, 8.0)):
        wn.add_junction(f"J{i}", base_demand=0.002 * i, elevation=z)
    wn.add_tank("T", elevation=30.0, init_level=3.0, min_level=0.0, max_level=6.0, diameter=10.0)
    wn.add_curve("pc", "HEAD", [(0.02, 30.0)])
    wn.add_pump("P", "R", "J0", pump_type="HEAD", pump_parameter="pc")
    wn.add_pipe("a", "J0", "J1", length=300.0, diameter=0.3, roughness=120.0)
    wn.add_valve("V", "J1", "J2", diameter=0.2, valve_type="PRV", initial_setting=20.0)
    wn.add_pipe("b", "J2", "J3", length=150.0, diameter=0.15, roughness=100.0)
    wn.add_pipe("c", "J3", "T", length=50.0, diameter=0.2, roughness=110.0)
    return wn


@pytest.fixture
def inp(tmp_path):
    import wntr

    wntr.network.write_inpfile(_model(), str(tmp_path / "m.inp"))
    (tmp_path / "c.json").write_text(json.dumps({"junction_ids": ["J1", "J3"]}))
    return tmp_path


def test_map_matches_what_the_core_fills(inp):
    from wds.envs.env import build_observation_map, validate_observation_contract
    from wds.envs.epanet_control import EpanetControlEnv

    obs_map = build_observation_map(inp / "m.inp")
    assert [(s["name"], s["length"]) for s in obs_map["segments"]] == [
        ("junction_service", 4), ("tank_levels", 1), ("tank_level_deltas", 1), ("time_features", 2),
        ("pump_speeds", 1), ("pump_status", 1), ("valve_settings", 1), ("valve_status", 1),
        ("junction_fire_request", 4)]
    assert obs_map["obs_dim"] == 2 * 4 + 2 * 1 + 2 * 1 + 2 * 1 + 2
    core = EpanetControlEnv(inp_path=str(inp / "m.inp"), customer_junctions_path=str(inp / "c.json"),
                            dt_minutes=5, horizon_steps=2)
    core.observation_map = obs_map
    obs, _ = core.reset_with_scenario({"scenario_id": "s", "dt_minutes": 5, "horizon_steps": 2,
                                       "fire": {"mode": "profile", "bursts": []}})
    validate_observation_contract(core, obs_map)
    assert obs.shape == (obs_map["obs_dim"],)
    assert obs_map["id_lists"]["junction_ids"] == core._junction_ids


def test_graph_builds_a_gnn_and_ignores_the_file_units(inp):
    import jax
    import jax.numpy as jnp
    import wntr

    from rl.model_factory import build_actor_critic_md
    from wds.envs.env import build_observation_map
    from wds.graph_spec import build_graph_spec, graph_spec_for_env

    gs = graph_spec_for_env({"inp_path": str(inp / "m.inp"), "customer_junctions_path": str(inp / "c.json")})
    assert gs["nodes"]["node_ids"] == ["J0", "J1", "J2", "J3"]
    assert gs["edges"]["actuator_ends"] == {"P": [-1, 0], "V": [1, 2]}
    assert [r[-1] for r in gs["nodes"]["node_attr"]] == [0.0, 1.0, 0.0, 1.0]   # is_customer

    # the same model saved in US units gives the same graph
    wntr.network.write_inpfile(_model(), str(inp / "gpm.inp"), units="GPM")
    us = build_graph_spec(wntr.network.WaterNetworkModel(str(inp / "gpm.inp")),
                          gs["nodes"]["node_ids"], ["J1", "J3"])
    np.testing.assert_allclose(us["edges"]["edge_attr"], gs["edges"]["edge_attr"], atol=1e-4)
    np.testing.assert_allclose(us["nodes"]["node_attr"], gs["nodes"]["node_attr"], atol=1e-4)

    obs_map = build_observation_map(inp / "m.inp")
    net = build_actor_critic_md({"type": "gnn", "gnn_hidden": 16}, n_actuators=2, max_levels=3,
                                action_nvec=[3, 3], actuator_ids=["P", "V"],
                                graph_spec=gs, observation_map=obs_map)
    obs = jnp.zeros((1, obs_map["obs_dim"]))
    out = net.apply(net.init(jax.random.PRNGKey(0), obs), obs)
    assert out.logits.shape == (1, 2, 3) and bool(jnp.all(jnp.isfinite(out.logits)))


def test_the_catalog_builder_tells_pumps_by_type_not_by_name(inp):
    """The pump here is called ``P``; nothing in EPANET makes a pump's name start with PU."""
    from scripts.data.build_catalog import reachability
    from wds.envs.catalog import MultiDiscreteActionCatalog

    # EPANET reads section titles in any case
    (inp / "m.inp").write_text((inp / "m.inp").read_text().replace("[PUMPS]", "[Pumps]").replace("[VALVES]", "[valves]"))
    catalog = MultiDiscreteActionCatalog.build(str(inp / "m.inp"), pump_levels=[0.85, 0.9, 0.95, 1.0],
                                               prv_setpoints_by_id={"V": [15.0, 17.5, 20.0, 22.5, 25.0]})
    dead, stats = reachability(catalog, {"V": 20.0}, {"pump_max_delta": 0.06, "valve_max_delta": 2.6})
    assert dead == [] and {a: s["reachable_nondesign"] for a, s in stats.items()} == {"P": 3, "V": 4}
