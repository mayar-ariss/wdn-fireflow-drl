"""Shared pytest fixtures: a dummy graph spec and observation map."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def dummy_graph_spec():
    """Create a minimal graph spec for testing.

    10 nodes, 15 edges (10 pipes, 3 pumps, 2 valves).
    Edge attributes are 8-dim with one-hot type flags at indices 3-5.
    Node attributes are 7-dim with proximity flags.
    """
    n_nodes = 10
    n_edges = 15

    edge_types = [0] * 10 + [1] * 3 + [2] * 2
    np.random.seed(42)
    np.random.shuffle(edge_types)

    edge_attr = np.zeros((n_edges, 8), dtype=np.float32)
    for i, etype in enumerate(edge_types):
        edge_attr[i, 0] = np.random.rand()
        edge_attr[i, 1] = np.random.rand()
        edge_attr[i, 2] = np.random.rand()
        edge_attr[i, 3 + etype] = 1.0

    node_attr = np.zeros((n_nodes, 7), dtype=np.float32)
    node_attr[0, 3] = 1.0  # tank
    node_attr[1, 4] = 1.0  # pump
    node_attr[2, 4] = 1.0  # pump
    node_attr[3, 5] = 1.0  # valve

    senders = np.random.randint(0, n_nodes, size=n_edges).astype(np.int32)
    receivers = np.random.randint(0, n_nodes, size=n_edges).astype(np.int32)

    return {
        "nodes": {
            "node_ids": [f"J{i}" for i in range(n_nodes)],
            "node_attr": node_attr.tolist(),
            "critical_mask": [True] * 4 + [False] * 6,
        },
        "edges": {
            "senders": senders.tolist(),
            "receivers": receivers.tolist(),
            "edge_attr": edge_attr.tolist(),
            "edge_ids": [f"L{i}" for i in range(n_edges)],
            # the 3 pumps and 2 valves are the actuators
            "actuator_ends": {f"L{i}": [int(senders[i]), int(receivers[i])]
                              for i, t in enumerate(edge_types) if t},
        },
    }


@pytest.fixture
def dummy_obs_map():
    """Create a minimal observation map for testing.

    Two segments (junction_service, junction_fire_request) each of length 10.
    """
    n_nodes = 10
    return {
        "obs_dim": n_nodes * 2,
        "segments": [
            {"name": "junction_service", "start": 0, "length": n_nodes},
            {"name": "junction_fire_request", "start": n_nodes, "length": n_nodes},
        ],
    }


@pytest.fixture(scope="module")
def tiny_cfg(tmp_path_factory):
    """A training config for the 4-junction model of ``test_derived_specs``, every file written
    to a temp dir: two PPO updates, 2 envs, 4-step days that a fire can end early."""
    import json

    import wntr

    from tests.test_derived_specs import _model
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.scenarios.scenario_spec import ScenarioSpec

    d = tmp_path_factory.mktemp("tiny")
    wntr.network.write_inpfile(_model(), str(d / "m.inp"))
    (d / "c.json").write_text(json.dumps({"junction_ids": ["J1", "J3"]}))
    catalog = MultiDiscreteActionCatalog.build(str(d / "m.inp"), pump_levels=[0.85, 0.9, 0.95, 1.0],
                                               prv_setpoints_by_id={"V": [15.0, 17.5, 20.0, 22.5, 25.0]})
    (d / "cat.json").write_text(json.dumps(catalog.to_catalog_json()))
    for split, seed in (("train", 0), ("eval", 100)):
        specs = [ScenarioSpec(
            scenario_id=f"{split}_{i}", seed=seed + i, dt_minutes=5, horizon_steps=4,
            demand={"type": "none"}, controls={},
            # odd days burn from step i on, hard enough to end the day
            fire={"mode": "profile", "metadata": {"tier": 1}, "bursts": [
                {"per_step_requested_lps": {str(k): {"J3": 400.0} for k in range(i, 5)} if i % 2 else {}}]})
            for i in range(6)]
        (d / f"{split}.jsonl").write_text("".join(
            json.dumps(s.to_dict(include_hash=True)) + "\n" for s in specs))
    return {
        "seed": 1, "run": {"name": "smoke", "output_dir": str(d / "runs")},
        "env": {"inp_path": str(d / "m.inp"), "spec_dir": str(d), "customer_junctions_path": str(d / "c.json"),
                "dt_minutes": 5, "horizon_steps": 4, "terminate_below_m": 15.0, "absorbing_charge_per_step": 25.0},
        "masking": {"rate_limits": {"enabled": True, "pump_max_delta": 0.06, "valve_max_delta": 2.6}},
        "action_space": {"catalog_path": str(d / "cat.json")},
        "scenarios": {f"{s}_path": str(d / f"{s}.jsonl") for s in ("train", "val", "eval", "stress")},
        "collection": {"num_envs": 2, "max_env_steps": 24}, "checkpoint": {"every_env_steps": 12},
        "learner": {"lr_schedule": "linear"},
        "ppo": {"rollout_steps": 6, "minibatch_size": 6, "n_epochs": 1},
        "network": {"type": "mlp", "trunk_hidden": [16]},
    }
