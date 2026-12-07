"""Shared pytest fixtures (the shipped morganfield catalog, a dummy graph) and two
plain helpers for bare-core env tests: ``core_env`` (an ``EpanetControlEnv`` on a
shipped model) and ``burst_scenario``. Tests import them with ``from conftest import
...``, which needs pytest's default ``prepend`` import mode (not ``importlib``)."""
from __future__ import annotations


# Pin this repo's root to the front of sys.path so the package under test is
# THIS checkout, never a pip-installed sibling (pyproject also sets pythonpath).
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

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
            "node_types": ["tank", "pump", "pump", "valve"] + ["junction"] * 6,
        },
        "edges": {
            "senders": senders.tolist(),
            "receivers": receivers.tolist(),
            "edge_attr": edge_attr.tolist(),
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


INP_PATH = str(_REPO_ROOT / "data" / "networks" / "morganfield" / "morganfield.inp")


@pytest.fixture
def catalog():
    """Multi-discrete catalog built from the SHIPPED morganfield model (pumps + PRVs)."""
    from wds.envs.catalog import MultiDiscreteActionCatalog

    if not _Path(INP_PATH).exists():
        pytest.skip("morganfield shipped model not built")
    cat = MultiDiscreteActionCatalog.build(INP_PATH)
    if cat.n_actuators == 0:
        pytest.skip("morganfield model has no controllable pumps/PRVs")
    return cat


@pytest.fixture
def sibling_x64():
    """Contain the sibling ../salhab_tunable's x64 switch to the test that imports it.

    Its ``local_rule/__init__`` calls ``jax.config.update("jax_enable_x64", True)`` for
    the whole process; without this, every later test would silently run in x64
    while training runs in the x32 default.
    """
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def core_env(net, inp_path=None, **kw):
    """A bare ``EpanetControlEnv`` (no wrappers) on the shipped ``<net>`` model, or on
    ``inp_path`` (a modified copy of it) with the same ``<net>`` specs.

    5 min x 288 steps matches the shipped INPs' 0:05 hydraulic timestep (dt=60
    against a 5-min INP would misalign the pattern cache); seed 42, PDA. Each test
    passes its own reward and initial-state keywords.
    """
    from wds.envs.epanet_control import EpanetControlEnv

    specs = _Path(f"data/networks/{net}/specs")
    return EpanetControlEnv(
        inp_path=inp_path or f"data/networks/{net}/{net}.inp",
        dt_minutes=5, horizon_steps=288, seed=42, demand_model="PDA",
        action_catalog_path=str(specs / "action_catalog.json"),
        customer_junctions_path=str(specs / "customer_junctions.json"),
        **kw,
    )


def burst_scenario(sid, fire_lps, junction="J-53", dt=5):
    """One constant ``fire_lps`` burst at ``junction`` on all 288 steps; no fire at 0."""
    return {
        "scenario_id": sid, "seed": 42, "dt_minutes": dt, "horizon_steps": 288,
        "demand": {"type": "none"}, "controls": {},
        "fire": {"mode": "bursts", "bursts": [{
            "burst_id": "t", "junction_ids": [junction],
            "fire_fighting_end_step": 287,
            "per_step_requested_lps": {str(t): {junction: fire_lps}
                                       for t in range(288)},
        }]} if fire_lps > 0 else {},
    }
