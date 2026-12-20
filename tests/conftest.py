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
