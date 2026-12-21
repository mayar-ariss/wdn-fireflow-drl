"""The network graph a GNN trunk is built on, from the WNTR model (SI units).

Nodes are the junctions, in observation order; every pipe, pump and valve between two
junctions is an edge, stored in both directions. Features are scaled to [0, 1] (the
elevation change to [-1, 1]) so none swamps the messages; raw values sit beside them.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any, Dict, List, Sequence


def _bfs_hops(adj: List[List[int]], sources: Sequence[int]) -> List[int]:
    """Hops from each node to the nearest source; unreachable nodes get max + 1."""
    dist = [-1] * len(adj)
    queue = deque(sources)
    for s in sources:
        dist[s] = 0
    while queue:
        n = queue.popleft()
        for m in adj[n]:
            if dist[m] == -1:
                dist[m] = dist[n] + 1
                queue.append(m)
    far = max((d for d in dist if d >= 0), default=0) + 1
    return [d if d >= 0 else far for d in dist]


def build_graph_spec(wn, junction_ids: Sequence[str], customer_ids: Sequence[str]) -> Dict[str, Any]:
    """Graph spec for ``wn`` over ``junction_ids`` (the observation's junction order).

    ``customer_ids`` is the scored junction set, the ``is_customer`` node feature.
    """
    junction_ids = list(junction_ids)
    index = {j: i for i, j in enumerate(junction_ids)}
    customers = set(customer_ids)
    sources = set(wn.tank_name_list) | set(wn.reservoir_name_list)

    senders: List[int] = []
    receivers: List[int] = []
    kinds: List[int] = []
    edge_ids: List[str] = []
    raw: List[List[float]] = []          # length m, diameter m, Hazen-Williams C
    links = ([(n, 0) for n in wn.pipe_name_list] + [(n, 1) for n in wn.pump_name_list]
             + [(n, 2) for n in wn.valve_name_list])
    for name, kind in links:
        link = wn.get_link(name)
        i, j = index.get(link.start_node_name), index.get(link.end_node_name)
        if i is None or j is None:
            continue
        attr = ([float(link.length), float(link.diameter), float(link.roughness)] if kind == 0
                else [0.0, float(link.diameter), 0.0] if kind == 2 else [0.0, 0.0, 0.0])
        for s, r in ((i, j), (j, i)):
            senders.append(s)
            receivers.append(r)
            kinds.append(kind)
            edge_ids.append(name)
            raw.append(attr)
    if not senders:
        raise ValueError("the model has no link between two junctions")

    # each pump/valve's (upstream, downstream) junction index, -1 for a tank or reservoir end
    actuator_ends = {n: [index.get(wn.get_link(n).start_node_name, -1), index.get(wn.get_link(n).end_node_name, -1)]
                     for n in list(wn.pump_name_list) + list(wn.valve_name_list)}
    tank_adjacent = sorted({index[e] for n in wn.pipe_name_list
                            for a, e in ((wn.get_link(n).start_node_name, wn.get_link(n).end_node_name),
                                         (wn.get_link(n).end_node_name, wn.get_link(n).start_node_name))
                            if a in sources and e in index})
    pump_outlets = sorted({i for n in wn.pump_name_list if (i := index.get(wn.get_link(n).end_node_name)) is not None})
    valve_outlets = sorted({i for n in wn.valve_name_list if (i := index.get(wn.get_link(n).end_node_name)) is not None})

    adj: List[List[int]] = [[] for _ in junction_ids]
    for s, r in zip(senders, receivers):
        adj[s].append(r)
    hops = {k: _bfs_hops(adj, v) for k, v in
            (("tank", tank_adjacent), ("pump", pump_outlets), ("valve", valve_outlets))}
    deg = Counter(senders)
    degree = [deg[i] for i in range(len(junction_ids))]
    elevation = [float(wn.get_node(j).elevation) for j in junction_ids]
    base_demand = [float(wn.get_node(j).base_demand) for j in junction_ids]

    def scale(xs, span):
        return [x / (span + 1e-8) for x in xs]

    def closeness(d):
        return [1.0 - x for x in scale(d, max(d))]

    e_lo, d_lo = min(elevation), min(base_demand)
    node_cols = [scale([e - e_lo for e in elevation], max(elevation) - e_lo),
                 scale([d - d_lo for d in base_demand], max(base_demand) - d_lo),
                 scale(degree, max(degree)),
                 closeness(hops["tank"]), closeness(hops["pump"]), closeness(hops["valve"]),
                 [float(j in customers) for j in junction_ids]]

    # K = 10.67 L / (C^1.852 D^4.87), SI: the pipe's resistance, log-scaled (1 = highest)
    log_k = [math.log1p(10.67 * L / (C ** 1.852 * D ** 4.87)) if D > 0 and C > 0 else 0.0
             for L, D, C in raw]
    raw_max = [max(a[k] for a in raw) for k in range(3)]
    rise = [elevation[r] - elevation[s] for s, r in zip(senders, receivers)]
    edge_cols = [*(scale([a[k] for a in raw], raw_max[k]) for k in range(3)),
                 *([float(t == k) for t in kinds] for k in range(3)),
                 scale(log_k, max(log_k)),
                 scale(rise, max(abs(x) for x in rise))]

    # the junctions next to a tank, reservoir, pump or valve are read out individually
    critical = set(tank_adjacent) | set(pump_outlets) | set(valve_outlets)
    critical |= {n for s, r, t in zip(senders, receivers, kinds) if t in (1, 2) for n in (s, r)}

    return {
        "nodes": {
            "node_ids": junction_ids,
            "n_nodes": len(junction_ids),
            "ordering": "inp_order",
            "critical_mask": [i in critical for i in range(len(junction_ids))],
            "node_attr_names": ["elevation_norm", "base_demand_norm", "degree_norm", "proximity_to_tank",
                                "proximity_to_pump", "proximity_to_valve", "is_customer"],
            "node_attr": [[round(v, 6) for v in row] for row in zip(*node_cols)],
            "node_attr_raw": {"elevation_m": elevation, "base_demand_m3s": base_demand, "degree": degree,
                              "hops_to_tank": hops["tank"], "hops_to_pump": hops["pump"],
                              "hops_to_valve": hops["valve"]},
        },
        "edges": {
            "n_edges": len(senders),
            "senders": senders,
            "receivers": receivers,
            "edge_type": kinds,
            "edge_ids": edge_ids,
            "edge_attr_names": ["length_norm", "diameter_norm", "roughness_norm", "is_pipe", "is_pump",
                                "is_valve", "head_loss_coef_norm", "elev_diff_norm"],
            "edge_attr": [[round(v, 6) for v in row] for row in zip(*edge_cols)],
            "edge_type_map": {"pipe": 0, "pump": 1, "valve": 2},
            "actuator_ends": actuator_ends,
            "bidirectional": True,
        },
        "node_id_to_index": index,
    }


def graph_spec_for_env(env_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The graph for an env config's model, over its observed junctions, with the
    reward's scored set (``customer_junctions_path``) as the ``is_customer`` feature."""
    import json

    import wntr

    from wds.envs.epanet_scenario import observed_ids
    from wds.paths import ROOT

    wn = wntr.network.WaterNetworkModel(str(ROOT / env_cfg["inp_path"]))
    customers = json.loads((ROOT / env_cfg["customer_junctions_path"]).read_text(encoding="utf-8"))["junction_ids"]
    return build_graph_spec(wn, observed_ids(wn)["junctions"], customers)
