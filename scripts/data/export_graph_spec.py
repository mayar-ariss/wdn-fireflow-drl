from __future__ import annotations


# --- repo-root bootstrap -------------------------------------------------
# Running this file as `python scripts/.../x.py` puts the script's own
# directory (not the repo root) on sys.path; if another checkout of this
# framework is pip-installed in the active environment, absolute imports
# (scripts/wds/rl) would silently resolve there. Pin this
# repo's root to the front of sys.path so this repo always imports
# itself.
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# -------------------------------------------------------------------------

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from scripts.data.inp_parser import read_section_rows


def _extract_junction_data(inp_path: Path) -> Dict[str, Dict[str, float]]:
    """Extract elevation and base demand for each junction from INP file."""
    rows = read_section_rows(inp_path, "JUNCTIONS")
    junction_data: Dict[str, Dict[str, float]] = {}
    for parts in rows:
        if len(parts) < 2:
            continue
        jid = str(parts[0])
        elevation = _float_or(parts[1], 0.0) if len(parts) > 1 else 0.0
        base_demand = _float_or(parts[2], 0.0) if len(parts) > 2 else 0.0
        junction_data[jid] = {"elevation": elevation, "base_demand": base_demand}
    return junction_data


def _extract_tank_connections(inp_path: Path, node_index: Dict[str, int]) -> List[int]:
    """Find junction indices that are directly connected to tanks/reservoirs."""
    tank_connected_junctions: List[int] = []

    # Get tank and reservoir IDs
    tank_ids = {str(parts[0]) for section in ("TANKS", "RESERVOIRS")
                for parts in read_section_rows(inp_path, section)}

    # Find pipes connecting tanks to junctions
    for parts in read_section_rows(inp_path, "PIPES"):
        if len(parts) < 3:
            continue
        n1, n2 = str(parts[1]), str(parts[2])
        # If one end is a tank and the other is a junction we know
        if n1 in tank_ids and n2 in node_index:
            tank_connected_junctions.append(node_index[n2])
        elif n2 in tank_ids and n1 in node_index:
            tank_connected_junctions.append(node_index[n1])

    return list(set(tank_connected_junctions))


def _outlet_junctions(inp_path: Path, section: str, node_index: Dict[str, int]) -> List[int]:
    """Find junction indices that are pump or valve outlets (downstream node).

    Pumps and valves act on the junctions right behind them, so those are
    directly affected by control actions.
    """
    outlet_junctions: List[int] = []

    for parts in read_section_rows(inp_path, section):
        if len(parts) < 3:
            continue
        # Pump/valve format: ID Node1 Node2 ... - Node2 is the outlet (downstream)
        n2 = str(parts[2])
        if n2 in node_index:
            outlet_junctions.append(node_index[n2])

    return list(set(outlet_junctions))


def _build_adjacency_list(
    n_nodes: int, senders: List[int], receivers: List[int]
) -> List[List[int]]:
    """Build adjacency list from edge lists."""
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for s, r in zip(senders, receivers):
        adj[s].append(r)
    return adj


def _bfs_distances(adj: List[List[int]], sources: List[int]) -> List[int]:
    """Compute shortest path distance from each node to nearest source using BFS."""
    from collections import deque

    n_nodes = len(adj)
    distances = [-1] * n_nodes

    # Initialize BFS from all sources
    queue: deque = deque()
    for src in sources:
        if 0 <= src < n_nodes:
            distances[src] = 0
            queue.append(src)

    # BFS
    while queue:
        node = queue.popleft()
        for neighbor in adj[node]:
            if distances[neighbor] == -1:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)

    # Replace unreachable nodes with max distance + 1
    max_dist = max(d for d in distances if d >= 0) if any(d >= 0 for d in distances) else 0
    distances = [d if d >= 0 else max_dist + 1 for d in distances]

    return distances


def _compute_head_loss_coef(length: float, diameter: float, roughness: float) -> float:
    """Compute Hazen-Williams head loss coefficient.

    K = 10.67 * L / (C^1.852 * D^4.87)
    where L = length (m), C = roughness (Hazen-Williams), D = diameter (m)

    Higher K means more resistance (harder to push flow through).
    """
    if diameter <= 0 or roughness <= 0:
        return 0.0
    # Convert diameter from mm to m
    d_m = diameter / 1000.0
    k = 10.67 * length / (pow(roughness, 1.852) * pow(d_m, 4.87))
    return k


def _load_customer_junctions(obs_map_path: Path) -> set:
    """Load customer junction IDs from customer_junctions.json."""
    customer_path = obs_map_path.parent / "customer_junctions.json"
    if not customer_path.exists():
        return set()
    try:
        data = json.loads(customer_path.read_text(encoding="utf-8"))
        return set(data.get("junction_ids", []))
    except Exception:
        return set()


def _repo_rel(p: Path) -> str:
    # an absolute path would bake this machine's folder name into the tracked spec
    p = p.resolve()
    return p.relative_to(_REPO_ROOT).as_posix() if p.is_relative_to(_REPO_ROOT) else str(p)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export graph_spec.json aligned to observation_map junction_ids."
    )
    parser.add_argument("--inp", required=True, help="Path to INP.")
    parser.add_argument(
        "--obs-map",
        required=True,
        help="Path to observation_map.json (for junction_ids order).",
    )
    parser.add_argument(
        "--out", default="data/networks/morganfield/specs/graph_spec.json", help="Output graph_spec.json."
    )
    args = parser.parse_args(argv)

    inp_path = Path(args.inp)
    obs_path = Path(args.obs_map)
    out_path = Path(args.out)

    # Network pin: reject foreign INPs and foreign data/networks/ outputs.
    from scripts.common import network_name_from_inp, _guard_network_path
    network_name_from_inp(inp_path)
    _guard_network_path(out_path, "--out")

    if not inp_path.exists():
        raise FileNotFoundError(f"INP not found: {inp_path}")
    if not obs_path.exists():
        raise FileNotFoundError(f"observation_map not found: {obs_path}")

    obs_map = json.loads(obs_path.read_text(encoding="utf-8"))
    junction_ids: List[str] = list(obs_map.get("id_lists", {}).get("junction_ids", []))
    if not junction_ids:
        raise RuntimeError("observation_map.json missing id_lists.junction_ids")

    node_index = {jid: i for i, jid in enumerate(junction_ids)}

    # Extract junction properties (elevation, base_demand) from INP
    junction_data = _extract_junction_data(inp_path)

    edge_senders: List[int] = []
    edge_receivers: List[int] = []
    edge_type: List[int] = []
    edge_ids: List[str] = []
    edge_attr: List[List[float]] = []

    for kind, section in enumerate(("PIPES", "PUMPS", "VALVES")):
        _add_edges_from_section(inp_path, section, node_index, edge_senders, edge_receivers,
                                edge_type, edge_ids, edge_attr, kind=kind)

    if not edge_senders:
        raise RuntimeError("No edges exported. Check node IDs / sections / subnet content.")

    # Compute node degree (bidirectional edges are already counted twice, so count senders only)
    deg = Counter(edge_senders)
    node_degree = [deg[i] for i in range(len(junction_ids))]

    # Build adjacency list for distance computation
    adj = _build_adjacency_list(len(junction_ids), edge_senders, edge_receivers)

    # Find tank-connected, pump-outlet, and valve-outlet junctions
    tank_connected = _extract_tank_connections(inp_path, node_index)
    pump_outlets = _outlet_junctions(inp_path, "PUMPS", node_index)
    valve_outlets = _outlet_junctions(inp_path, "VALVES", node_index)

    # Compute distances to nearest tank, pump, and valve
    dist_to_tank = _bfs_distances(adj, tank_connected)
    dist_to_pump = _bfs_distances(adj, pump_outlets)
    dist_to_valve = _bfs_distances(adj, valve_outlets)

    # Load customer junctions (nodes with per-junction pressure constraints)
    customer_junctions = _load_customer_junctions(obs_path)
    n_customers = sum(1 for jid in junction_ids if jid in customer_junctions)

    # Build node_attr: [elevation, base_demand, degree, dist_to_tank, dist_to_pump, is_customer]
    # Normalize all features for neural network input
    elevations = [junction_data.get(jid, {}).get("elevation", 0.0) for jid in junction_ids]
    base_demands = [junction_data.get(jid, {}).get("base_demand", 0.0) for jid in junction_ids]

    elev_min, elev_max = min(elevations), max(elevations)
    demand_min, demand_max = min(base_demands), max(base_demands)
    degree_max = max(node_degree) if node_degree else 1
    dist_tank_max = max(dist_to_tank) if dist_to_tank else 1
    dist_pump_max = max(dist_to_pump) if dist_to_pump else 1
    dist_valve_max = max(dist_to_valve) if dist_to_valve else 1

    # Normalized node attributes
    node_attr: List[List[float]] = []
    for i, jid in enumerate(junction_ids):
        elev = elevations[i]
        demand = base_demands[i]
        deg = node_degree[i]
        d_tank = dist_to_tank[i]
        d_pump = dist_to_pump[i]
        d_valve = dist_to_valve[i]
        is_cust = 1.0 if jid in customer_junctions else 0.0

        # Normalize to [0, 1] range
        elev_norm = (elev - elev_min) / (elev_max - elev_min + 1e-8)
        demand_norm = (demand - demand_min) / (demand_max - demand_min + 1e-8)
        degree_norm = deg / (degree_max + 1e-8)
        # Invert distance so closer = higher value (more important)
        dist_tank_norm = 1.0 - (d_tank / (dist_tank_max + 1e-8))
        dist_pump_norm = 1.0 - (d_pump / (dist_pump_max + 1e-8))
        dist_valve_norm = 1.0 - (d_valve / (dist_valve_max + 1e-8))

        node_attr.append([
            round(elev_norm, 6),
            round(demand_norm, 6),
            round(degree_norm, 6),
            round(dist_tank_norm, 6),
            round(dist_pump_norm, 6),
            round(dist_valve_norm, 6),
            is_cust,
        ])

    # Build extended edge_attr with computed features
    # [length, diameter, roughness, is_pipe, is_pump, is_valve, head_loss_coef_norm, elev_diff_norm]
    edge_attr_extended: List[List[float]] = []

    # First pass: compute all head loss coefficients for normalization
    head_loss_coefs = [_compute_head_loss_coef(a[0], a[1], a[2]) for a in edge_attr]
    # Elevation difference: receiver - sender (positive = uphill, negative = downhill)
    elev_diffs = [elevations[r] - elevations[s] for s, r in zip(edge_senders, edge_receivers)]

    # Normalize head loss coefficient (log scale due to large range)
    import math
    hlc_log = [math.log1p(h) for h in head_loss_coefs]
    hlc_log_max = max(hlc_log) if hlc_log else 1.0

    # Normalize elevation difference to [-1, 1]
    elev_diff_absmax = max(abs(e) for e in elev_diffs) if elev_diffs else 1.0

    # Build extended edge attributes
    for i, attr in enumerate(edge_attr):
        etype = edge_type[i]
        is_pipe = 1.0 if etype == 0 else 0.0
        is_pump = 1.0 if etype == 1 else 0.0
        is_valve = 1.0 if etype == 2 else 0.0

        # Normalized head loss (0 = low resistance, 1 = high resistance)
        hlc_norm = math.log1p(head_loss_coefs[i]) / (hlc_log_max + 1e-8)

        # Normalized elevation difference (-1 = steep downhill, +1 = steep uphill)
        elev_diff_norm = elev_diffs[i] / (elev_diff_absmax + 1e-8)

        edge_attr_extended.append([
            attr[0],  # length (raw, for reference)
            attr[1],  # diameter (raw)
            attr[2],  # roughness (raw)
            is_pipe,
            is_pump,
            is_valve,
            round(hlc_norm, 6),
            round(elev_diff_norm, 6),
        ])

    # Build critical_node_mask: junctions adjacent to tanks, pumps, or valves
    critical_indices = set(tank_connected) | set(pump_outlets) | set(valve_outlets)
    # Also include upstream endpoints of pump/valve edges (not just outlets)
    for i, etype in enumerate(edge_type):
        if etype in (1, 2):  # pump or valve
            critical_indices.add(edge_senders[i])
            critical_indices.add(edge_receivers[i])
    critical_mask = [bool(i in critical_indices) for i in range(len(junction_ids))]

    spec: Dict[str, Any] = {
        "version": 6,  # schema 6 carries critical_mask
        "nodes": {
            "node_ids": junction_ids,
            "n_nodes": int(len(junction_ids)),
            "ordering": obs_map.get("id_lists", {}).get("ordering", "inp_order"),
            "critical_mask": critical_mask,
            "node_attr_names": [
                "elevation_norm",
                "base_demand_norm",
                "degree_norm",
                "proximity_to_tank",  # 1 = adjacent to tank, 0 = far from tank
                "proximity_to_pump",  # 1 = at pump outlet, 0 = far from pump
                "proximity_to_valve",  # 1 = at valve outlet, 0 = far from valve
                "is_customer",  # 1 = has per-junction pressure constraint, 0 = not critical
            ],
            "node_attr": node_attr,
            "node_attr_raw": {
                "elevation": elevations,
                "base_demand": base_demands,
                "degree": node_degree,
                "dist_to_tank": dist_to_tank,
                "dist_to_pump": dist_to_pump,
                "dist_to_valve": dist_to_valve,
                "elevation_range": [elev_min, elev_max],
                "base_demand_range": [demand_min, demand_max],
                "dist_to_tank_max": dist_tank_max,
                "dist_to_pump_max": dist_pump_max,
                "dist_to_valve_max": dist_valve_max,
                "tank_connected_junctions": [junction_ids[i] for i in tank_connected],
                "pump_outlet_junctions": [junction_ids[i] for i in pump_outlets],
                "valve_outlet_junctions": [junction_ids[i] for i in valve_outlets],
                "n_customer_junctions": n_customers,
            },
        },
        "edges": {
            "n_edges": int(len(edge_senders)),
            "senders": edge_senders,
            "receivers": edge_receivers,
            "edge_type": edge_type,
            "edge_ids": edge_ids,
            "edge_attr_names": [
                "length",
                "diameter",
                "roughness",
                "is_pipe",
                "is_pump",
                "is_valve",
                "head_loss_coef_norm",  # 0 = low resistance, 1 = high resistance
                "elev_diff_norm",  # -1 = steep downhill, +1 = steep uphill
            ],
            "edge_attr": edge_attr_extended,
            "edge_type_map": {"pipe": 0, "pump": 1, "valve": 2},
            "bidirectional": True,
        },
        "node_id_to_index": {jid: int(idx) for jid, idx in node_index.items()},
        "source": {"inp": _repo_rel(inp_path), "obs_map": _repo_rel(obs_path)},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")
    print(f"OK: wrote {out_path} nodes={len(junction_ids)} edges={len(edge_senders)}")
    print(f"    node_attr (7 features):")
    print(f"      - elevation_norm, base_demand_norm, degree_norm")
    print(f"      - proximity_to_tank, proximity_to_pump, proximity_to_valve, is_customer")
    print(f"    edge_attr (8 features):")
    print(f"      - length, diameter, roughness")
    print(f"      - is_pipe, is_pump, is_valve")
    print(f"      - head_loss_coef_norm, elev_diff_norm")
    print(f"    elevation range: [{elev_min:.2f}, {elev_max:.2f}] m")
    print(f"    base_demand range: [{demand_min:.2f}, {demand_max:.2f}] L/s")
    print(f"    tank-connected junctions: {len(tank_connected)} ({', '.join(junction_ids[i] for i in tank_connected[:5])}{'...' if len(tank_connected) > 5 else ''})")
    print(f"    pump outlet junctions: {len(pump_outlets)} ({', '.join(junction_ids[i] for i in pump_outlets[:5])}{'...' if len(pump_outlets) > 5 else ''})")
    print(f"    valve outlet junctions: {len(valve_outlets)} ({', '.join(junction_ids[i] for i in valve_outlets[:5])}{'...' if len(valve_outlets) > 5 else ''})")
    print(f"    max distance to tank: {dist_tank_max} hops")
    print(f"    max distance to pump: {dist_pump_max} hops")
    print(f"    max distance to valve: {dist_valve_max} hops")
    print(f"    customer junctions: {n_customers} / {len(junction_ids)} ({100*n_customers/len(junction_ids):.1f}%)")
    print(
        f"    critical nodes: {sum(critical_mask)} / {len(junction_ids)} "
        f"(tank-adj={len(tank_connected)}, pump-adj={len(set(pump_outlets) | {edge_senders[i] for i, et in enumerate(edge_type) if et == 1} | {edge_receivers[i] for i, et in enumerate(edge_type) if et == 1})}, "
        f"valve-adj={len(set(valve_outlets) | {edge_senders[i] for i, et in enumerate(edge_type) if et == 2} | {edge_receivers[i] for i, et in enumerate(edge_type) if et == 2})})"
    )


def _add_edges_from_section(
    inp_path: Path,
    section: str,
    node_index: Dict[str, int],
    senders: List[int],
    receivers: List[int],
    edge_type: List[int],
    edge_ids: List[str],
    edge_attr: List[List[float]],
    *,
    kind: int,
) -> None:
    for parts in read_section_rows(inp_path, section):
        if len(parts) < 3:
            continue

        lid = str(parts[0])
        n1 = str(parts[1])
        n2 = str(parts[2])

        i1 = node_index.get(n1)
        i2 = node_index.get(n2)
        if i1 is None or i2 is None:
            continue

        length = 0.0
        diameter = 0.0
        roughness = 0.0

        if section.upper() == "PIPES":
            if len(parts) > 3:
                length = _float_or(parts[3], 0.0)
            if len(parts) > 4:
                diameter = _float_or(parts[4], 0.0)
            if len(parts) > 5:
                roughness = _float_or(parts[5], 0.0)
        elif section.upper() == "VALVES":
            if len(parts) > 3:
                diameter = _float_or(parts[3], 0.0)

        # Every edge is stored in both directions: forward, then reverse.
        for s, r in ((i1, i2), (i2, i1)):
            senders.append(s)
            receivers.append(r)
            edge_type.append(kind)
            edge_ids.append(lid)
            edge_attr.append([length, diameter, roughness])


def _float_or(raw: str, default: float) -> float:
    try:
        val = float(raw)
    except Exception:
        return float(default)
    if val != val:
        return float(default)
    return float(val)


if __name__ == "__main__":
    main()
