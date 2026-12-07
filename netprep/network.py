"""Network data structures for coupled-learning WDN experiments.

This module turns an EPANET ``.inp`` file (parsed via WNTR) into a flat,
array-based representation that is convenient for a JAX hydraulic solver and
the coupled-learning rules:

    * an incidence matrix ``A`` (N x M),
    * per-edge Hazen-Williams resistances ``R_j`` (so that
      ``Delta h_j = R_j * |Q_j|^(n-1) * Q_j`` with ``n = 1.852``),
    * node elevations, base demands and the diurnal demand pattern,
    * a source mask + source heads for fixed-head boundary nodes: reservoirs,
      and tanks frozen at their initial water surface (the static-snapshot
      convention; tank level dynamics are out of scope until the temporal phase).

All quantities are SI: lengths/heads in metres, flows in m^3/s. WNTR performs
the unit conversion from the ``.inp`` (Jilin is LPS / mm, the Kentucky systems
are GPM / inches) on read, so we read SI values straight off the WNTR objects.

The ``Network`` object is intentionally *passive*: it carries topology and
fixed pipe properties only. Node classification (source / target / hidden) and
actuator placement (TCVs / pumps / tanks) are layered on top by the experiment
code, mirroring the framework in
``../salhab_tunable/coupled_learning_wdn_framework.md``.
"""

from __future__ import annotations

import math
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Hazen-Williams head-loss exponent:  Delta h = R |Q|^(n-1) Q
HW_N: float = 1.852

# Stripping a pre-existing actuator (pump OR valve) from the passive initial state
# never deletes a demand node. How the link is removed depends on its geometry:
#   * COLLOCATED endpoints — the usual case: a pump/valve sits between two flange
#     nodes at the SAME coordinates (e.g. I-Pump-2 / O-Pump-2). The open actuator
#     is then a zero-length connector, so its two flange nodes are CONTRACTED into a
#     single junction (a 1 m stub would be an arbitrary fiction; an exact 0 m pipe
#     is a zero-resistance short that the GGA solver cannot invert).
#   * SEPARATED endpoints: the actuator is BRIDGED as an open pipe edge of length =
#     the inter-node distance, carrying the inflow main's DIAMETER / ROUGHNESS /
#     MINOR LOSS (``_inflow_pipe_props``) so it is hydraulically consistent with the
#     pipe it sits on.
# Either way the zones the actuator separated stay connected and the resulting
# over/under-pressure is the honest actuator-free baseline placement learning acts on.

# Endpoints closer than this (metres) are treated as the same point (contracted).
COLLOCATION_TOL_M: float = 0.5
# Fallbacks for the inflow-main lookup, used only for the rare separated actuator
# with no incident pipe at either end.
OPEN_BRIDGE_FALLBACK_C: float = 130.0
OPEN_BRIDGE_FALLBACK_DIAMETER_M: float = 0.610
# EPANET flow-unit systems that imply US-customary coordinates (feet); every other
# system is treated as SI (metres). Used to convert node coordinates to a length.
_US_FLOW_UNITS = frozenset({"CFS", "GPM", "MGD", "IMGD", "AFD"})

# Repo-bundled benchmark networks, addressable by the WaterBenchmarkHub-style id.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_INP_DIR = _REPO_ROOT / "data" / "inp"

# The network this package ships, keyed by the LOCAL name used throughout
# this repo. ``tunable_id`` is the salhab_tunable / WaterBenchmarkHub id --
# the synthetic-demand realization is keyed to THAT string (zlib.crc32), never to
# the local name, so the demand reproduces the salhab_tunable corpus exactly.
# Provenance: salhab_netmatch spatial de-anonymisation of the WDSRD (Jolly,
# Lothes, Bryson & Ormsbee 2014) models, recorded in
# salhab_tunable/data/networks/kentucky/towns.json.
NETWORKS = {
    "morganfield": {
        "tunable_id": "Network-KY3", "wdsrd": "ky3",
        "town": "Morganfield", "county": "Union",
        "system": "MORGANFIELD WATER WORKS", "pwsid": "KY1130293",
    },
}

# name -> raw .inp path, accepting the local name, the tunable id, or the WDSRD id.
_BUNDLED_INP = {n: _INP_DIR / f"{n}.inp" for n in NETWORKS}
_BUNDLED_INP.update({m["tunable_id"]: _INP_DIR / f"{n}.inp" for n, m in NETWORKS.items()})
_BUNDLED_INP.update({m["wdsrd"]: _INP_DIR / f"{n}.inp" for n, m in NETWORKS.items()})


def tunable_id(name: str) -> str:
    """salhab_tunable network id for a local network name (identity if already an id).

    The synthetic demand realization is keyed to this string, so passing the local
    name (``morganfield``) instead would silently produce a DIFFERENT realization.
    """
    if name in NETWORKS:
        return NETWORKS[name]["tunable_id"]
    if name in {m["tunable_id"] for m in NETWORKS.values()}:
        return name
    raise KeyError(f"unknown network {name!r}; known: {sorted(NETWORKS)}")


def inp_path(name: str) -> Path:
    """Source ``.inp`` path of a bundled network (KeyError if unknown)."""
    return _BUNDLED_INP[name]


def hazen_williams_resistance(length_m, diameter_m, roughness_c):
    """SI Hazen-Williams resistance R such that Delta h [m] = R |Q|^0.852 Q, Q in m^3/s.

    R = 10.67 * L / (C^1.852 * D^4.87)
    """
    length_m = np.asarray(length_m, dtype=float)
    diameter_m = np.asarray(diameter_m, dtype=float)
    roughness_c = np.asarray(roughness_c, dtype=float)
    return 10.67 * length_m / (roughness_c**1.852 * diameter_m**4.87)


def _inflow_pipe_props(wn, link):
    """``(diameter, roughness_C, minor_loss)`` of the main that flows INTO an
    actuator: the largest-bore pipe incident to its inflow (start / suction) node,
    falling back to its outflow node and then to neutral defaults. A stripped
    pump/valve is bridged with these so the open edge that replaces it is
    hydraulically consistent with the pipe it sits on."""
    for node in (link.start_node_name, link.end_node_name):
        pipes = [wn.get_link(ln) for ln in wn.get_links_for_node(node)]
        pipes = [p for p in pipes if p.link_type == "Pipe"]
        if pipes:
            p = max(pipes, key=lambda q: float(q.diameter))
            return float(p.diameter), float(p.roughness), float(p.minor_loss)
    return OPEN_BRIDGE_FALLBACK_DIAMETER_M, OPEN_BRIDGE_FALLBACK_C, 0.0


def _coord_to_metres(wn) -> float:
    """Factor converting this model's coordinate units to metres (US ``.inp`` files
    place coordinates in feet; SI files already in metres)."""
    units = str(getattr(wn.options.hydraulic, "inpfile_units", "") or "").upper()
    return 0.3048 if units in _US_FLOW_UNITS else 1.0


def _classify_actuators(wn):
    """Split pre-existing actuators (valves then pumps) by endpoint geometry:

      merges  : ``[(link_id, a, b)]`` whose endpoints are collocated (same point) —
                contract the two flange nodes into one.
      bridges : ``[(link_id, a, b, length_m)]`` whose endpoints are genuinely apart —
                bridge as an open pipe of that inter-node distance.
    """
    f = _coord_to_metres(wn)
    merges, bridges = [], []
    for lid in list(wn.valve_name_list) + list(wn.pump_name_list):
        l = wn.get_link(lid)
        a, b = l.start_node_name, l.end_node_name
        ca, cb = wn.get_node(a).coordinates, wn.get_node(b).coordinates
        dist_m = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) * f
        if dist_m < COLLOCATION_TOL_M:
            merges.append((lid, a, b))
        else:
            bridges.append((lid, a, b, dist_m))
    return merges, bridges


def _survivor_map(node_names, merge_pairs):
    """Union-find over collocated endpoint pairs. Returns a dict mapping every node
    name to its group's survivor — the lexicographically smallest member — so the
    array view (``from_wn``) and the EPANET model (``passive_model``) agree on which
    contracted node survives, independent of processing order."""
    parent = {n: n for n in node_names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in merge_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)   # keep the smaller name as the root
    return {n: find(n) for n in node_names}


def _absorb_node(wn, victim: str, survivor: str) -> None:
    """Contract ``victim`` into the collocated ``survivor``: move every link on
    ``victim`` onto ``survivor`` (only pipes remain — actuators are stripped first),
    carry any demand across, then delete ``victim``. A link that would become a
    self-loop (a pipe parallel to the contracted actuator) is dropped."""
    for lname in list(wn.get_links_for_node(victim)):
        if lname not in wn.link_name_list:
            continue
        link = wn.get_link(lname)
        u = survivor if link.start_node_name == victim else link.start_node_name
        v = survivor if link.end_node_name == victim else link.end_node_name
        props = dict(length=float(link.length), diameter=float(link.diameter),
                     roughness=float(link.roughness), minor_loss=float(link.minor_loss),
                     initial_status=str(link.initial_status).upper(),
                     check_valve=bool(getattr(link, "check_valve", False)))
        wn.remove_link(lname)
        if u != v:
            wn.add_pipe(lname, u, v, **props)
    base = float(getattr(wn.get_node(victim), "base_demand", 0.0) or 0.0)
    wn.remove_node(victim)
    if base and survivor in wn.junction_name_list:   # flanges carry none, but stay safe
        wn.get_node(survivor).add_demand(base=base, pattern_name=None)


@dataclass(frozen=True)
class Network:
    """Immutable, array-based view of a water distribution network.

    Node and edge orderings are fixed at construction time and used as the
    canonical index space for every array below.
    """

    name: str
    node_ids: tuple[str, ...]          # length N
    edge_ids: tuple[str, ...]          # length M

    incidence: np.ndarray              # (N, M): +1 at upstream node, -1 at downstream node
    edge_nodes: np.ndarray             # (M, 2) int: (upstream_idx, downstream_idx)

    elevation: np.ndarray              # (N,) m
    base_demand: np.ndarray            # (N,) m^3/s (withdrawal; 0 at non-junctions)
    source_mask: np.ndarray            # (N,) bool: fixed-head nodes (reservoirs + tanks)
    source_head: np.ndarray            # (N,) m: fixed head where source_mask else NaN

    length: np.ndarray                 # (M,) m
    diameter: np.ndarray               # (M,) m
    roughness: np.ndarray              # (M,) Hazen-Williams C
    resistance: np.ndarray             # (M,) Hazen-Williams R_j

    pattern: np.ndarray                # (S,) hourly demand multipliers
    demand_multiplier: float           # global demand multiplier

    coordinates: np.ndarray            # (N, 2) node x,y (NaN if absent)

    # Pre-existing SEPARATED actuator links converted to OPEN pipe edges — each
    # bridged as a segment of its inter-node distance carrying its inflow main's
    # bore/roughness (see ``_inflow_pipe_props``), appended AFTER the pipes (valves,
    # then pumps) so the canonical pipe edge indices are unchanged.
    open_valve_edges: tuple[str, ...] = ()
    open_pump_edges: tuple[str, ...] = ()

    # Pre-existing COLLOCATED actuator links that were contracted away (their two
    # same-point flange nodes merged into one junction) — recorded for accounting.
    merged_actuators: tuple[str, ...] = ()

    # ----- convenience -------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_edges(self) -> int:
        return len(self.edge_ids)


def _remove_rawwater_intakes(wn, floor: float = 14.0, booster_cap: float = 60.0):
    """Remove raw-water treatment-plant intakes before the actuators are stripped.

    A treatment-plant high-lift pump raises raw water from a low-head intake (a river
    or lake reservoir) to the distribution grade. Once every pump is stripped for the
    passive baseline, that intake reservoir is left feeding only its raw-water suction
    flanges, which sit far below the customer service floor and cannot be raised there
    by any in-cap booster. On the graph with all pumps removed, a fixed-head reservoir
    whose connected component holds no other source and whose every junction sits more
    than ``booster_cap`` above the reservoir head (so the reservoir cannot lift a single
    node in the component to ``floor`` even at full booster capability) is such an
    intake. It is removed together with its zero-demand suction train and the high-lift
    pump(s) bridging the component to the rest of the network, leaving the pump's
    discharge flange to be served by the distribution's own elevated storage, the
    treated-water boundary the other plant models already encode. The criterion is
    name-free and order-free, and a no-op for a network without such an intake (Jilin
    and 22 of the 24 Kentucky systems). ``floor``/``booster_cap`` mirror the corpus
    objective floor p_min and pump cap g_max. Mutates ``wn`` in place.
    """
    sources = set(wn.reservoir_name_list) | set(wn.tank_name_list)
    adj: dict[str, set[str]] = {nid: set() for nid in wn.node_name_list}
    for lid in wn.link_name_list:
        link = wn.get_link(lid)
        if link.link_type == "Pump":
            continue                              # the pumps-removed connectivity
        u, v = link.start_node_name, link.end_node_name
        adj[u].add(v)
        adj[v].add(u)

    def component(start):
        comp, stk = set(), [start]
        while stk:
            x = stk.pop()
            if x in comp:
                continue
            comp.add(x)
            stk.extend(adj[x] - comp)
        return comp

    intake_nodes: set[str] = set()
    intake_pumps: set[str] = set()
    processed: set[str] = set()
    for sid in list(wn.reservoir_name_list):
        if sid in processed:
            continue
        comp = component(sid)
        processed |= comp
        if comp & sources != {sid}:               # (i) the SOLE source in its component
            continue
        junctions = [j for j in comp if j in wn.junction_name_list]
        if not junctions:                         # guard: a bare source has no intake train
            continue
        head = float(wn.get_node(sid).base_head)
        if not all(float(wn.get_node(j).elevation) + floor > head + booster_cap
                   for j in junctions):           # (ii) un-servable in-cap at every node
            continue
        intake_nodes |= comp
        for lid in list(wn.pump_name_list):
            ends = {wn.get_link(lid).start_node_name, wn.get_link(lid).end_node_name}
            if ends & comp and not ends <= comp:  # the high-lift pump, bridging out
                intake_pumps.add(lid)

    if not intake_nodes:
        wn.rawwater_intake_removed = {"nodes": [], "pumps": [], "base_demand_m3s": 0.0}
        return wn.rawwater_intake_removed

    dropped = sum(float(wn.get_node(n).base_demand or 0.0)
                  for n in intake_nodes if n in wn.junction_name_list)
    for lid in intake_pumps:
        if lid in wn.link_name_list:
            wn.remove_link(lid)
    for nid in intake_nodes:
        for lid in list(wn.get_links_for_node(nid)):
            if lid in wn.link_name_list:
                wn.remove_link(lid)
        if nid in wn.node_name_list:
            wn.remove_node(nid)

    wn.rawwater_intake_removed = {
        "nodes": sorted(intake_nodes), "pumps": sorted(intake_pumps),
        "base_demand_m3s": dropped,
    }
    print(f"[passive] raw-water intake removed: {len(intake_nodes)} node(s) "
          f"[{', '.join(sorted(intake_nodes))}] + {len(intake_pumps)} high-lift pump(s) "
          f"[{', '.join(sorted(intake_pumps))}], {dropped * 1000:.3f} L/s base demand "
          f"(non-customer pre-treatment infrastructure below the {floor:g} m floor)")
    return wn.rawwater_intake_removed


def from_wn(wn, name: str) -> Network:
    """Build a :class:`Network` from an already-loaded ``wntr`` model.

    Pre-existing actuators are removed from the passive topology (see the module
    header): collocated-flange pumps/valves are CONTRACTED — their two same-point
    nodes become one junction — and separated ones are BRIDGED as open pipe edges.
    A raw-water plant intake, if any, is removed first (:func:`_remove_rawwater_intakes`).
    """
    _remove_rawwater_intakes(wn)
    merges, bridges = _classify_actuators(wn)
    survivor = _survivor_map(wn.node_name_list, [(a, b) for (_lid, a, b) in merges])

    def idx(nid):
        return node_index[survivor[nid]]

    # Canonical node ordering AFTER contraction: junctions, then tanks, then
    # reservoirs; each collocated group keeps one survivor node. No source or demand
    # junction is ever a flange (verified across the corpus), so demands simply sum
    # (the flanges contribute 0) and sources/elevations are unaffected.
    node_ids, seen = [], set()
    for nid in list(wn.junction_name_list) + list(wn.tank_name_list) + list(wn.reservoir_name_list):
        s = survivor[nid]
        if s not in seen:
            seen.add(s)
            node_ids.append(s)
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    n = len(node_ids)

    elevation = np.zeros(n)
    base_demand = np.zeros(n)
    source_mask = np.zeros(n, dtype=bool)
    source_head = np.full(n, np.nan)

    for jid in wn.junction_name_list:
        j = wn.get_node(jid)
        i = idx(jid)
        elevation[i] = float(j.elevation)          # collocated flanges share elevation
        # First demand category's base value (m^3/s in SI), summed over a contracted
        # group (at most one member carries demand).
        base_demand[i] += float(j.base_demand if j.base_demand is not None else 0.0)

    for tid in wn.tank_name_list:
        t = wn.get_node(tid)
        i = idx(tid)
        # Static-snapshot convention: a tank is a fixed-head boundary at its
        # initial water surface (bottom elevation + initial level). Level
        # dynamics across EPS steps are out of scope until the temporal phase.
        source_mask[i] = True
        source_head[i] = float(t.elevation) + float(t.init_level)
        elevation[i] = source_head[i]   # same convention as reservoirs: p = 0 at sources

    for rid in wn.reservoir_name_list:
        r = wn.get_node(rid)
        i = idx(rid)
        source_mask[i] = True
        source_head[i] = float(r.base_head)
        elevation[i] = float(r.base_head)

    # Edges: pipes first (canonical .inp order — pipe indices stay stable), then the
    # SEPARATED actuators bridged as open pipes (valves before pumps), each a segment
    # of its inter-node distance carrying its INFLOW main's bore + roughness
    # (``_inflow_pipe_props``). Collocated actuators are contracted, not edges. A pipe
    # whose endpoints both fall in one contracted group becomes a self-loop and is
    # dropped. Check-valve pipes enter as ordinary bidirectional pipes.
    valve_set = set(wn.valve_name_list)
    edge_ids = []
    rows = []  # (u, v, length, diameter, roughness)
    for pid in wn.pipe_name_list:
        p = wn.get_link(pid)
        u, v = idx(p.start_node_name), idx(p.end_node_name)
        if u == v:
            continue   # pipe parallel to a contracted actuator -> self-loop, dropped
        edge_ids.append(pid)
        rows.append((u, v, float(p.length), float(p.diameter), float(p.roughness)))

    valve_bridges = [(lid, a, b, L) for (lid, a, b, L) in bridges if lid in valve_set]
    pump_bridges = [(lid, a, b, L) for (lid, a, b, L) in bridges if lid not in valve_set]
    for (lid, a, b, length_m) in valve_bridges + pump_bridges:
        u, v = idx(a), idx(b)
        d, c, _ = _inflow_pipe_props(wn, wn.get_link(lid))
        edge_ids.append(lid)
        rows.append((u, v, length_m, d, c))

    m = len(edge_ids)
    incidence = np.zeros((n, m))
    edge_nodes = np.zeros((m, 2), dtype=int)
    length = np.zeros(m)
    diameter = np.zeros(m)
    roughness = np.zeros(m)
    for k, (u, v, L, D, C) in enumerate(rows):
        incidence[u, k] = +1.0
        incidence[v, k] = -1.0
        edge_nodes[k] = (u, v)
        length[k] = L
        diameter[k] = D
        roughness[k] = C

    resistance = hazen_williams_resistance(length, diameter, roughness)

    # Node coordinates (for spatial correlation / plotting); NaN where absent.
    coordinates = np.full((n, 2), np.nan)
    for nid in wn.node_name_list:
        c = wn.get_node(nid).coordinates
        if c is not None:
            coordinates[idx(nid)] = c

    # Demand pattern + global multiplier.
    pat_name = wn.options.hydraulic.pattern  # default pattern id
    if pat_name is not None and pat_name in wn.pattern_name_list:
        pattern = np.asarray(wn.get_pattern(pat_name).multipliers, dtype=float)
    elif wn.pattern_name_list:
        pattern = np.asarray(wn.get_pattern(wn.pattern_name_list[0]).multipliers, dtype=float)
    else:
        pattern = np.ones(1)
    demand_multiplier = float(wn.options.hydraulic.demand_multiplier or 1.0)

    return Network(
        name=name,
        node_ids=tuple(node_ids),
        edge_ids=tuple(edge_ids),
        incidence=incidence,
        edge_nodes=edge_nodes,
        elevation=elevation,
        base_demand=base_demand,
        source_mask=source_mask,
        source_head=source_head,
        length=length,
        diameter=diameter,
        roughness=roughness,
        resistance=resistance,
        pattern=pattern,
        demand_multiplier=demand_multiplier,
        coordinates=coordinates,
        open_valve_edges=tuple(lid for (lid, _a, _b, _L) in valve_bridges),
        open_pump_edges=tuple(lid for (lid, _a, _b, _L) in pump_bridges),
        merged_actuators=tuple(lid for (lid, _a, _b) in merges),
    )


def _read_wn(inp_path):
    """WNTR model from a ``.inp``, with the cosmetic ``Not all curves were used`` parser
    warning suppressed. It fires for a source file that carries an untyped or orphan
    ``[CURVES]`` entry, but the flat :class:`Network` never reads curves (edge resistance is
    Hazen-Williams; the framework's pump is a constant-gain surrogate) and ``passive_model``
    strips the pumps anyway, so the curves are inert. Suppressing keeps the corpus load quiet."""
    import warnings
    import wntr  # imported lazily so the package import stays light

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Not all curves were used")
        return wntr.network.WaterNetworkModel(str(inp_path))


def from_inp(inp_path: str | Path, name: str | None = None) -> Network:
    """Load a :class:`Network` from an EPANET ``.inp`` file via WNTR."""
    inp_path = Path(inp_path)
    wn = _read_wn(inp_path)
    return from_wn(wn, name or inp_path.stem)


def passive_model(inp_or_wn, *, keep_tanks: bool = False):
    """WNTR model of the framework's ACTUATOR-FREE initial state (in place).

    The framework's premise is that every network starts with no actuators at
    all (Jilin's natural state); actuators emerge from placement learning. This
    makes the EPANET model match the passive array view of :func:`from_wn`:

      * all controls are removed,
      * any raw-water treatment-plant intake is removed first
        (:func:`_remove_rawwater_intakes`) so the customer floor is not imposed on
        non-customer plant suction flanges left stranded by the pump stripping,
      * pre-existing ACTUATOR links (pumps AND valves) are stripped exactly as in
        ``from_wn``: a COLLOCATED-flange actuator is CONTRACTED (its two same-point
        nodes merge into one survivor junction), and a SEPARATED actuator is BRIDGED
        as an open pipe of its inter-node distance carrying the INFLOW main's
        diameter / roughness / minor loss. Stripping an actuator must not split a
        pressure zone OR delete a demand node — the merged-zone over/under-pressure
        is the honest actuator-free baseline. A booster zone fed only through a
        former pump simply shows its passive (under-)pressure; serving it properly
        is the placement task,
      * tanks become fixed-head reservoirs at their initial water surface,
        UNLESS ``keep_tanks=True`` (an addition in this repo -- see below)
        (bottom elevation + initial level — the same static-snapshot convention
        as ``from_wn``),
      * any component STILL left without a fixed head (e.g. a genuinely
        disconnected demand-free supply stub) is pruned; demand-carrying prunes
        are accounted on ``wn.passive_pruned_demand`` with a printed warning. With
        actuators bridged the graph stays connected, so this rarely fires.

    For Jilin this is a no-op. Accepts an ``.inp`` path or a WNTR model (the
    model is modified in place and returned).
    """
    import wntr  # imported lazily so the package import stays light

    wn = (inp_or_wn if isinstance(inp_or_wn, wntr.network.WaterNetworkModel)
          else _read_wn(inp_or_wn))

    for cname in list(wn.control_name_list):
        wn.remove_control(cname)

    # Remove any raw-water plant intake first, on the pumps-present graph, so the EPS
    # model matches the array view of ``from_wn`` (both call this before stripping).
    _remove_rawwater_intakes(wn)

    # Strip pre-existing actuators. Collocated-flange ones are CONTRACTED (their two
    # same-point nodes merge into one survivor junction); separated ones are BRIDGED
    # as an open pipe of their inter-node distance carrying the inflow main's
    # bore/roughness/minor loss. Read each bridge's props from the ORIGINAL pipes
    # first, then convert, so a just-converted neighbour can't perturb the lookup.
    merges, bridges = _classify_actuators(wn)
    bridge_specs = [(lid, a, b, length_m, *_inflow_pipe_props(wn, wn.get_link(lid)))
                    for (lid, a, b, length_m) in bridges]
    for lid, a, b, length_m, d, c, ml in bridge_specs:
        wn.remove_link(lid)
        wn.add_pipe(lid, a, b, length=length_m, diameter=d, roughness=c, minor_loss=ml)

    survivor = _survivor_map(wn.node_name_list, [(a, b) for (_lid, a, b) in merges])
    for (lid, _a, _b) in merges:
        if lid in wn.link_name_list:
            wn.remove_link(lid)               # drop the actuator before contracting
    for nid in list(wn.node_name_list):
        s = survivor[nid]
        if nid != s and nid in wn.node_name_list:
            _absorb_node(wn, nid, s)          # merge collocated flange into its survivor

    # Tanks -> fixed-head reservoirs at the initial water surface. WNTR has no
    # node-type conversion, so detach the (pipe) links, swap the node, re-attach.
    for tid in ([] if keep_tanks else list(wn.tank_name_list)):
        t = wn.get_node(tid)
        head = float(t.elevation) + float(t.init_level)
        coords = t.coordinates
        saved = []
        for lname in list(wn.get_links_for_node(tid)):
            link = wn.get_link(lname)
            if link.link_type != "Pipe":
                raise NotImplementedError(f"non-pipe link {lname!r} attached to tank {tid!r}")
            saved.append((lname, link.start_node_name, link.end_node_name,
                          link.length, link.diameter, link.roughness, link.minor_loss,
                          str(link.initial_status).upper(), bool(link.check_valve)))
            wn.remove_link(lname)
        wn.remove_node(tid)
        wn.add_reservoir(tid, base_head=head, coordinates=coords)
        for lname, u, v, length, diam, rough, mloss, status, cv in saved:
            wn.add_pipe(lname, u, v, length=length, diameter=diam, roughness=rough,
                        minor_loss=mloss, initial_status=status, check_valve=cv)

    # Prune every node WATER CANNOT REACH (EPANET rejects unconnected nodes, and
    # DDA blows up on starved-but-graph-connected zones): directed reachability
    # from the fixed heads, where pipes are bidirectional EXCEPT check-valve
    # pipes (start -> end only) and closed links are not traversable. With pumps
    # bridged (not removed) the graph stays connected, so this normally finds
    # everything; it still guards genuinely isolated stubs and zones whose only
    # connection is an outflow-only check valve.
    # Demand-free prunes are silent; demand-carrying zones are accounted loudly.
    fwd: dict[str, set[str]] = {nid: set() for nid in wn.node_name_list}
    for lname in wn.link_name_list:
        link = wn.get_link(lname)
        if str(link.initial_status) == "Closed":
            continue
        u, v = link.start_node_name, link.end_node_name
        fwd[u].add(v)
        if not bool(getattr(link, "check_valve", False)):
            fwd[v].add(u)
    reached: set[str] = set()
    stack = list(wn.reservoir_name_list) + list(wn.tank_name_list)
    while stack:
        nid = stack.pop()
        if nid in reached:
            continue
        reached.add(nid)
        stack.extend(fwd[nid] - reached)
    unreached = [nid for nid in wn.node_name_list if nid not in reached]

    pruned_nodes: list[str] = sorted(unreached)
    pruned_demand = sum(
        float(wn.get_node(nid).base_demand or 0.0)
        for nid in unreached if nid in wn.junction_name_list
    )
    # zone count (for the report): undirected components among the unreached
    pruned_zones = 0
    unseen = set(nid for nid in unreached
                 if float(getattr(wn.get_node(nid), "base_demand", 0.0) or 0.0) > 0.0)
    undirected = {nid: set() for nid in wn.node_name_list}
    for lname in wn.link_name_list:
        link = wn.get_link(lname)
        undirected[link.start_node_name].add(link.end_node_name)
        undirected[link.end_node_name].add(link.start_node_name)
    seen_z: set[str] = set()
    for nid in sorted(unseen):
        if nid in seen_z:
            continue
        pruned_zones += 1
        zstack = [nid]
        while zstack:
            x = zstack.pop()
            if x in seen_z or x in reached:
                continue
            seen_z.add(x)
            zstack.extend(undirected[x] - seen_z)

    for nid in unreached:
        for lname in list(wn.get_links_for_node(nid)):
            if lname in wn.link_name_list:
                wn.remove_link(lname)
    for nid in unreached:
        wn.remove_node(nid)

    wn.passive_pruned_demand = {
        "nodes": pruned_nodes, "zones": pruned_zones, "base_demand_m3s": pruned_demand,
    }
    if pruned_demand > 0:
        print(f"[passive] {pruned_zones} passively-unservable demand zone(s) pruned "
              f"({len(pruned_nodes)} nodes incl. demand-free stubs, "
              f"{pruned_demand * 1000:.2f} L/s base demand): isolated from every fixed "
              f"head (e.g. behind an outflow-only check valve) — serving them is the "
              f"placement task")
    return wn


def load(name: str = "Network-Jilin") -> Network:
    """Load a benchmark network by WaterBenchmarkHub-style id, or by ``.inp`` path.

    Bundled networks (:data:`NETWORKS`, raw ``.inp`` under ``data/inp/``) are
    resolved by local name, salhab_tunable id or WDSRD id; an explicit ``.inp``
    path also works.
    """
    if name in _BUNDLED_INP:
        path = _BUNDLED_INP[name]
        if not path.exists():
            raise FileNotFoundError(
                f"Bundled network {name!r} expected at {path} but it is missing."
            )
        # ALWAYS name the Network with the salhab_tunable id, never the local
        # name: the synthetic demand realization is keyed to this string via
        # zlib.crc32, so naming it "morganfield" would silently produce a
        # different realization from the salhab_tunable corpus.
        return from_inp(path, name=tunable_id(name))

    p = Path(name)
    if p.suffix.lower() == ".inp" and p.exists():
        return from_inp(p)

    raise KeyError(
        f"Unknown network {name!r}. Known bundled ids: {sorted(_BUNDLED_INP)}; "
        f"or pass a path to an existing .inp file."
    )


def reallocate_demand_by_length(net: "Network") -> "Network":
    """Spread the system demand over EVERY junction by connected pipe length (the
    standard pipe-length allocation), conserving the total. Source nodes stay at zero.

    Port of ``salhab_tunable/src/local_rule/data.py: reallocate_demand_by_length``,
    the ``demand.allocate_all_junctions: true`` setting that every bundled network's
    ``config_ky*.yaml`` enables. Real ``.inp`` models assign demand only to delivery
    junctions, leaving most internal junctions at zero base demand; this reallocates
    so every junction carries some demand, making the service floor a meaningful
    constraint at all of them. Topology is unchanged -- only ``base_demand``.
    """
    A = np.abs(np.asarray(net.incidence))                  # (n, m) unsigned incidence
    cl = (A @ np.asarray(net.length)) / 2.0                # connected pipe length per node
    junc = ~np.asarray(net.source_mask)
    total = float(np.asarray(net.base_demand).sum())
    new = np.zeros(net.n_nodes, dtype=float)
    new[junc] = total * cl[junc] / cl[junc].sum()
    return dataclasses.replace(net, base_demand=new)
