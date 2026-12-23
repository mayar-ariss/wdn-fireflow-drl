"""Continuous per-scenario severity, and the conveyance bound that reads it.

Tier is the day's fire-danger weather (``fire.chain.tiers``), not fire size, so
:func:`scenario_severity` reports a continuous severity beside it. The peak is
read from the per-step profile the env injects, with bursts summed step-wise,
not from the nominal ``metadata.peak_fire_demand_lps``.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

#: A fire draw at or below this is treated as no fire (L/s).
_EPS_LPS = 1e-9


def _as_dict(spec: Any) -> Dict[str, Any]:
    return spec if isinstance(spec, dict) else spec.to_dict()


def scenario_severity(spec: Any) -> Dict[str, Any]:
    """Continuous severity for one scenario, beside its ordinal tier.

    Returns ``tier``, ``peak_draw_lps`` (the max over steps of the summed
    per-step fire request across all bursts), ``nominal_peak_lps`` (the metadata
    plateau, for comparison), ``n_fire_sites``, ``fire_start_step``,
    ``fire_end_step`` and ``fire_active_steps``.

    ``fire_end_step`` is the last step the profile scripts, not the burst's
    ``t_end_step``, which is always the horizon.
    """
    d = _as_dict(spec)
    fire = d.get("fire") or {}
    meta = fire.get("metadata") or {}

    per_step: Dict[int, float] = {}
    junctions: set = set()
    for burst in (fire.get("bursts") or []):
        prof = burst.get("per_step_requested_lps") or {}
        for step, by_j in prof.items():
            if not isinstance(by_j, dict):
                continue
            tot = float(sum(float(v) for v in by_j.values()))
            per_step[int(step)] = per_step.get(int(step), 0.0) + tot
            junctions.update(k for k, v in by_j.items() if float(v) > _EPS_LPS)

    active = {s: v for s, v in per_step.items() if v > _EPS_LPS}
    dt_s = float(d["dt_minutes"]) * 60.0
    return {
        "dt_seconds": dt_s,
        "fire_volume_m3": round(sum(active.values()) * dt_s / 1000.0, 2),
        "tier": int(meta.get("tier", 0) or 0),
        "peak_draw_lps": round(max(per_step.values()), 4) if per_step else 0.0,
        "nominal_peak_lps": float(meta.get("peak_fire_demand_lps", 0.0) or 0.0),
        "n_fire_sites": len(junctions),
        "fire_start_step": min(active) if active else None,
        "fire_end_step": max(active) if active else None,
        "fire_active_steps": len(active),
    }


def supply_capacity(wn) -> Dict[str, Any]:
    """Upper bounds on what a WNTR model can supply, with no simulation.

    ``pumped`` junctions get reservoir water only through a HEAD-curve pump: at most
    ``pump_max_lps`` through the pumps that lead there, plus ``tank_usable_m3`` from the
    tanks among them, full at the start as in the env. Nothing bounds the other junctions.
    """
    import networkx as nx
    import wntr

    pumps = [wn.get_link(p) for p in wn.head_pump_name_list]
    # a pipe closed in the .inp stays closed: the env removes the controls that could open it
    closed = [p for p in wn.pipe_name_list if wn.get_link(p).initial_status == wntr.network.LinkStatus.Closed]
    cut = set(wn.head_pump_name_list) | set(closed)
    g = nx.Graph((link.start_node_name, link.end_node_name) for n, link in wn.links() if n not in cut)
    g.add_nodes_from(wn.node_name_list)
    fed = set().union(*(nx.node_connected_component(g, r) for r in wn.reservoir_name_list))

    # A pump passes most at the least lift: down to the lowest junction, from the highest source
    source = max((r.base_head * max(r.head_timeseries.pattern.multipliers if r.head_timeseries.pattern else [1.0])
                  for _n, r in wn.reservoirs()), default=0.0)
    lift = min(0.0, min(j.elevation for _n, j in wn.junctions()) - source)
    flow = sum(_max_flow(p.get_pump_curve().points, lift) for p in pumps
               if (p.start_node_name in fed) != (p.end_node_name in fed))
    tank_m3 = sum(t.get_volume(t.max_level) - t.get_volume(t.min_level)
                  for n, t in wn.tanks() if n not in fed)
    return {"pump_max_lps": round(flow * 1000.0, 3),
            "tank_usable_m3": round(float(tank_m3), 1),
            "pumped": [j for j in wn.junction_name_list if j not in fed]}


def _max_flow(points, lift: float) -> float:
    """Flow (m3/s) of a head curve at ``lift`` (m), at rated speed: its last segment
    extended, as EPANET does, which a curve that steepens stays under."""
    pts = sorted(points)
    if len(pts) == 1:       # EPANET's one-point curve ends at twice the flow
        pts = [pts[0], (2.0 * pts[0][0], 0.0)]
    (q0, h0), (q1, h1) = pts[-2:]
    if h1 <= lift:
        return q1
    return q1 + (h1 - lift) * (q1 - q0) / (h0 - h1) if h0 > h1 else math.inf


def conveyance_labels(specs: Iterable[Any], inp_path: str | Path,
                      margin: float = 1.0) -> Dict[str, Any]:
    """Label each scenario by whether the sources can pass what it asks for.

    ``conveyance_limited`` is ``supply_ratio < margin``: available over required volume
    from the first to the last fire step, over the junctions only pumps and tanks can
    supply (``supply_capacity``). Available is their tanks, full, plus the pumps' largest
    flow; required is the fire request plus the demand by its pattern, less every service
    the fire takes. Leaks are left out, and both can only make the bound looser.

    The label is a property of the system, not of any controller: valves cannot
    create water. A max-open posture cannot replace it, since opening PRVs can
    kill scenarios that holding survives. It is necessary for service but only a
    heuristic for survival (the env terminates on negative pressure, not unmet
    fire demand), so unlabelled does not mean winnable.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))
    cap = supply_capacity(wn)
    pumped = cap["pumped"]

    @lru_cache(maxsize=None)
    def demand_lps(dt_s: int, n_steps: int):        # [step, pumped junction]
        start = int(wn.options.time.pattern_start)      # WNTR leaves it out
        return wntr.metrics.expected_demand(wn, start, start + n_steps * dt_s, dt_s)[pumped].to_numpy() * 1000.0

    out: Dict[str, Any] = {}
    for spec in specs:
        sev = scenario_severity(spec)
        d = _as_dict(spec)
        fire = d.get("fire") or {}
        need_m3 = window_s = 0.0
        if sev["fire_active_steps"]:
            first, end = sev["fire_start_step"], sev["fire_end_step"] + 1
            keep = dict.fromkeys(pumped, 1.0)
            for lk in (fire.get("impacts") or {}).get("leaks", []):
                if lk["junction"] in keep:
                    keep[lk["junction"]] -= lk["n_services_lost"] / lk["n_services"]
            draw = sum(float(v) for b in fire["bursts"] for row in (b.get("per_step_requested_lps") or {}).values()
                       for j, v in row.items() if j in keep)
            base = demand_lps(int(sev["dt_seconds"]), int(d["horizon_steps"]))[first:end].sum(axis=0)
            need_m3 = (draw + float(base @ np.maximum(list(keep.values()), 0.0))) * sev["dt_seconds"] / 1000.0
            window_s = (end - first) * sev["dt_seconds"]
        have_m3 = cap["tank_usable_m3"] + cap["pump_max_lps"] * window_s / 1000.0
        ratio = have_m3 / need_m3 if need_m3 > 0 else math.inf
        out[str(d.get("scenario_id"))] = {**sev,
                                          "required_volume_m3": round(need_m3, 1),
                                          "available_volume_m3": round(have_m3, 1),
                                          "supply_ratio": round(ratio, 4),
                                          "conveyance_limited": bool(ratio < margin)}
    return {"capacity": cap, "margin": margin, "scenarios": out}
