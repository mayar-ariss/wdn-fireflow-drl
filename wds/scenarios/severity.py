"""Continuous per-scenario severity, and the conveyance bound that reads it.

Tier is the day's fire-danger weather (``fire.chain.tiers``), not fire size, so
:func:`scenario_severity` reports a continuous severity beside it. The peak is
read from the per-step profile the env injects, with bursts summed step-wise,
not from the nominal ``metadata.peak_fire_demand_lps``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable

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
    dt_s = float(d.get("dt_minutes", 5) or 5) * 60.0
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


def supply_capacity(inp_path: str | Path) -> Dict[str, float]:
    """Source-side supply of a design, in L/s, with no simulation.

    ``pump_runout_lps`` sums the last tabulated flow of every HEAD-curve pump,
    an upper bound on what the pumps can deliver. ``base_demand_lps`` is the
    summed junction base demand times ``[OPTIONS] DEMAND MULTIPLIER``.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))
    runout = 0.0
    n_pumps = 0
    for pn in wn.pump_name_list:
        p = wn.get_link(pn)
        if str(p.pump_type).upper() != "HEAD":
            continue
        pts = wn.get_curve(p.pump_curve_name).points
        if not pts:
            continue
        runout += max(float(q) for q, _h in pts) * 1000.0
        n_pumps += 1

    mult = float(getattr(wn.options.hydraulic, "demand_multiplier", 1.0) or 1.0)
    base = sum(float(j.base_demand or 0.0) for _n, j in wn.junctions()) * 1000.0 * mult

    tank_m3 = 0.0
    for _tn, t in wn.tanks():
        area = math.pi * (float(t.diameter) / 2.0) ** 2
        tank_m3 += area * max(0.0, float(t.init_level) - float(t.min_level))

    return {"pump_runout_lps": round(runout, 3),
            "n_head_pumps": n_pumps,
            "base_demand_lps": round(base, 3),
            "tank_usable_m3": round(tank_m3, 1)}


def conveyance_labels(specs: Iterable[Any], inp_path: str | Path,
                      margin: float = 1.0) -> Dict[str, Any]:
    """Label each scenario by whether the sources can pass what it asks for.

    ``conveyance_limited`` is ``supply_ratio < margin``, where ``supply_ratio``
    is available over required volume across the burn window: available is
    ``tank_usable_m3 + pump_runout_lps * window``, required is the integrated
    fire request plus ``base_demand_lps * window``. ``supply_ratio_flow`` is the
    instantaneous ratio, a diagnostic only because it ignores storage.

    The label is a property of the system, not of any controller: valves cannot
    create water. A max-open posture cannot replace it, since opening PRVs can
    kill scenarios that holding survives. It is necessary for service but only a
    heuristic for survival (the env terminates on negative pressure, not unmet
    fire demand), so unlabelled does not mean winnable. ``fire.impacts`` are left
    out, which only loosens the bound.
    """
    cap = supply_capacity(inp_path)
    out: Dict[str, Any] = {}
    for spec in specs:
        sev = scenario_severity(spec)
        d = _as_dict(spec)
        sid = str(d.get("scenario_id"))

        # instantaneous form: diagnostic only
        required_lps = cap["base_demand_lps"] + sev["peak_draw_lps"]
        flow_ratio = cap["pump_runout_lps"] / required_lps if required_lps > 0 else math.inf

        # volume form, the label: storage counts once, source supply per second
        window_s = sev["fire_active_steps"] * sev["dt_seconds"]
        need_m3 = sev["fire_volume_m3"] + cap["base_demand_lps"] * window_s / 1000.0
        have_m3 = cap["tank_usable_m3"] + cap["pump_runout_lps"] * window_s / 1000.0
        vol_ratio = have_m3 / need_m3 if need_m3 > 0 else math.inf

        out[sid] = {**sev,
                    "required_lps": round(required_lps, 3),
                    "supply_ratio_flow": round(flow_ratio, 4),
                    "required_volume_m3": round(need_m3, 1),
                    "available_volume_m3": round(have_m3, 1),
                    "supply_ratio": round(vol_ratio, 4),
                    "conveyance_limited": bool(vol_ratio < margin)}
    return {"capacity": cap, "margin": margin, "scenarios": out}
