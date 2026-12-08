"""Continuous per-scenario severity, and the conveyance bound that reads it.

TIER IS WEATHER, NOT A SIZE. The corpus draws a tier as the day's fire-danger
class (moisture and wind, ``fire.chain.tiers``), and where the fire starts and
how long it spreads decide how much of the network it reaches. Stratifying by
tier alone mixes fires of very different size.

:func:`scenario_severity` reports the continuous quantity beside the ordinal one.

THE PEAK IS READ FROM THE PER-STEP PROFILE, not from
``metadata.peak_fire_demand_lps``. The metadata figure is the nominal plateau,
the sum of the burning nodes' draws. The profile is what the
environment actually injects, and a step absent from the profile carries NO
fire. Where a scenario carries several bursts
they are summed step-wise before the max is taken, since concurrent bursts draw
concurrently.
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
    plateau, for comparison), ``n_burning_junctions``, ``fire_start_step``,
    ``fire_end_step`` and ``fire_active_steps``.

    ``fire_end_step`` is the last step the PROFILE scripts, not the burst's
    ``t_end_step``: every burst is written with ``t_end_step: 288``,
    and reading it as the fire's end overstates every duration.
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
        "n_burning_junctions": len(junctions),
        "fire_start_step": min(active) if active else None,
        "fire_end_step": max(active) if active else None,
        "fire_active_steps": len(active),
    }


def supply_capacity(inp_path: str | Path) -> Dict[str, float]:
    """Source-side supply of a design, in L/s, with no simulation.

    ``pump_runout_lps`` is the summed last tabulated flow of every HEAD-curve
    pump: the most any pump can pass at zero head, hence an over-estimate of
    what it delivers against real head. ``base_demand_lps`` is the summed
    junction base demand times ``[OPTIONS] DEMAND MULTIPLIER``.

    A CURVE RUNOUT IS AN UPPER BOUND ON A PUMP AND THE SUM IS AN UPPER BOUND ON
    THE SET, which is what makes the ratio below usable as a NECESSARY
    condition: sources that cannot pass the requested flow at zero head
    certainly cannot pass it against 25 m of service head. It says nothing about
    whether a scenario inside the bound is servable.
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
    """Label each scenario by whether the SOURCES can pass what it asks for.

    ``conveyance_limited`` is ``supply_ratio < margin``, where ``supply_ratio``
    is available over required VOLUME across the burn window: available is
    ``tank_usable_m3 + pump_runout_lps * window``, required is the integrated
    fire request plus ``base_demand_lps * window``. The instantaneous ratio
    ``pump_runout_lps / (base + peak fire)`` is reported as
    ``supply_ratio_flow`` and does not set the label. Valves move water, they
    do not create it, so a scenario whose integrated request exceeds what the
    pumps can pass at zero head plus what storage holds is unservable under ANY
    valve schedule and any policy. That is the property wanted here: a label
    that is a statement about the SYSTEM, never about which controller was tried.

    WHY NOT A POSTURE. The obvious candidate is "open every PRV and run every
    pump at maximum, then call whatever still fails infeasible". That posture
    can KILL scenarios that holding survives. Opening a PRV raises head
    immediately downstream but also raises flow through the shared mains
    upstream, so nodes fed through them lose more to friction than they gain,
    and the tank risers let storage drain at a head below the regulated one. So
    the posture is not a pointwise upper bound on pressure and cannot certify
    infeasibility; labelling with it would delete winnable scenarios from
    training.

    IT IS A VOLUME CERTIFICATE, NOT AN INSTANTANEOUS ONE, and the difference is
    what makes it usable. Comparing peak DRAW against pump runout ignores usable
    storage, which can cover the shortfall for the length of the burn, so that
    flow form labels scenarios a controller can survive. Integrating instead
    over the burn window, with storage counted once and source supply counted
    per second, removes that class.

    THE ENDPOINT IS SURVIVAL, NOT SERVICE, which is the deeper reason no supply
    bound can be tight here. The environment terminates on negative pressure,
    never on unmet fire demand, so a scenario may ask far more than the sources
    can pass and still survive by simply not delivering it.
    A supply bound therefore identifies scenarios that cannot be SERVED, and
    being unservable is not the same as being unsurvivable.

    SO IT IS A NECESSARY CONDITION FOR SERVICE AND ONLY A HEURISTIC FOR
    SURVIVAL, deliberately loose in the safe direction. Never read
    "everything unlabelled is winnable".

    ``fire.impacts`` are not counted. Leaks only add demand and pump outages only
    remove supply, so leaving them out keeps a positive label sound and makes the
    certificate looser still. The domestic demand of lost structures, which the
    base term still counts, is the one opposite effect, and it is small.
    """
    cap = supply_capacity(inp_path)
    out: Dict[str, Any] = {}
    for spec in specs:
        sev = scenario_severity(spec)
        d = _as_dict(spec)
        sid = str(d.get("scenario_id"))

        # INSTANTANEOUS form, kept as a diagnostic only. See the docstring.
        required_lps = cap["base_demand_lps"] + sev["peak_draw_lps"]
        flow_ratio = cap["pump_runout_lps"] / required_lps if required_lps > 0 else math.inf

        # VOLUME form, which is the label. Over the burn window the sources
        # deliver `runout * window` and storage contributes its usable volume
        # ONCE; the demand is the integrated fire request plus base demand.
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
