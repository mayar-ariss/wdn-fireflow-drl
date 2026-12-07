"""Network-agnostic onboarding pipeline.

Takes any EPANET INP file and produces the spec contracts and the scenario
corpus the RL pipeline reads for that network. Training configs are not
generated: they are maintained by hand under data/networks/<name>/configs/.

Usage:
    python scripts/data/onboard_network.py \\
        --inp data/networks/morganfield/morganfield.inp \\
        --output-dir data/networks/morganfield/ \\
        --scenario-config data/scenario_configs/wildfire_generic.yaml
"""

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
import hashlib
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from scripts import ROOT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Upstream salhab_data artifact container
# ---------------------------------------------------------------------------

@dataclass
class SalhabData:
    """Container for upstream salhab_data artifacts (required)."""

    actuator_spec: List[Dict[str, Any]] = field(default_factory=list)
    demand_metadata: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _extract_list(
    raw: Any,
    key: str,
    source: Path,
) -> List[Dict[str, Any]]:
    """Extract the entry list from a salhab_data YAML file.

    The upstream pipeline writes ``{network: ..., <key>: [...]}``.
    Accepts both the wrapped dict format and a bare list for flexibility.
    """
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and key in raw:
        entries = raw[key]
        if isinstance(entries, list):
            return entries
        raise ValueError(
            f"{source}: expected '{key}' to be a list, "
            f"got {type(entries).__name__}"
        )
    raise ValueError(
        f"{source}: expected a list or a dict with key '{key}', "
        f"got {type(raw).__name__} with keys {list(raw.keys()) if isinstance(raw, dict) else 'N/A'}"
    )


def load_salhab_data(
    output_dir: Path,
    wn,
) -> SalhabData:
    """Load and validate salhab_data YAML artifacts from *output_dir*.

    Both artifacts (``actuator_spec.yaml``, ``demand_metadata.yaml``) are
    **required**.  Raises ``FileNotFoundError`` if either is missing — the
    caller must run the ``salhab_data`` pipeline first.
    """
    sd = SalhabData()

    junction_ids = set(wn.junction_name_list)
    pump_ids = set(wn.pump_name_list)
    valve_ids = set(wn.valve_name_list)

    # There are no hydrant lists: every CONSUMER (J-*) junction is a hydrant
    # site -- see generate_scenarios.consumer_junctions().
    required = {
        "actuator_spec.yaml": "actuator_spec",
        "demand_metadata.yaml": "demand_metadata",
    }
    missing = [fname for fname in required if not (output_dir / fname).exists()]
    if missing:
        raise FileNotFoundError(
            f"Required salhab_data artifact(s) not found in {output_dir}: "
            f"{', '.join(missing)}. Run the salhab_data pipeline first:\n"
            f"  cd ../salhab_data && python scripts/pipeline/run_pipeline_single.py "
            f"--network <name>\n"
            f"then copy data/rl_ready/<name>/* to {output_dir}/"
        )

    # --- actuator_spec.yaml ---
    act_path = output_dir / "actuator_spec.yaml"
    with open(act_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    sd.actuator_spec = _extract_list(raw, "actuators", act_path)
    _validate_actuator_spec(sd.actuator_spec, pump_ids, valve_ids, sd.warnings)
    print(f"  actuator_spec.yaml: {len(sd.actuator_spec)} actuators loaded")

    # --- demand_metadata.yaml ---
    dm_path = output_dir / "demand_metadata.yaml"
    with open(dm_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    sd.demand_metadata = _extract_list(raw, "junctions", dm_path)
    _validate_demand_metadata(sd.demand_metadata, junction_ids, wn, sd.warnings)
    print(f"  demand_metadata.yaml: {len(sd.demand_metadata)} junctions loaded")

    return sd


def _warn(warnings: List[str], msg: str) -> None:
    """Log a validation warning and keep it for the onboarding report."""
    logger.warning(msg)
    warnings.append(msg)


def _validate_actuator_spec(
    spec: List[Dict[str, Any]],
    pump_ids: set,
    valve_ids: set,
    warnings: List[str],
) -> None:
    """Validate actuator_spec entries against INP pump/valve IDs."""
    spec_pump_ids = set()
    spec_valve_ids = set()
    for entry in spec:
        eid = entry.get("id", "")
        etype = entry.get("type", "")
        if etype == "pump":
            spec_pump_ids.add(eid)
            if eid not in pump_ids:
                _warn(warnings, f"actuator_spec pump '{eid}' not found in INP")
            if "head_curve" not in entry or not entry["head_curve"]:
                _warn(warnings, f"actuator_spec pump '{eid}' missing head_curve (POWER pump?)")
        elif etype == "prv":
            spec_valve_ids.add(eid)
            if eid not in valve_ids:
                _warn(warnings, f"actuator_spec PRV '{eid}' not found in INP")
        else:
            _warn(warnings, f"actuator_spec entry '{eid}' has unexpected type '{etype}'")

    missing_pumps = pump_ids - spec_pump_ids
    if missing_pumps:
        _warn(warnings, f"INP pumps not in actuator_spec: {sorted(missing_pumps)}")

    missing_valves = valve_ids - spec_valve_ids
    if missing_valves:
        _warn(warnings, f"INP valves not in actuator_spec: {sorted(missing_valves)}")


def _validate_demand_metadata(
    metadata: List[Dict[str, Any]],
    junction_ids: set,
    wn,
    warnings: List[str],
) -> None:
    """Validate demand_metadata entries against INP junctions."""
    valid_zones = {"residential", "commercial", "industrial", "weekend"}
    meta_jids = set()

    for entry in metadata:
        jid = entry.get("junction_id", "")
        meta_jids.add(jid)

        if jid not in junction_ids:
            _warn(warnings, f"demand_metadata junction '{jid}' not found in INP")

        # Normalize zone to lowercase for comparison (upstream may capitalize)
        zone = entry.get("zone", "")
        if isinstance(zone, str):
            entry["zone"] = zone.lower()
            zone = zone.lower()
        if zone not in valid_zones:
            _warn(warnings, f"demand_metadata junction '{jid}' has invalid zone '{zone}'")

        req_p = entry.get("required_pressure_m")
        if req_p is not None and req_p <= 0:
            _warn(warnings, f"demand_metadata junction '{jid}' has non-positive required_pressure_m={req_p}")

    # Check for demand-bearing INP junctions missing from metadata
    demand_jids = set()
    for jid in junction_ids:
        j = wn.get_node(jid)
        if abs(j.base_demand) > 1e-9:
            demand_jids.add(jid)

    missing = demand_jids - meta_jids
    if missing:
        _warn(warnings, f"{len(missing)} demand-bearing INP junctions missing from demand_metadata")


# ---------------------------------------------------------------------------
# Action space consistency check
# ---------------------------------------------------------------------------

def check_action_space_consistency(
    salhab_data: SalhabData,
    discretization: Dict[str, Any],
) -> List[str]:
    """Compare actuator_spec pump speed ranges against the discrete pump levels.

    Returns a list of warning strings (empty if no issues).
    """
    warnings: List[str] = []
    pump_levels = discretization.get("pump_levels", [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])

    for entry in salhab_data.actuator_spec:
        eid = entry.get("id", "")
        etype = entry.get("type", "")

        if etype == "pump":
            spec_max = float(entry.get("max_speed", 1.0))
            catalog_max = max(pump_levels) if pump_levels else 1.0
            if catalog_max < spec_max:
                msg = (
                    f"Pump {eid}: actuator_spec allows speed up to {spec_max} "
                    f"but discrete catalog max is {catalog_max}"
                )
                warnings.append(msg)

    if warnings:
        print("  Action space coverage warnings:")
        for w in warnings:
            logger.warning(w)
            print(f"    - {w}")
    else:
        print("  Action space coverage: OK (pump catalog reaches actuator_spec max_speed)")

    return warnings


def _get_pattern_info(wn) -> Tuple[int, int]:
    """Return (pattern_timestep_minutes, pattern_length) from WNTR model.

    Centralised so the detection logic lives in one place.
    """
    pat_ts_sec = max(1, int(wn.options.time.pattern_timestep))
    pat_ts_min = pat_ts_sec // 60
    pat_len = 24  # default: 24 entries (one per hour)
    if wn.pattern_name_list:
        first_pat = wn.get_pattern(wn.pattern_name_list[0])
        mults = first_pat.multipliers
        if hasattr(mults, '__len__') and len(mults) > 0:
            pat_len = len(mults)
    return pat_ts_min, pat_len


# ---------------------------------------------------------------------------
# Network Profile dataclass
# ---------------------------------------------------------------------------

@dataclass
class NetworkProfile:
    """Characterizes a water distribution network for auto-calibration."""

    # Topology counts
    n_junctions: int = 0
    n_tanks: int = 0
    n_reservoirs: int = 0
    n_pumps: int = 0
    n_valves: int = 0
    valve_types: Dict[str, str] = field(default_factory=dict)

    # Demand
    total_base_demand_lps: float = 0.0
    peak_pattern_demand_lps: float = 0.0

    # Capacity
    estimated_pump_capacity_lps: float = 0.0
    fire_headroom_lps: float = 0.0

    # Timing
    pattern_timestep_minutes: int = 60
    pattern_length: int = 24


# ---------------------------------------------------------------------------
# Load & Validate INP
# ---------------------------------------------------------------------------

def load_and_validate_inp(inp_path: str):
    """Load INP via WNTR, validate basics, return WaterNetworkModel."""
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))

    n_junctions = len(wn.junction_name_list)
    n_tanks = len(wn.tank_name_list)
    n_reservoirs = len(wn.reservoir_name_list)
    n_pumps = len(wn.pump_name_list)
    n_valves = len(wn.valve_name_list)

    # Validation
    if n_reservoirs < 1:
        raise ValueError(f"Network has no reservoirs (need at least 1)")
    if n_pumps < 1:
        raise ValueError(f"Network has no pumps (need at least 1)")

    # Check for nonzero demand
    has_demand = False
    for jid in wn.junction_name_list:
        j = wn.get_node(jid)
        if abs(j.base_demand) > 1e-9:
            has_demand = True
            break
    if not has_demand:
        raise ValueError("No junctions with nonzero base demand found")

    # Pattern info
    pat_ts = max(1, int(wn.options.time.pattern_timestep))  # seconds
    pat_ts_min = pat_ts // 60

    # Check for patterns
    if len(wn.pattern_name_list) == 0:
        logger.warning("No demand patterns defined — all junctions use flat demand")

    total_base_demand_lps = 0.0
    for jid in wn.junction_name_list:
        j = wn.get_node(jid)
        total_base_demand_lps += abs(j.base_demand) * 1000.0  # m3/s → L/s

    print(f"  Junctions:   {n_junctions}")
    print(f"  Tanks:       {n_tanks}")
    print(f"  Reservoirs:  {n_reservoirs}")
    print(f"  Pumps:       {n_pumps}")
    print(f"  Valves:      {n_valves}")
    print(f"  Base demand: {total_base_demand_lps:.1f} L/s")
    print(f"  Pattern TS:  {pat_ts_min} min ({len(wn.pattern_name_list)} patterns)")

    return wn


# ---------------------------------------------------------------------------
# Run Baseline Simulation
# ---------------------------------------------------------------------------

def derive_baseline(wn, salhab_data: SalhabData) -> Dict[str, Any]:
    """Derive baseline operating data without re-simulating.

    `junction_min_pressure` is sourced from `demand_metadata.yaml`'s
    `baseline_min_pressure_m` field, which the salhab_data pipeline computes
    during Gate A. This eliminates the PDA-param mismatch failure mode that
    arises when the consumer re-runs a baseline simulation with different
    parameters than the producer used.

    `peak_demand_lps` is the time-aligned system peak (max over t of the sum
    of base_demand × pattern[t] across junctions). Computed directly from
    the WaterNetworkModel — no hydraulic solve needed.
    """
    junction_min_pressure = {
        e["junction_id"]: float(e["baseline_min_pressure_m"])
        for e in salhab_data.demand_metadata
        if "baseline_min_pressure_m" in e
    }
    if not junction_min_pressure:
        raise ValueError(
            "demand_metadata.yaml lacks baseline_min_pressure_m. "
            "Re-sync from salhab_data/data/rl_ready/{net}/ — the producer "
            "ships this field."
        )

    # System peak demand from patterns × base demands (no hydraulic solve).
    pat_lengths = [len(p.multipliers) for _, p in wn.patterns()
                   if p.multipliers is not None]
    n_steps = max(pat_lengths) if pat_lengths else 24
    total_per_step = np.zeros(n_steps, dtype=float)
    for jname, jct in wn.junctions():
        base = abs(float(jct.base_demand or 0.0)) * 1000.0  # m3/s → L/s
        if base == 0:
            continue
        dts = jct.demand_timeseries_list
        ts = dts[0] if dts and len(dts) > 0 else None
        pat = ts.pattern if ts is not None else None
        if pat is not None and pat.multipliers is not None and len(pat.multipliers) > 0:
            m = np.asarray(pat.multipliers, dtype=float)
            mults = np.tile(m, int(np.ceil(n_steps / max(len(m), 1))))[:n_steps]
        else:
            mults = np.ones(n_steps)
        total_per_step += base * mults

    return {
        "junction_min_pressure": junction_min_pressure,
        "peak_demand_lps": float(total_per_step.max()) if n_steps else 0.0,
    }


# ---------------------------------------------------------------------------
# Extract Network Characteristics
# ---------------------------------------------------------------------------

def extract_network_characteristics(
    wn,
    baseline_results: Dict[str, Any],
    salhab_data: SalhabData,
) -> NetworkProfile:
    """Build NetworkProfile from WNTR model, baseline simulation, and actuator_spec."""
    junction_ids = list(wn.junction_name_list)
    tank_ids = list(wn.tank_name_list)
    pump_ids = list(wn.pump_name_list)
    valve_ids = list(wn.valve_name_list)

    # Valve types
    valve_types = {}
    for vid in valve_ids:
        v = wn.get_link(vid)
        valve_types[vid] = str(v.valve_type).split(".")[-1] if hasattr(v, "valve_type") else "unknown"

    # Base demands
    total_base_demand_lps = 0.0
    for jid in junction_ids:
        j = wn.get_node(jid)
        total_base_demand_lps += abs(j.base_demand) * 1000.0  # m3/s → L/s

    # Pump capacity from actuator_spec.design_flow_lps
    design_flows = [
        entry["design_flow_lps"]
        for entry in salhab_data.actuator_spec
        if entry.get("type") == "pump"
        and entry.get("design_flow_lps") is not None
    ]
    if not design_flows:
        raise ValueError(
            "No pumps with design_flow_lps in actuator_spec.yaml. "
            "Regenerate the actuator spec via the salhab_data pipeline."
        )
    pump_capacity_lps = sum(design_flows)
    print(f"  Pump capacity (from actuator_spec): {pump_capacity_lps:.1f} L/s "
          f"({len(design_flows)} pumps)")

    # Fire headroom
    peak_demand = baseline_results["peak_demand_lps"]
    fire_headroom = max(1.0, pump_capacity_lps - peak_demand)

    # Pattern info
    pat_ts_min, pattern_length = _get_pattern_info(wn)

    return NetworkProfile(
        n_junctions=len(junction_ids),
        n_tanks=len(tank_ids),
        n_reservoirs=len(wn.reservoir_name_list),
        n_pumps=len(pump_ids),
        n_valves=len(valve_ids),
        valve_types=valve_types,
        total_base_demand_lps=total_base_demand_lps,
        peak_pattern_demand_lps=baseline_results["peak_demand_lps"],
        estimated_pump_capacity_lps=pump_capacity_lps,
        fire_headroom_lps=fire_headroom,
        pattern_timestep_minutes=pat_ts_min,
        pattern_length=pattern_length,
    )


# ---------------------------------------------------------------------------
# Derive Valve Action Ranges
# ---------------------------------------------------------------------------

def derive_valve_ranges(salhab_data: SalhabData) -> Dict[str, Any]:
    """Derive per-PRV discrete action grids capped at ``max_safe_pressure_m``.

    Each PRV gets its own setpoint grid ``[0, 5, 10, ..., floor(max_safe/5)*5]``.
    The cap reflects the project priority that pipe damage avoidance dominates
    fire flow delivery.
    Setpoint=0 is retained on every PRV as the flow-isolation primitive
    (documented dual role: regulation + isolation).

    Returns dict with ``prv_setpoints_by_id``: Dict[prv_id, List[float]].
    Empty dict if no PRVs in actuator_spec.
    """
    STEP = 5.0
    by_id: Dict[str, List[float]] = {}
    for entry in salhab_data.actuator_spec:
        if entry.get("type") != "prv":
            continue
        pid = entry["id"]
        max_safe = float(entry.get("max_safe_pressure_m", 100.0))
        # Floor to nearest grid step. Using floor ensures we never exceed max_safe.
        cap = (int(max_safe // STEP)) * STEP
        n_levels = int(cap / STEP) + 1  # includes 0
        by_id[pid] = [round(i * STEP, 1) for i in range(n_levels)]

    if by_id:
        sizes = sorted({len(lvls) for lvls in by_id.values()})
        caps = {pid: lvls[-1] for pid, lvls in by_id.items()}
        cap_min = min(caps.values())
        cap_max = max(caps.values())
        print(f"  PRV levels (per-PRV, capped at max_safe_pressure_m): "
              f"{len(by_id)} PRVs, level counts {sizes}, "
              f"caps in [{cap_min:.0f}, {cap_max:.0f}] m, step {STEP:.0f}m")

    return {"prv_setpoints_by_id": by_id}


# ---------------------------------------------------------------------------
# Export Contracts
# ---------------------------------------------------------------------------

def export_contracts(
    wn,
    output_dir: Path,
    salhab_data: SalhabData,
) -> Dict[str, Any]:
    """Export all contract JSONs using existing library functions.

    Returns the ``discretization`` dict so the caller can reuse it for the
    action space consistency check without re-deriving valve ranges.
    """
    from scripts.data.export_graph_spec import main as export_graph_spec
    from wds.envs.action_catalog import build_action_catalog
    from wds.envs.obs_contract import build_obs_contract
    from wds.envs.catalog import MultiDiscreteActionCatalog

    inp_path = Path(wn.name) if hasattr(wn, "name") else Path("network.inp")

    specs_dir = output_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    md_dir = specs_dir / "multi_discrete"
    md_dir.mkdir(parents=True, exist_ok=True)

    # Parse INP for IDs
    junction_ids = list(wn.junction_name_list)
    tank_ids = list(wn.tank_name_list)
    pump_ids = list(wn.pump_name_list)
    valve_specs = []
    for vid in wn.valve_name_list:
        v = wn.get_link(vid)
        vtype = str(v.valve_type).split(".")[-1] if hasattr(v, "valve_type") else ""
        valve_specs.append({"id": vid, "type": vtype})

    # 1. Observation map
    contract = build_obs_contract(
        junction_ids=junction_ids,
        tank_ids=tank_ids,
        pump_ids=pump_ids,
        valve_specs=valve_specs,
    )
    obs_map = contract.to_feature_map()
    obs_map["id_lists"] = {
        "junction_ids": list(junction_ids),
        "tank_ids": list(tank_ids),
        "pump_ids": list(pump_ids),
        "valve_ids": [v.get("id") for v in valve_specs],
        "ordering": "inp_order",
    }
    obs_path = specs_dir / "observation_map.json"
    _write_json(obs_path, obs_map)
    print(f"  Wrote {obs_path} (obs_dim={contract.obs_dim})")

    # 2. Flat discrete action catalog
    valve_ranges = derive_valve_ranges(salhab_data)
    discretization = {
        "pump_levels": [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    if valve_ranges.get("prv_setpoints_by_id"):
        discretization["prv_setpoints_by_id"] = valve_ranges["prv_setpoints_by_id"]
    action_catalog = build_action_catalog(
        {"pumps": pump_ids, "valves": valve_specs},
        discretization,
    )
    act_payload = action_catalog.to_dict()
    # Mask semantics contract.
    act_payload["mask_semantics"] = {
        "state_dependent": True,
        "mask_eps": 1e-6,
        "fallback_if_all_invalid": "noop",
        "includes_hydraulically_ineffective": False,
        "includes_out_of_bounds": False,
        "includes_disabled_actuator": False,
        "includes_already_at_target": bool(action_catalog.mask_ineffective),
        "reason_codes": ["VALID", "ALREADY_AT_TARGET"],
        "note": (
            "Mask excludes actions already at target when mask_ineffective is true; "
            "no hydraulics-based or bounds-based masking is applied."
        ),
        "allow_noop": bool(action_catalog.allow_noop),
        "mask_ineffective": bool(action_catalog.mask_ineffective),
    }
    act_path = specs_dir / "action_catalog.json"
    _write_json(act_path, act_payload)
    print(f"  Wrote {act_path} (n_actions={action_catalog.n_actions})")

    # 3. Customer junctions — sourced from salhab_data's demand_metadata.yaml
    # so the consumer set matches what character.json / Gate A measure.
    # Filtering from the INP topology here would diverge from that set on
    # zero-demand non-infra nodes.
    customer_ids = [
        e["junction_id"] for e in salhab_data.demand_metadata
        if e.get("peak_demand_lps", 0) > 0
    ]
    cust_payload = {
        "rule": "junctions in demand_metadata.yaml with peak_demand_lps > 0",
        "source": "salhab_data/data/rl_ready/{net}/demand_metadata.yaml",
        "junction_ids": customer_ids,
    }
    cust_path = specs_dir / "customer_junctions.json"
    _write_json(cust_path, cust_payload)
    print(f"  Wrote {cust_path} ({len(customer_ids)} customers)")

    # 4. Multi-discrete catalog (reuse valve_ranges from step 2 above)
    md_catalog = MultiDiscreteActionCatalog.build(
        str(inp_path),
        prv_setpoints_by_id=valve_ranges.get("prv_setpoints_by_id"),
    )
    md_cat_path = md_dir / "action_catalog_md.json"
    md_cat_path.write_text(json.dumps(md_catalog.to_catalog_json(), indent=2, sort_keys=True))
    print(f"  Wrote {md_cat_path}")

    # 5. Graph spec. In-process: an export failure stops onboarding here.
    graph_path = specs_dir / "graph_spec.json"
    export_graph_spec(["--inp", str(inp_path), "--obs-map", str(obs_path), "--out", str(graph_path)])
    print(f"  Wrote {graph_path}")

    return discretization


# ---------------------------------------------------------------------------
# Validate Capacity & Headroom
# ---------------------------------------------------------------------------

def validate_capacity(
    profile: NetworkProfile,
    salhab_data: SalhabData,
) -> None:
    """Log warnings about network capacity.

    Cross-checks the aggregate headroom estimate against per-pump
    ``headroom_ratio`` and per-junction ``headroom_lps`` from the
    upstream artifacts.
    """
    if profile.fire_headroom_lps > 2 * profile.peak_pattern_demand_lps:
        print(
            f"  NOTE: Significant spare capacity — headroom "
            f"({profile.fire_headroom_lps:.1f} L/s) > 2x peak demand "
            f"({profile.peak_pattern_demand_lps:.1f} L/s). "
            f"Tier 1 scenarios may be easy."
        )
    headroom_pct = (
        100 * profile.fire_headroom_lps / profile.estimated_pump_capacity_lps
        if profile.estimated_pump_capacity_lps > 0 else 0
    )
    print(f"  Fire headroom: {profile.fire_headroom_lps:.1f} L/s ({headroom_pct:.0f}% of pump capacity)")

    # Cross-check with actuator_spec headroom data
    headroom_ratios = [
        (entry["id"], entry["headroom_ratio"])
        for entry in salhab_data.actuator_spec
        if entry.get("type") == "pump"
        and entry.get("headroom_ratio") is not None
    ]
    if headroom_ratios:
        ratios = [r for _, r in headroom_ratios]
        tight = [(pid, r) for pid, r in headroom_ratios if r < 1.1]
        print(f"  Per-pump headroom_ratio: min={min(ratios):.2f}, "
              f"median={sorted(ratios)[len(ratios)//2]:.2f}, "
              f"max={max(ratios):.2f}")
        if tight:
            print(f"  WARNING: {len(tight)} pump(s) with headroom_ratio < 1.1 "
                  f"(tight capacity): {[p for p, _ in tight]}")

    junction_headrooms = [
        entry["headroom_lps"]
        for entry in salhab_data.demand_metadata
        if entry.get("headroom_lps") is not None
    ]
    if junction_headrooms:
        p10 = float(np.percentile(junction_headrooms, 10))
        print(f"  Per-junction headroom_lps: p10={p10:.1f}, "
              f"median={float(np.median(junction_headrooms)):.1f}, "
              f"sum={sum(junction_headrooms):.1f} L/s")


# ---------------------------------------------------------------------------
# Generate Calibrated Scenario Config
# ---------------------------------------------------------------------------

def generate_scenario_config(
    profile: NetworkProfile,
    template_path: Path,
    output_path: Path,
    inp_rel_path: str,
    scenarios_dir: str,
    dt_minutes: int = 5,
) -> Dict[str, Any]:
    """Calibrate a scenario config template for this network."""
    with open(template_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["inp_path"] = inp_rel_path

    # Episode timing: pattern defines episode duration, dt_minutes is the
    # RL control interval (default 5 min, independent of pattern timestep).
    episode_hours = profile.pattern_length * profile.pattern_timestep_minutes / 60.0
    horizon_steps = int(episode_hours * 60 / dt_minutes)

    config["episode"] = {
        "dt_minutes": dt_minutes,
        "horizon_steps": horizon_steps,
    }

    # Fire config calibration
    fire = config.get("fire", {})

    # Footprint (already fraction-based in template)
    # Ensure junction_count_fraction_range is set
    if "junction_count_fraction_range" not in fire:
        fire["junction_count_fraction_range"] = [0.04, 0.13]

    # Fire headroom from profile
    fire["fire_headroom_lps"] = round(profile.fire_headroom_lps, 1)

    config["fire"] = fire

    # Output dir
    config["output"] = config.get("output", {})
    config["output"]["dir"] = scenarios_dir

    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_content = yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True)
    # Only write if content changed — preserves hash for scenario skip logic
    if output_path.exists() and output_path.read_text(encoding="utf-8") == new_content:
        print(f"  {output_path} unchanged — keeping existing file")
    else:
        output_path.write_text(new_content, encoding="utf-8")
        print(f"  Wrote {output_path}")
    print(f"    dt_minutes={dt_minutes}, horizon_steps={horizon_steps}, episode={episode_hours:.0f}h")
    print(f"    fire_headroom_lps={profile.fire_headroom_lps:.1f}")

    return config


# ---------------------------------------------------------------------------
# Generate Scenarios
# ---------------------------------------------------------------------------

def generate_scenarios(config_path: Path, inp_path: Path,
                       workers: int | None = None) -> None:
    """Generate scenarios by importing and calling generate_scenarios.main logic."""
    import subprocess
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "data" / "generate_scenarios.py"),
        "--config", str(config_path),
        "--inp", str(inp_path),
    ]
    if workers is not None:
        cmd.extend(["--workers", str(workers)])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  STDERR: {result.stderr}")
        raise RuntimeError(f"Scenario generation failed (exit {result.returncode})")
    # Print key lines from output
    for line in result.stdout.splitlines():
        if line.startswith("[*]") or line.startswith("OK:"):
            print(f"  {line}")


# ---------------------------------------------------------------------------
# Preflight Validation
# ---------------------------------------------------------------------------

def run_preflight(output_dir: Path) -> bool:
    """Validate the generated specs and scenario splits with preflight_data's checks."""
    from scripts.data.preflight_data import _CheckResult, _check_scenarios, _check_spec_files
    r = _CheckResult()
    _check_spec_files(output_dir / "specs", r)
    _check_scenarios({}, output_dir, r)
    return r.all_passed


# ---------------------------------------------------------------------------
# Summary Report
# ---------------------------------------------------------------------------

def write_summary_report(
    output_dir: Path,
    network_name: str,
    profile: NetworkProfile,
    discretization: Dict[str, Any],
    salhab_data: SalhabData,
    action_warnings: List[str],
    dt_minutes: int = 5,
) -> None:
    """Write onboarding_report.md summarizing what was generated."""
    scenarios_dir = output_dir / "scenarios"

    # Count scenarios per split
    split_counts = {}
    for split in ["train", "eval", "stress"]:
        jsonl = scenarios_dir / split / "scenarios.jsonl"
        if jsonl.exists():
            split_counts[split] = sum(1 for line in jsonl.read_text().splitlines() if line.strip())
        else:
            split_counts[split] = 0

    headroom_pct = (
        100 * profile.fire_headroom_lps / profile.estimated_pump_capacity_lps
        if profile.estimated_pump_capacity_lps > 0 else 0
    )

    episode_hours = profile.pattern_length * profile.pattern_timestep_minutes / 60.0
    horizon_steps = int(episode_hours * 60 / dt_minutes)

    # Footprint range
    frac_lo, frac_hi = 0.04, 0.13
    fp_lo = max(3, int(frac_lo * profile.n_junctions))
    fp_hi = max(4, int(frac_hi * profile.n_junctions))

    valve_type_summary = {}
    for vtype in profile.valve_types.values():
        valve_type_summary[vtype] = valve_type_summary.get(vtype, 0) + 1
    valve_str = ", ".join(f"{k}:{v}" for k, v in sorted(valve_type_summary.items()))

    report = f"""# Network Onboarding Report: {network_name}

## Network Profile
- Junctions: {profile.n_junctions}
- Tanks: {profile.n_tanks}
- Reservoirs: {profile.n_reservoirs}
- Pumps: {profile.n_pumps} (controllable)
- Valves: {profile.n_valves} ({valve_str})
- Base demand: {profile.total_base_demand_lps:.1f} L/s
- Peak pattern demand: {profile.peak_pattern_demand_lps:.1f} L/s
- Estimated pump capacity: {profile.estimated_pump_capacity_lps:.1f} L/s
- Fire headroom: {profile.fire_headroom_lps:.1f} L/s ({headroom_pct:.0f}% of capacity)

## Calibration
- Footprint range: {fp_lo}-{fp_hi} junctions ({frac_lo*100:.0f}-{frac_hi*100:.0f}% of network)
- Pattern timestep: {profile.pattern_timestep_minutes} min
- Control interval: dt_minutes={dt_minutes}
- Episode: {episode_hours:.0f}h, {horizon_steps} steps ({horizon_steps} x {dt_minutes}min)

## Service-Pressure Floor
- Contract band: 25-55 m at all customer junctions (`service_pressure_min_m` / `service_pressure_max_m` in configs/env.yaml).

## Valve Operating Ranges
- PRV discrete levels: {_format_prv_range(discretization)}

## Scenario Statistics
- Train: {split_counts.get('train', 0)} scenarios
- Eval: {split_counts.get('eval', 0)} scenarios
- Stress: {split_counts.get('stress', 0)} scenarios

{_format_upstream_artifacts_section(salhab_data, action_warnings)}

## Generated Files
- {network_name}/specs/observation_map.json
- {network_name}/specs/action_catalog.json
- {network_name}/specs/multi_discrete/action_catalog_md.json
- {network_name}/specs/customer_junctions.json
- {network_name}/specs/graph_spec.json
- {network_name}/scenario_config.yaml
- {network_name}/scenarios/{{train,eval,stress}}/
"""

    report_path = output_dir / "onboarding_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  Wrote {report_path}")


def _format_upstream_artifacts_section(
    salhab_data: SalhabData,
    action_warnings: List[str],
) -> str:
    """Format the Upstream Artifacts section of the onboarding report."""
    lines = ["## Upstream Artifacts (salhab_data)"]

    # Status of each artifact
    artifacts = [
        ("actuator_spec.yaml", salhab_data.actuator_spec),
        ("demand_metadata.yaml", salhab_data.demand_metadata),
    ]
    for name, data in artifacts:
        lines.append(f"- {name}: **found** ({len(data)} entries)")

    # Zone distribution from demand_metadata
    if salhab_data.demand_metadata:
        zone_counts: Dict[str, int] = {}
        for entry in salhab_data.demand_metadata:
            z = entry.get("zone", "unknown")
            zone_counts[z] = zone_counts.get(z, 0) + 1
        zone_str = ", ".join(f"{z}: {c}" for z, c in sorted(zone_counts.items()))
        lines.append(f"- Zone distribution: {zone_str}")

    # Action space coverage
    if action_warnings:
        lines.append(f"- Action space coverage: {len(action_warnings)} warning(s)")
        for w in action_warnings:
            lines.append(f"  - {w}")
    else:
        lines.append("- Action space coverage: OK")

    # Validation warnings
    if salhab_data.warnings:
        lines.append(f"- Validation warnings: {len(salhab_data.warnings)}")
        for w in salhab_data.warnings:
            lines.append(f"  - {w}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _hash_file(path: Path) -> str:
    """SHA256 hash of file contents, truncated to 16 hex chars."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]



def _format_prv_range(discretization: Dict[str, Any]) -> str:
    """Format PRV setpoint range from the discretization dict."""
    by_id = discretization.get("prv_setpoints_by_id") or {}
    if not by_id:
        return "N/A (no PRVs)"
    caps = [lvls[-1] for lvls in by_id.values() if lvls]
    counts = sorted({len(lvls) for lvls in by_id.values()})
    return (f"per-PRV ({len(by_id)} PRVs); caps in "
            f"[{min(caps):.0f}, {max(caps):.0f}] m, level counts {counts}")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def onboard(
    inp_path: str,
    output_dir: str,
    scenario_config: Optional[str] = None,
    skip_scenarios: bool = False,
    dt_minutes: int = 5,
    workers: int | None = None,
) -> NetworkProfile:
    """Full onboarding pipeline. Returns the NetworkProfile for testing."""
    from scripts.common import compute_input_hash, should_skip, mark_done

    inp = Path(inp_path).resolve()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    network_name = inp.stem.split(".")[0]
    from scripts.common import _assert_pinned_network, _guard_network_path
    _assert_pinned_network(network_name, f"onboarding INP '{inp}'")
    _guard_network_path(out, "--output-dir")
    n_steps = 11

    # Early-exit: skip entire onboarding if inputs haven't changed.
    # Hash the INP + salhab_data artifacts + scenario config template.
    _onboard_inputs = [inp]
    for artifact in ["actuator_spec.yaml", "demand_metadata.yaml"]:
        _ap = out / artifact
        if _ap.exists():
            _onboard_inputs.append(_ap)
    _scn_template = Path(scenario_config) if scenario_config else (
        ROOT / "data" / "scenario_configs" / "wildfire_generic.yaml"
    )
    if _scn_template.exists():
        _onboard_inputs.append(_scn_template)
    # `skip_scenarios` MUST be in the key. It changes what onboarding PRODUCES
    # -- with it set, steps 8-9 write no scenario corpus at all -- so without
    # it a `--skip-scenarios` run followed by a full one would hit the cache on
    # identical file inputs and the corpus would never be generated, silently
    # and green. The flag is a run INPUT, not a preference.
    _onboard_hash = hashlib.sha256(
        (compute_input_hash(*_onboard_inputs) + f"|skip_scenarios={bool(skip_scenarios)}")
        .encode("utf-8")).hexdigest()[:16]
    _report_path = out / "onboarding_report.md"
    if should_skip(_report_path, _onboard_hash, label=f"onboarding {network_name}"):
        # Still return a profile for downstream callers (e.g., tests)
        return NetworkProfile()

    # Step 1: Load & validate
    print(f"\n[1/{n_steps}] Loading and validating {inp.name}")
    wn = load_and_validate_inp(str(inp))

    # Step 2: Load and validate salhab_data upstream artifacts
    print(f"\n[2/{n_steps}] Loading upstream salhab_data artifacts")
    salhab_data = load_salhab_data(out, wn)

    # Step 3: Derive baseline (no simulation; reads from demand_metadata.yaml)
    print(f"\n[3/{n_steps}] Deriving baseline from salhab_data outputs")
    baseline = derive_baseline(wn, salhab_data)
    print(f"  Peak demand: {baseline['peak_demand_lps']:.1f} L/s")
    p_min_vals = list(baseline['junction_min_pressure'].values())
    print(f"  Baseline min pressures: "
          f"[{min(p_min_vals):.1f}, {max(p_min_vals):.1f}] m "
          f"(across {len(p_min_vals)} consumer junctions)")

    # Step 4: Extract characteristics
    print(f"\n[4/{n_steps}] Extracting network characteristics")
    profile = extract_network_characteristics(wn, baseline, salhab_data)
    print(f"  Pump capacity: {profile.estimated_pump_capacity_lps:.1f} L/s")

    # Step 5: Export contracts (also returns the discretization for step 6)
    print(f"\n[5/{n_steps}] Exporting contracts")
    discretization = export_contracts(wn, out, salhab_data)

    # Step 6: Action space consistency check (reuses discretization from step 5)
    print(f"\n[6/{n_steps}] Checking action space consistency")
    action_warnings = check_action_space_consistency(salhab_data, discretization)

    # Step 7: Validate capacity
    print(f"\n[7/{n_steps}] Validating system capacity")
    validate_capacity(profile, salhab_data)

    scenario_config_path = None
    if skip_scenarios:
        print(f"\n[8-9/{n_steps}] Skipping scenario generation (--skip-scenarios)")
    else:
        # Step 8: Generate calibrated scenario config
        print(f"\n[8/{n_steps}] Generating calibrated scenario config")
        template = _scn_template
        if not template.exists():
            raise FileNotFoundError(f"Scenario config template not found: {template}")

        # Compute relative INP path from repo root
        try:
            inp_rel = str(inp.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            inp_rel = str(inp)

        scenario_config_path = out / "scenario_config.yaml"
        scenarios_rel = str((out / "scenarios").relative_to(ROOT)).replace("\\", "/") if out.is_relative_to(ROOT) else str(out / "scenarios")
        generate_scenario_config(
            profile, template, scenario_config_path, inp_rel, scenarios_rel,
            dt_minutes=dt_minutes,
        )

        # Step 9: Generate scenarios (skip if config unchanged and scenarios exist)
        scenarios_hash_path = out / "scenarios" / ".config_hash"
        new_config_hash = _hash_file(scenario_config_path)
        existing_hash = scenarios_hash_path.read_text().strip() if scenarios_hash_path.exists() else None

        train_jsonl = out / "scenarios" / "train" / "scenarios.jsonl"
        eval_jsonl = out / "scenarios" / "eval" / "scenarios.jsonl"

        if (existing_hash == new_config_hash
                and train_jsonl.exists() and eval_jsonl.exists()):
            print(f"\n[9/{n_steps}] Scenarios up-to-date (config hash match) — skipping")
        else:
            print(f"\n[9/{n_steps}] Generating scenarios")
            generate_scenarios(scenario_config_path, inp, workers=workers)
            # Write config hash for future skip detection
            scenarios_hash_path.parent.mkdir(parents=True, exist_ok=True)
            scenarios_hash_path.write_text(new_config_hash, encoding="utf-8")

    # Step N-1: Preflight
    step_preflight = n_steps - 1
    print(f"\n[{step_preflight}/{n_steps}] Running preflight validation")
    if run_preflight(out):
        print("  Preflight PASSED")
    else:
        print("  Preflight FAILED (some files missing — check output above)")
    print(f"\n[{n_steps}/{n_steps}] Writing summary report")
    write_summary_report(
        out, network_name, profile, discretization,
        salhab_data, action_warnings,
        dt_minutes=dt_minutes,
    )

    mark_done(_report_path, _onboard_hash)
    print(f"\nOnboarding complete. Output: {out}")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Onboard a new EPANET network for RL training."
    )
    parser.add_argument("--inp", required=True, help="Path to EPANET INP file")
    parser.add_argument(
        "--output-dir", required=True,
        help="Output directory (e.g., data/networks/their_network/)",
    )
    parser.add_argument(
        "--scenario-config", default=None,
        help="Scenario config template (default: wildfire_generic.yaml)",
    )
    parser.add_argument(
        "--skip-scenarios", action="store_true",
        help="Skip scenario generation (export contracts only)",
    )
    parser.add_argument(
        "--dt-minutes", type=int, default=5,
        help="RL control interval in minutes (default: 5). Independent of INP pattern timestep.",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Max parallel workers for scenario generation. "
             "Default: auto (memory-aware, capped to avoid OOM).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    onboard(
        inp_path=args.inp,
        output_dir=args.output_dir,
        scenario_config=args.scenario_config,
        skip_scenarios=args.skip_scenarios,
        dt_minutes=args.dt_minutes,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
