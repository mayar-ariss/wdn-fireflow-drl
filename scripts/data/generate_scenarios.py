"""
Wildfire-Water System Failure Cascade Scenario Generator

Generates scenarios that reproduce the documented wildfire-water system failure
cascade from the UCLA/Pierce et al. (2025) wildfire evidence base.

Failure cascade model:
1. Fire ignites and spreads to structures
2. Firefighting demand (hydrant use) spikes at fire-adjacent junctions
3. Structures burn -> plumbing connections break -> uncontrolled leakage
4. Combined demand (firefighting + leakage) exceeds local pipe capacity
5. System pressure drops -> pressure-dependent leakage increases further
6. Remote junctions lose pressure even without direct fire exposure
7. In some events, pump power is lost, compounding the failure

Steps 5-6 are emergent from the EPANET hydraulic simulation.
This generator produces inputs for step 2 only; structural-damage leakage
(step 3) and pump power loss (step 7) are not modelled.

Each scenario contains one or more fire EVENTS, each a fire fighting demand
(hydrant use) at the consumer junctions the fire reaches.

References:
- UCLA Issue Brief (Pierce et al. 2025): 9 major wildfires analysis
- NFPA 291: Fire flow testing and marking of hydrants
- AWWA M31: Distribution system requirements for fire protection
- Germanopoulos (1985): Pressure-dependent leakage model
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

import os

# Prevent BLAS thread oversubscription with multiprocessing workers.
#
# This script forks one Python worker per CPU core for parallel scenario
# generation. Each worker process would otherwise spawn its own internal
# BLAS / OpenMP / MKL thread pool (typically as many threads as the host
# has cores), so 32 workers × 32 BLAS threads = 1024 threads fighting for
# 32 physical cores. The scheduler thrashes and the result looks like
# ~10 % CPU usage on htop.
#
# These env vars MUST be set before ``import numpy`` so that the
# downstream BLAS library reads them at initialization time. ``setdefault``
# is used so that callers who explicitly want a different value (e.g. for
# benchmarking) can still override on the command line.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml

from wds.scenarios.library import scenario_list_hash
from wds.scenarios.scenario_spec import ScenarioSpec, canonical_json


# ---------------------------------------------------------------------------
# Temporal profile constants (tunable without hunting through function bodies)
# ---------------------------------------------------------------------------
# Fire fighting demand — 3-phase profile: ramp-up, sustained, knockdown.
# The knockdown tail is retained because firefighter arrival and suppression
# phase durations are documented in fire-service standards; the short ramp-up
# (not a step) is retained for PDA solver stability.
FIRE_RAMP_UP_HOURS = 0.5
FIRE_KNOCKDOWN_HOURS = 1.0
FIRE_KNOCKDOWN_END_MULT = 0.3  # multiplier at the end of the knockdown tail


# ---------------------------------------------------------------------------
# NetworkProfile: auto-derived network characteristics
# ---------------------------------------------------------------------------

@dataclass
class NetworkProfile:
    """All network-dependent parameters, derived from INP file.

    Computed once at startup from the WNTR network object.
    """

    # Topology
    n_junctions: int = 0
    n_pumps: int = 0
    n_tanks: int = 0
    n_reservoirs: int = 0

    # Demand (L/s)
    total_base_demand: float = 0.0
    mean_base_demand: float = 0.0
    pattern_peak_factor: float = 1.0
    pattern_min_factor: float = 1.0

    # Fire headroom (L/s): a reported diagnostic, set by main() from the
    # scenario config's fire.fire_headroom_lps.
    fire_headroom: float = 0.0

    # Baseline demand at t=0 (pattern-adjusted, L/s)
    baseline_demand_at_t0: float = 0.0

    @classmethod
    def from_network(cls, wn) -> "NetworkProfile":
        """Build profile from WNTR WaterNetworkModel.

        Parameters
        ----------
        wn : wntr.network.WaterNetworkModel
            Loaded network model.
        """
        # -- Junction demands (m3/s → L/s) --
        junction_ids = list(wn.junction_name_list)
        base_demands: Dict[str, float] = {}
        for jid in junction_ids:
            j = wn.get_node(jid)
            base_demands[jid] = float(j.base_demand) * 1000.0

        total_base = sum(base_demands.values())
        mean_base = total_base / len(base_demands) if base_demands else 0.0

        # -- Pattern analysis --
        patterns: Dict[str, List[float]] = {}
        peak_factor = 1.0
        min_factor = 1.0
        for name in wn.pattern_name_list:
            pat = wn.get_pattern(name)
            mults = list(pat.multipliers)
            patterns[name] = mults
            if mults:
                peak_factor = max(peak_factor, max(mults))
                min_factor = min(min_factor, min(mults))

        # -- Junction → pattern mapping (for baseline demand at t=0) --
        junction_patterns: Dict[str, str] = {}
        for jid in junction_ids:
            j = wn.get_node(jid)
            if j.demand_timeseries_list:
                pat = j.demand_timeseries_list[0].pattern
                if pat:
                    junction_patterns[jid] = pat.name

        # Baseline demand at t=0 (pattern-adjusted)
        baseline_demand_at_t0 = 0.0
        for jid in junction_ids:
            bd = base_demands.get(jid, 0.0)
            pid = junction_patterns.get(jid)
            mult = float(patterns[pid][0]) if pid and patterns.get(pid) else 1.0
            baseline_demand_at_t0 += max(0.0, bd * mult)

        return cls(
            n_junctions=len(junction_ids),
            n_pumps=len(wn.pump_name_list),
            n_tanks=len(wn.tank_name_list),
            n_reservoirs=len(wn.reservoir_name_list),
            total_base_demand=total_base,
            mean_base_demand=mean_base,
            pattern_peak_factor=peak_factor,
            pattern_min_factor=min_factor,
            baseline_demand_at_t0=baseline_demand_at_t0,
        )

    def summary(self) -> str:
        """Return a human-readable summary string."""
        lines = [
            f"NetworkProfile:",
            f"  Junctions: {self.n_junctions}, Pumps: {self.n_pumps}, "
            f"Tanks: {self.n_tanks}, Reservoirs: {self.n_reservoirs}",
            f"  Total base demand: {self.total_base_demand:.1f} L/s "
            f"(mean {self.mean_base_demand:.2f} L/s/junction)",
            f"  Pattern factors: peak={self.pattern_peak_factor:.3f}, "
            f"min={self.pattern_min_factor:.3f}",
            f"  Baseline demand (t=0): {self.baseline_demand_at_t0:.1f} L/s",
            f"  Fire headroom: {self.fire_headroom:.1f} L/s",
        ]
        return "\n".join(lines)


def load_fire_config(config_path: Path) -> Dict[str, Any]:
    """Load fire generation configuration from YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Fire config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Wildfire-water failure cascade scenario generator. "
            "Generates scenarios with fire fighting demand based on "
            "UCLA/Pierce et al. (2025) evidence from 9 major wildfires."
        )
    )

    parser.add_argument(
        "--config",
        default="data/scenario_configs/wildfire_generic.yaml",
        help=(
            "Path to YAML scenario config (defaults to "
            "data/scenario_configs/wildfire_generic.yaml — the network-agnostic "
            "wildfire template that ships with the repo). Override to "
            "experiment with alternative tier curricula or fire models."
        ),
    )
    parser.add_argument("--inp", default=None, help="EPANET INP path")
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory for scenario splits. If omitted, the YAML "
            "config's output.dir, else data/networks/<name>/scenarios for "
            "the INP's pinned network name."
        ),
    )
    parser.add_argument("--index-name", default="scenarios_index.json")
    parser.add_argument("--write-fire-manifest", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dt-minutes", type=int, default=60)
    parser.add_argument("--horizon-steps", type=int, default=24)
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument("--stress-count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-epanet-controls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-overrides", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Number of parallel worker processes for scenario generation. "
            "Default: os.cpu_count(). Set to 1 for serial execution "
            "(useful for debugging, profiling, or deterministic stack traces)."
        ),
    )

    args = parser.parse_args()

    # Load YAML config
    config: Dict[str, Any] = {}
    if args.config:
        config = load_fire_config(Path(args.config))

    # Apply config defaults (CLI args take precedence)
    gen_cfg = config.get("generation", {})
    if args.inp is None:
        args.inp = config.get("inp_path")
    if args.train_count == 5000:
        args.train_count = gen_cfg.get("n_train", 5000)
    if args.eval_count == 300:
        args.eval_count = gen_cfg.get("n_eval", 300)
    if args.stress_count == 300:
        args.stress_count = gen_cfg.get("n_stress", 300)
    if args.seed == 42:
        args.seed = gen_cfg.get("seed", 42)
    if args.dt_minutes == 60:
        args.dt_minutes = config.get("episode", {}).get("dt_minutes", 60)
    if args.horizon_steps == 24:
        args.horizon_steps = config.get("episode", {}).get("horizon_steps", 24)

    # Output directory resolution (in priority order):
    #   1. Explicit --output-dir on CLI (non-None)
    #   2. YAML config's output.dir field
    #   3. data/networks/<name>/scenarios for the pinned network name (below)
    cfg_out_dir = config.get("output", {}).get("dir", None)
    if args.output_dir is not None:
        pass  # explicit CLI value wins
    elif cfg_out_dir:
        args.output_dir = cfg_out_dir

    # Allow config to rename the eval split (e.g., "palisades" instead of "eval")
    eval_split_name = gen_cfg.get("eval_split_name", "eval")

    if args.inp is None:
        parser.error("--inp is required (either via CLI or config file)")

    inp_path = _resolve_inp_path(args.inp)
    if not inp_path.exists():
        raise FileNotFoundError(f"INP not found: {inp_path}")

    # Network pin: reject foreign INPs and foreign data/networks/ output dirs.
    from scripts.common import network_name_from_inp, _guard_network_path
    net = network_name_from_inp(inp_path)
    if args.output_dir is None:
        args.output_dir = str(Path("data") / "networks" / net / "scenarios")
        print(f"[*] Auto-derived output directory: {args.output_dir}")
    _guard_network_path(Path(args.output_dir), "--output-dir")

    out_root = Path(args.output_dir)
    fire_config = config.get("fire", {})

    # Load network data and build NetworkProfile
    print(f"[*] Loading network from {inp_path}")
    network_data = _load_network_data(inp_path)
    profile: NetworkProfile = network_data["profile"]

    # fire_headroom_lps is a reported diagnostic only, taken from the config
    # (onboard_network.py writes it).
    cfg_headroom = fire_config.get("fire_headroom_lps")
    if cfg_headroom is None:
        parser.error("fire.fire_headroom_lps is required in the scenario config "
                     "(onboard_network.py writes it)")
    profile.fire_headroom = float(cfg_headroom)
    network_data["fire_headroom_lps"] = float(cfg_headroom)

    # EVERY CONSUMER JUNCTION IS A HYDRANT SITE, AND THERE IS NO HYDRANT LIST:
    # every J-* junction may ignite and burn, and each burning one draws the
    # uniform fire_flow_per_node_lps.
    #
    # `hydrant_caps` has shape {junction_id: cap_lps}; the propagation event
    # filters on its MEMBERSHIP and does not read the values.
    _generic_cap = float(fire_config.get("max_flow_per_junction_lps", 40.0))
    _consumers = consumer_junctions(network_data["junction_ids"])
    if not _consumers:
        raise ValueError(
            f"{inp_path.stem}: no consumer (J-*) junctions found; refusing to "
            f"generate fire scenarios that could only land on assembly flanges."
        )
    if fire_config.get("capacity_hydrants"):
        raise ValueError("fire.capacity_hydrants is not supported (no hydrant "
                         "lists); every consumer junction draws fire_flow_per_node_lps")
    hydrant_caps = {j: _generic_cap for j in _consumers}
    network_data["hydrant_caps"] = hydrant_caps
    if config.get("hydrant_registry"):
        print("[!] scenario config carries a `hydrant_registry` block; it is "
              "IGNORED (no hydrant lists, all consumer junctions are hydrant sites)")
    print(f"[*] Hydrant sites: all {len(hydrant_caps)} consumer (J-*) junctions of "
          f"{len(network_data['junction_ids'])} total, uniform draw "
          f"{fire_config.get('fire_flow_per_node_lps')} L/s per burning junction")

    print(f"[*] {profile.summary()}")

    # The service-pressure floor is a flat constant
    # (``env.service_pressure_min_m``) read by the env directly from its
    # config. No per-junction threshold file is generated.

    # Generate splits
    splits = {
        "train": (args.train_count, 0),
        eval_split_name: (args.eval_count, 10000),
        "stress": (args.stress_count, 20000),
    }

    # Resolve worker count — cap by available memory to avoid OOM.
    from scripts.common import resolve_num_workers
    workers = resolve_num_workers(args.workers)

    for split, (count, offset) in splits.items():
        if count <= 0:
            print(f"[*] Skipping {split} (count=0)")
            continue
        if workers > 1:
            print(f"[*] Generating {count} {split} scenarios (workers={workers})...")
        else:
            print(f"[*] Generating {count} {split} scenarios (serial)...")
        specs, scenario_manifest, event_manifest, canonical_lines = _build_scenarios(
            split=split,
            count=count,
            base_seed=args.seed + offset,
            dt_minutes=args.dt_minutes,
            horizon_steps=args.horizon_steps,
            network_data=network_data,
            fire_config=fire_config,
            disable_controls=args.disable_epanet_controls,
            log_overrides=args.log_overrides,
            debug=args.debug,
            workers=workers,
        )

        split_dir = out_root / split
        # Fast write path: specs were canonicalized in parallel inside the
        # workers, so the main process just persists the pre-built lines.
        _write_scenarios_precanonical(
            split_dir, canonical_lines, specs, index_name=args.index_name,
        )

        if args.write_fire_manifest:
            _write_csv(split_dir / "fire_manifest.csv", scenario_manifest)
            _write_csv(split_dir / "fire_events.csv", event_manifest)

        # Print tier statistics
        _print_tier_stats(scenario_manifest, split)

    print(f"\nOK: wrote scenarios to {out_root}")


def consumer_junctions(junction_ids: Iterable[str]) -> List[str]:
    """The consumer (service) junctions -- every one of which is a hydrant site.

    There is no hydrant list. Fire may be demanded at ANY consumer junction,
    and each burning one draws the uniform ``fire_flow_per_node_lps``; there
    are no per-node fire-flow certificates.

    The rule is the repo's standard one -- ``scripts.eps.real_junctions``.
    Everything excluded is an ASSEMBLY FLANGE
    (``I-AV-*`` / ``O-AV-*`` / ``I-V-*`` / ``O-V-*`` / ``I-Pump-*``) or an
    installer split node (``MA_*`` / ``MB_*``), never a service point; none of
    them carries a ``J-`` name, so the one prefix test excludes them all.

    TWO TRAPS -- do not "improve" this into an elevation test, and do not read
    demand as evidence of service:

    * An ELEVATION test is NOT equivalent. Flanges are not at a fictitious
      elevation 0: morganfield's 5 sit at 105.0-144.3 m, i.e. ordinary
      elevations.
    * The flanges DO carry demand (4.1 % of base on morganfield) because
      ``demand.allocate_all_junctions: true`` spreads demand by pipe LENGTH
      without distinguishing service points from flanges. That is an artifact,
      not evidence that anyone is served there.
    """
    return [j for j in junction_ids if str(j).startswith("J-")]


def _load_network_data(inp_path: Path) -> Dict[str, Any]:
    """Load network topology and demand data using WNTR.

    Builds a ``NetworkProfile`` from the INP file and also extracts
    scenario-generation-specific data (junction ids, node coordinates)
    that the profile doesn't carry.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))

    # Build NetworkProfile (auto-derives demands and the t=0 baseline)
    profile = NetworkProfile.from_network(wn)

    # Scenario-generation-specific data not in the profile
    junction_ids = list(wn.junction_name_list)

    # Node coordinates in METRES, for the geographic fire-propagation model.
    # KYPIPE ships these models with `[OPTIONS] UNITS GPM`, so [COORDINATES] are
    # in FEET -- verified against [PIPES] LENGTH, where
    # median(length_m / coord_distance) = 0.3048 to four decimals. Converting
    # here means the spread rate can be specified in real m/h.
    #
    # Geography is NOT interchangeable with pipe adjacency here: hop count
    # correlates only weakly with euclidean distance, and a single pipe hop can
    # span tens of metres to kilometres. A wildfire spreads over ground, so the
    # propagation model uses coordinates, not the pipe graph.
    _FT_TO_M = 0.3048
    coordinates: Dict[str, Tuple[float, float]] = {}
    for jid in junction_ids:
        c = getattr(wn.get_node(jid), "coordinates", None)
        if c is None:
            continue
        coordinates[jid] = (float(c[0]) * _FT_TO_M, float(c[1]) * _FT_TO_M)

    return {
        "coordinates": coordinates,
        # NetworkProfile (the authoritative source for all derived quantities)
        "profile": profile,
        # Scenario-generation-specific fields
        "junction_ids": junction_ids,
        # Convenience alias from profile (avoids breaking downstream code);
        # main() adds "fire_headroom_lps" from the scenario config.
        "baseline_demand_lps": profile.baseline_demand_at_t0,
    }


def _build_scenarios(
    *,
    split: str,
    count: int,
    base_seed: int,
    dt_minutes: int,
    horizon_steps: int,
    network_data: Dict[str, Any],
    fire_config: Dict[str, Any],
    disable_controls: bool,
    log_overrides: bool,
    debug: bool,
    workers: int = 1,
) -> Tuple[List[ScenarioSpec], List[dict], List[dict], List[str]]:
    """Build scenarios with unified fire event model.

    Returns ``(specs, scenario_manifest, event_manifest, canonical_lines)``.
    ``canonical_lines`` holds the pre-canonicalized JSONL strings (one per
    spec, in order), computed in parallel inside the worker processes so
    the main-process write step can skip the serial ``canonical_json``
    pass. Each spec in ``specs`` already has its ``scenario_hash`` field
    populated.
    """
    specs: List[ScenarioSpec] = []
    scenario_manifest: List[dict] = []
    event_manifest: List[dict] = []
    canonical_lines: List[str] = []

    # Extract config parameters
    damage_fraction_range = fire_config.get("damage_fraction_range", [0.2, 0.8])

    # Delay parameters read as hours.
    _damage_delay_hours = fire_config.get("damage_onset_delay_hours", [1, 3])
    duration_range_hours = fire_config.get("duration_range_hours", [4, 14])
    # Start range: auto-derive if not specified, ensuring fires have at least
    # min_fire_duration_hours of episode remaining when they start.
    episode_hours = horizon_steps * dt_minutes / 60.0
    if "start_range_hours" in fire_config:
        start_range_hours = fire_config["start_range_hours"]
    else:
        min_fire_dur = fire_config.get("min_fire_duration_hours", 8)
        start_range_hours = [0, max(0, episode_hours - min_fire_dur)]

    # Severity tier configuration
    tier_distribution = fire_config.get("tier_distribution", [0.50, 0.35, 0.15])
    tier_overrides = fire_config.get("tier_overrides", {
        1: {"n_events_range": [1, 2]},
        2: {"n_events_range": [2, 4]},
        3: {"n_events_range": [3, 5]},
    })

    # Convert config string keys to int
    tier_overrides = {int(k): v for k, v in tier_overrides.items()}

    # PDD delivery parameters
    delivery = fire_config.get("delivery", {})
    required_pressure_m = delivery.get("required_pressure_m", 20.0)
    minimum_pressure_m = delivery.get("minimum_pressure_m", 0.1)
    pressure_exponent = delivery.get("pressure_exponent", 0.5)

    # Vulnerability-weighted sampling is not supported; requesting it is a
    # hard error rather than silent uniform sampling.
    if fire_config.get("seed_selection") == "vulnerability_weighted":
        raise ValueError(
            "seed_selection='vulnerability_weighted' is not supported. Fire "
            "ignitions are sampled uniformly at random from the consumer "
            "junctions. Delete the `seed_selection` (and any "
            "`vulnerability_bias`) key from your scenario config."
        )

    # Convert duration/start from hours to steps
    steps_per_hour = 60.0 / dt_minutes
    duration_range_steps = [
        int(duration_range_hours[0] * steps_per_hour),
        int(duration_range_hours[1] * steps_per_hour)
    ]
    start_range_steps = [
        int(start_range_hours[0] * steps_per_hour),
        int(start_range_hours[1] * steps_per_hour)
    ]

    # Convert delay parameters from hours to steps.
    # At dt=60: steps_per_hour=1, so [1,3] hours → [1,3] steps (identical).
    damage_onset_delay_range = [
        max(1, int(_damage_delay_hours[0] * steps_per_hour)),
        max(1, int(_damage_delay_hours[1] * steps_per_hour)),
    ]

    # ------------------------------------------------------------------
    # Bundle all derived constants into a dict so the per-scenario
    # worker can be a picklable, argument-driven function (enabling
    # parallel generation via ProcessPoolExecutor).
    # ------------------------------------------------------------------
    derived = {
        "damage_fraction_range": damage_fraction_range,
        "hydrant_caps": network_data.get("hydrant_caps", {}),
        "tier_distribution": tier_distribution,
        "tier_overrides": tier_overrides,
        "required_pressure_m": required_pressure_m,
        "minimum_pressure_m": minimum_pressure_m,
        "pressure_exponent": pressure_exponent,
        "duration_range_steps": duration_range_steps,
        "start_range_steps": start_range_steps,
        "damage_onset_delay_range": damage_onset_delay_range,
        # --- fire propagation model ---
        # Every fire ignites ONE consumer node and spreads a circular front
        # outward at `spread_rate_m_per_h`, every burning node drawing the
        # same `fire_flow_per_node_lps`. `fire.model` is not read: propagation
        # is the only model.
        "fire_flow_per_node_lps": float(
            fire_config.get("fire_flow_per_node_lps", FIRE_FLOW_500GPM_LPS)),
        "spread_rate_m_per_h": float(
            fire_config.get("spread_rate_m_per_h", DEFAULT_SPREAD_RATE_M_PER_H)),
        "max_affected_nodes": int(
            fire_config.get("max_affected_nodes", DEFAULT_MAX_AFFECTED_NODES)),
        "max_radius_m": (
            float(fire_config["max_radius_m"])
            if fire_config.get("max_radius_m") is not None else None),
    }

    worker_kwargs = dict(
        split=split,
        base_seed=base_seed,
        dt_minutes=dt_minutes,
        horizon_steps=horizon_steps,
        network_data=network_data,
        derived=derived,
        disable_controls=disable_controls,
        log_overrides=log_overrides,
        debug=debug,
    )

    if workers > 1 and count > 1:
        # Parallel path: use an initializer to stash the shared state in
        # each worker's globals (avoids re-pickling network_data on every
        # task). On Linux the default 'fork' start method makes this
        # essentially zero-cost; on other platforms it's still dominated
        # by per-scenario compute, not serialization.
        #
        # Chunksize tuning: each returned ScenarioSpec carries a large
        # nested dict (per_step_requested_lps, ~50-100 KB pickled at
        # dt=5/horizon=288), so the main-process unpickle loop can
        # become the bottleneck with small chunks. We aim for ~2 chunks
        # per worker (enough for load balancing, few enough to amortize
        # IPC), with a floor of 32 to avoid queue contention when the
        # per-scenario compute is very fast.
        #
        # Override via the SCENARIO_GEN_CHUNKSIZE env var if needed.
        env_chunksize = os.environ.get("SCENARIO_GEN_CHUNKSIZE")
        if env_chunksize:
            chunksize = max(1, int(env_chunksize))
        else:
            chunksize = max(32, count // (workers * 2))
        print(f"    (chunksize={chunksize}, ~{count // chunksize} chunks)")
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(worker_kwargs,),
        ) as pool:
            results = list(
                pool.map(_build_one_scenario_idx, range(count), chunksize=chunksize)
            )
    else:
        # Serial path (workers=1 or count=1).
        results = [
            _build_one_scenario(idx=idx, **worker_kwargs)
            for idx in range(count)
        ]

    for spec, manifest_row, event_rows, canonical_line in results:
        specs.append(spec)
        scenario_manifest.append(manifest_row)
        event_manifest.extend(event_rows)
        canonical_lines.append(canonical_line)

    return specs, scenario_manifest, event_manifest, canonical_lines


# ---------------------------------------------------------------------------
# Parallel scenario generation: worker state + task dispatch
# ---------------------------------------------------------------------------

# Populated in each worker process by _worker_init; read by
# _build_one_scenario_idx. Using a module-level dict lets us avoid
# re-pickling the ~MB-sized network_data for every submitted task.
_WORKER_STATE: Dict[str, Any] = {}


def _worker_init(state: Dict[str, Any]) -> None:
    """ProcessPoolExecutor initializer — stash shared state in worker globals."""
    global _WORKER_STATE
    _WORKER_STATE = state


def _build_one_scenario_idx(idx: int) -> Tuple[ScenarioSpec, dict, List[dict], str]:
    """Worker entry point — pulls shared state from module globals."""
    return _build_one_scenario(idx=idx, **_WORKER_STATE)


def _build_one_scenario(
    *,
    idx: int,
    split: str,
    base_seed: int,
    dt_minutes: int,
    horizon_steps: int,
    network_data: Dict[str, Any],
    derived: Dict[str, Any],
    disable_controls: bool,
    log_overrides: bool,
    debug: bool,
) -> Tuple[ScenarioSpec, dict, List[dict], str]:
    """Build a single scenario.

    Pure function of (idx, read-only state). Called either serially from
    ``_build_scenarios`` or in parallel from worker processes. All derived
    constants are pre-computed in ``_build_scenarios`` and passed via
    ``derived`` so this function does not duplicate config parsing logic.

    Returns
    -------
    (spec, manifest_row, event_rows)
        ``spec`` is a ``ScenarioSpec``, ``manifest_row`` is the
        scenario-level manifest dict, and ``event_rows`` is the list of
        per-event manifest dicts for this scenario.
    """
    # Unpack network data
    junction_ids = network_data["junction_ids"]
    baseline_demand_lps = network_data["baseline_demand_lps"]
    fire_headroom_lps = network_data["fire_headroom_lps"]

    # Unpack derived constants
    damage_fraction_range = derived["damage_fraction_range"]
    hydrant_caps: Dict[str, float] = derived.get("hydrant_caps", {}) or {}
    tier_distribution = derived["tier_distribution"]
    tier_overrides = derived["tier_overrides"]
    required_pressure_m = derived["required_pressure_m"]
    minimum_pressure_m = derived["minimum_pressure_m"]
    pressure_exponent = derived["pressure_exponent"]
    duration_range_steps = derived["duration_range_steps"]
    start_range_steps = derived["start_range_steps"]
    damage_onset_delay_range = derived["damage_onset_delay_range"]

    scenario_id = f"{split}_{idx:05d}"
    seed = base_seed + idx
    rng = np.random.default_rng(seed)

    # -----------------------------------------------------------------
    # FIRE GENERATION -- ignition, spread, uniform per-node draw.
    #
    # A fire IGNITES at one consumer junction and SPREADS OUTWARD; every
    # consumer junction the front reaches draws the SAME fire_flow_per_node_lps
    # (default 500 US gpm). The peak is therefore n_burning x per-node flow --
    # determined by the physics, not fitted to a target.
    #
    # Fire size is set by the spread physics and bounded by
    # max_affected_nodes, which the severity tier scales. It must not be sized
    # from fire_headroom_lps: headroom is SUPPLY-side (pump capacity + tank
    # rate - baseline demand) and says nothing about network load.
    # -----------------------------------------------------------------
    tier = _sample_tier(rng, tier_distribution)
    tier_config = tier_overrides.get(tier, {})
    n_events_range = tier_config.get("n_events_range", [1, 1])
    n_events = int(rng.integers(n_events_range[0], n_events_range[1] + 1))

    # Severity scales the SIZE OF THE FIRE (how many junctions it reaches),
    # the only lever once the per-node draw is fixed.
    max_affected_nodes = int(
        tier_config.get("max_affected_nodes", derived["max_affected_nodes"])
    )

    events = [
        _generate_propagation_event(
            rng=rng,
            event_idx=e_idx,
            junction_ids=junction_ids,
            coordinates=network_data.get("coordinates", {}),
            hydrant_caps=hydrant_caps,
            damage_fraction_range=tier_config.get(
                "damage_fraction_range", damage_fraction_range),
            damage_onset_delay_range=damage_onset_delay_range,
            duration_range_steps=duration_range_steps,
            start_range_steps=start_range_steps,
            horizon_steps=horizon_steps,
            dt_minutes=dt_minutes,
            fire_flow_per_node_lps=derived["fire_flow_per_node_lps"],
            spread_rate_m_per_h=derived["spread_rate_m_per_h"],
            max_affected_nodes=max_affected_nodes,
            max_radius_m=derived.get("max_radius_m"),
        )
        for e_idx in range(n_events)
    ]

    fire_request_by_step: Dict[int, Dict[str, float]] = {}
    for e in events:
        _add_event_demand(fire_request_by_step, e, horizon_steps, dt_minutes,
                          per_node_ignition=False)
    actual_peak_lps = max(
        (sum(fire_request_by_step.get(step, {}).values()) for step in range(horizon_steps)),
        default=0.0,
    )
    fire_ratio = actual_peak_lps / max(1.0, fire_headroom_lps)
    n_selected_hydrants = sum(len(e["fire_demand_by_j"]) for e in events)
    event_meta = [_event_metadata(e) for e in events]

    # -----------------------------------------------------------------
    # Build scenario spec
    # -----------------------------------------------------------------
    # All pumps remain available — supply-side failures out of scope.

    bursts = _events_to_bursts(
        events, horizon_steps, dt_minutes,
        required_pressure_m=required_pressure_m,
        minimum_pressure_m=minimum_pressure_m,
        pressure_exponent=pressure_exponent,
    )

    fire = {
        "mode": "bursts",
        "model": "pressure_limited",
        "profile": "cascade",
        "bursts": bursts,
        "delivery": {
            "type": "pdd",
            "required_pressure_m": float(required_pressure_m),
            "minimum_pressure_m": float(minimum_pressure_m),
            "pressure_exponent": float(pressure_exponent),
        },
        "objective": {
            "type": "pressure",
            "aggregation": "sum_weighted_deficit",
        },
        "metadata": {
            "tier": tier,
            "n_events": n_events,
            "events": event_meta,
            "fire_model": "propagation",
            "fire_flow_per_node_lps": float(derived["fire_flow_per_node_lps"]),
            "spread_rate_m_per_h": float(derived["spread_rate_m_per_h"]),
            "max_affected_nodes": int(max_affected_nodes),
            "n_burning_junctions": int(n_selected_hydrants),
            "peak_fire_demand_lps": float(actual_peak_lps),
            "realized_peak_fire_flow_lps": float(actual_peak_lps),
            # Diagnostics only. fire_headroom_lps is the config's
            # fire.fire_headroom_lps and sizes nothing. `fire_ratio` is
            # peak/headroom, likewise diagnostic.
            "fire_headroom_lps": float(fire_headroom_lps),
            "fire_ratio": float(fire_ratio),
            "scaling_method": "propagation",
        },
    }

    demand = {"type": "none"}
    controls = {
        "disable_epanet_controls": disable_controls,
        "log_overrides": log_overrides,
    }

    spec_nohash = ScenarioSpec(
        scenario_id=scenario_id,
        seed=seed,
        dt_minutes=dt_minutes,
        horizon_steps=horizon_steps,
        demand=demand,
        fire=fire,
        controls=controls,
    )

    # Canonicalize in the worker process (parallel) rather than serially in
    # the main process at write time. At dt=5 /
    # horizon=288 each per_step_requested_lps dict holds ~6000 floats
    # that canonical_json() walks via _normalize_value; doing this for
    # 5000 specs serially costs 2+ minutes of single-core time.
    spec, canonical_line = _canonicalize_spec(spec_nohash)

    # Scenario manifest row
    manifest_row = {
        "scenario_id": scenario_id,
        "seed": seed,
        "tier": tier,
        "n_events": n_events,
        "peak_fire_demand_lps": float(actual_peak_lps),
        "baseline_demand_lps": float(baseline_demand_lps),
        "fire_headroom_lps": float(fire_headroom_lps),
        "fire_ratio": float(fire_ratio),
        "fire_flow_per_node_lps": float(derived["fire_flow_per_node_lps"]),
        "spread_rate_m_per_h": float(derived["spread_rate_m_per_h"]),
        "n_burning_junctions": int(n_selected_hydrants),
        "event_windows": ";".join([f"{e['start_step']}-{e['start_step']+e['duration_steps']}" for e in events]),
        "event_junction_counts": ";".join([str(len(e['fire_demand_by_j'])) for e in events]),
        "event_reached_radius_m": ";".join([f"{e['reached_radius_m']:.0f}" for e in events]),
    }

    # Event manifest rows: the event metadata minus its per-node ignition steps.
    event_rows: List[dict] = [
        {"scenario_id": scenario_id, "seed": seed, "tier": tier, "event_idx": e_idx,
         **{k: v for k, v in m.items() if k != "ignition_step_by_j"}}
        for e_idx, m in enumerate(event_meta)
    ]

    if debug and idx < 3:
        print(f"[DEBUG] {scenario_id} tier={tier} events={n_events} "
              f"burning={n_selected_hydrants} peak={actual_peak_lps:.1f}L/s")

    return spec, manifest_row, event_rows, canonical_line


def _write_scenarios_precanonical(
    split_dir: Path,
    canonical_lines: List[str],
    specs: List[ScenarioSpec],
    *,
    index_name: str,
) -> None:
    """Fast write path: persist pre-canonicalized JSONL lines directly.

    Writes one ``canonical_json(spec.to_dict(include_hash=True))`` line per
    spec, computed earlier in the workers (that call is the serial
    bottleneck for dt=5 / horizon=288), and the index
    ``{scenario_id: {line, hash}}`` plus ``__meta__ {count, list_hash}``.
    Each spec is expected to already have its ``scenario_hash`` populated.
    """
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    scenarios_path = split_dir / "scenarios.jsonl"
    scenarios_path.write_text(
        "\n".join(canonical_lines) + ("\n" if canonical_lines else "")
    )

    index: Dict[str, Any] = {
        spec.scenario_id: {"line": i, "hash": spec.scenario_hash}
        for i, spec in enumerate(specs)
    }
    # Compute list_hash without re-canonicalizing — the per-spec hashes
    # are already populated by _canonicalize_spec.
    index["__meta__"] = {"count": len(specs), "list_hash": scenario_list_hash(specs)}

    index_path = split_dir / index_name
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True))


def _canonicalize_spec(spec: ScenarioSpec) -> Tuple[ScenarioSpec, str]:
    """Compute scenario_hash and canonical JSONL line for a spec.

    Returns (spec_with_hash_populated, canonical_jsonl_line).

    This does the canonicalization that would otherwise run serially in
    the main process at write time (``canonical_json`` walks every nested
    float in the spec via ``_normalize_value``, which costs ~1 microsecond
    per float and becomes the bottleneck at dt=5 / horizon=288). By doing
    it here inside the per-scenario worker, the cost is parallelized
    across all worker processes.

    The two ``canonical_json`` calls are intentional: ``spec.hash()``
    canonicalizes the spec-without-hash to compute the scenario_hash, and
    then the final JSONL line includes that hash so a reader can verify it.
    No shortcut string-splicing is used because the canonical form is
    sensitive to key ordering.
    """
    # ScenarioSpec is @dataclass(frozen=True), so replace() builds a new
    # instance with scenario_hash populated.
    spec = replace(spec, scenario_hash=spec.hash())
    return spec, canonical_json(spec.to_dict(include_hash=True))


def _sample_tier(rng: np.random.Generator, distribution: List[float]) -> int:
    """Sample severity tier from distribution (supports any number of tiers)."""
    p = np.array(distribution, dtype=float)
    p = p / p.sum()  # Normalize
    tiers = list(range(1, len(p) + 1))  # [1, 2, 3] or [1, 2, 3, 4] etc.
    return int(rng.choice(tiers, p=p))


#: 500 US gpm, the ISO/AWWA minimum residential fire flow, in L/s.
FIRE_FLOW_500GPM_LPS = 31.5451
#: Default outward rate of the fire front, metres/hour.
DEFAULT_SPREAD_RATE_M_PER_H = 150.0
#: Default hard cap on how many consumer junctions one event may ignite.
DEFAULT_MAX_AFFECTED_NODES = 8


def _generate_propagation_event(
    *,
    rng: np.random.Generator,
    event_idx: int,
    junction_ids: List[str],
    coordinates: Dict[str, Tuple[float, float]],
    hydrant_caps: Dict[str, float],
    damage_fraction_range: List[float],
    damage_onset_delay_range: List[int],
    duration_range_steps: List[int],
    start_range_steps: List[int],
    horizon_steps: int,
    dt_minutes: int,
    fire_flow_per_node_lps: float,
    spread_rate_m_per_h: float,
    max_affected_nodes: int,
    max_radius_m: Optional[float],
) -> Dict[str, Any]:
    """A fire that IGNITES AT ONE NODE and SPREADS OUTWARD over time.

    The model, deliberately simple:

    * one consumer junction ignites at ``start_step``;
    * a circular front expands from it at ``spread_rate_m_per_h``;
    * a consumer junction joins the fire the first step the front reaches it,
      i.e. at ``ceil(distance / rate)`` after ignition;
    * **every** burning node draws the SAME ``fire_flow_per_node_lps``
      (default 500 US gpm = 31.5451 L/s), so the total is simply
      ``n_burning(t) x fire_flow_per_node_lps`` and grows as the cluster grows.

    Spread is GEOGRAPHIC -- straight-line distance over ground between node
    coordinates -- not over the pipe graph. Fire does not travel along mains.
    See ``_load_network_data`` for why the two are not interchangeable.

    Only CONSUMER junctions can burn: assembly flanges and installer split
    nodes are not places where anything is on fire.

    Two independent brakes bound the event, whichever binds first:
    ``max_affected_nodes`` and (optionally) ``max_radius_m``. They matter
    because node density varies enormously between networks.
    """
    burnable = [j for j in junction_ids if j in hydrant_caps and j in coordinates]
    if not burnable:
        raise ValueError(
            "propagation fire model: no consumer junction has coordinates; "
            "cannot place a geographic fire."
        )

    ignition = str(rng.choice(burnable))
    ox, oy = coordinates[ignition]

    start_step = int(rng.integers(
        start_range_steps[0], min(start_range_steps[1], horizon_steps - 2) + 1
    ))
    max_duration = horizon_steps - start_step
    duration_steps = int(rng.integers(
        min(duration_range_steps[0], max_duration),
        min(duration_range_steps[1], max_duration) + 1,
    ))

    # Distance from ignition to every burnable node, and the step its front
    # arrives. steps_per_hour converts the rate into metres-per-step.
    sph = max(1.0, 60.0 / float(dt_minutes))
    rate_m_per_step = float(spread_rate_m_per_h) / sph

    reachable: List[Tuple[float, str]] = []
    for jid in burnable:
        x, y = coordinates[jid]
        d = float(np.hypot(x - ox, y - oy))
        if max_radius_m is not None and d > float(max_radius_m):
            continue
        reachable.append((d, jid))
    reachable.sort(key=lambda t: (t[0], t[1]))   # deterministic ties

    if max_affected_nodes > 0:
        reachable = reachable[: int(max_affected_nodes)]

    fire_demand_by_j: Dict[str, float] = {}
    ignition_step_by_j: Dict[str, int] = {}
    for d, jid in reachable:
        # Ignition node burns from step 0 of the event; others when reached.
        offset = 0 if d <= 0.0 else int(np.ceil(d / max(rate_m_per_step, 1e-9)))
        if offset >= duration_steps:
            continue                      # front never gets there before knockdown
        fire_demand_by_j[jid] = float(fire_flow_per_node_lps)
        ignition_step_by_j[jid] = start_step + offset

    # Defensive: the ignition node (distance 0) always burns.
    if not fire_demand_by_j:
        fire_demand_by_j[ignition] = float(fire_flow_per_node_lps)
        ignition_step_by_j[ignition] = start_step

    burning = sorted(fire_demand_by_j)
    reached_radius_m = max(
        (float(np.hypot(coordinates[j][0] - ox, coordinates[j][1] - oy)) for j in burning),
        default=0.0,
    )

    # Structural damage leakage is not modelled. The env sums fire and leakage
    # into ONE per-junction scalar and labels the total "fire"
    # (fire_injected_total_lps, fire_flow_served_ratio), so with leakage
    # "500 gpm per affected node" would not be literally what the scenario
    # asks for. The two damage draws stay: they sit in the per-event RNG
    # stream and are written out as metadata.
    damage_fraction = float(rng.uniform(damage_fraction_range[0], damage_fraction_range[1]))
    damage_onset_delay = int(rng.integers(
        damage_onset_delay_range[0], damage_onset_delay_range[1] + 1
    ))

    peak_fire = float(sum(fire_demand_by_j.values()))
    return {
        "event_idx": int(event_idx),
        "event_type": "fire_propagation",
        "ignition_junction": ignition,
        "footprint_junctions": burning,
        "hydrant_junctions": burning,      # every burning node draws fire flow
        "fire_demand_by_j": fire_demand_by_j,
        "ignition_step_by_j": ignition_step_by_j,
        "damage_fraction": damage_fraction,
        "damage_onset_delay": damage_onset_delay,
        "start_step": start_step,
        "duration_steps": duration_steps,
        "spread_rate_m_per_h": float(spread_rate_m_per_h),
        "reached_radius_m": reached_radius_m,
        "flow_per_junction_lps": float(fire_flow_per_node_lps),
        "peak_fire_demand_lps": peak_fire,
        "peak_leakage_demand_lps": 0.0,
        "peak_total_demand_lps": peak_fire,
    }


def _fire_mult_at_step(rel_step: int, duration: int, sph: int) -> float:
    """Compute fire fighting demand multiplier for a relative step.

    Three-phase temporal profile:
      Ramp-up:   first FIRE_RAMP_UP_HOURS, linear 0.0 -> 1.0
      Sustained: middle, constant 1.0
      Knockdown: last FIRE_KNOCKDOWN_HOURS, linear 1.0 -> FIRE_KNOCKDOWN_END_MULT

    Phase durations are defined in physical hours and scaled by ``sph``
    (steps-per-hour = 60 / dt_minutes) so the ramp/knockdown durations in
    minutes stay constant across dt_minutes.

    Duration-allocation rules (priority: knockdown > ramp > sustained):
      duration_h >= ramp + knockdown (1.5 h):  normal 3-phase profile.
      ramp <= duration_h < 1.5 h:              knockdown = min(1.0, 0.5*duration_h)
                                                ramp = duration_h - knockdown
                                                sustained may be empty.
      duration_h < ramp (0.5 h):               pure triangle, linear up to 1.0
                                                at the midpoint, linear down to
                                                FIRE_KNOCKDOWN_END_MULT at the end.
    """
    if rel_step < 0 or rel_step >= duration:
        return 0.0

    t = rel_step / float(sph)                 # physical time since event start, hours
    duration_h = duration / float(sph)        # event duration, hours
    end_mult = FIRE_KNOCKDOWN_END_MULT

    # Edge case: event shorter than the ramp -> pure triangle, peak at midpoint.
    # 0 <= t < duration_h below, so every divisor is positive and frac is in [0, 1).
    if duration_h < FIRE_RAMP_UP_HOURS:
        mid = duration_h / 2.0
        if t <= mid:
            return t / mid                    # 0.0 -> 1.0
        tail = duration_h - mid
        frac = (t - mid) / tail
        return 1.0 - frac * (1.0 - end_mult)  # 1.0 -> end_mult

    # Short fire: re-allocate phases (knockdown gets priority).
    if duration_h < FIRE_RAMP_UP_HOURS + FIRE_KNOCKDOWN_HOURS:
        knockdown_h = min(FIRE_KNOCKDOWN_HOURS, duration_h / 2.0)
        ramp_h = duration_h - knockdown_h
    else:
        ramp_h = FIRE_RAMP_UP_HOURS
        knockdown_h = FIRE_KNOCKDOWN_HOURS

    knockdown_start_h = duration_h - knockdown_h

    if t >= knockdown_start_h:
        # Linear from 1.0 at knockdown_start_h to end_mult at duration_h.
        frac = (t - knockdown_start_h) / knockdown_h
        return 1.0 - frac * (1.0 - end_mult)

    if t < ramp_h:
        # Linear from 0.0 at t=0 to 1.0 at t=ramp_h.
        return t / ramp_h

    return 1.0  # sustained


def _add_event_demand(
    result: Dict[int, Dict[str, float]],
    event: Dict[str, Any],
    horizon_steps: int,
    dt_minutes: int = 60,
    *,
    per_node_ignition: bool = True,
) -> Dict[int, Dict[str, float]]:
    """Add one event's fire fighting demand into ``result[step][junction]``.

    Phase durations scale with dt_minutes so physical ramp/knockdown times
    are constant across timesteps. Profile per burning junction (3-phase):
      0 .. FIRE_RAMP_UP_HOURS:               linear 0.0 -> 1.0 x peak
      FIRE_RAMP_UP_HOURS .. (end - FIRE_KNOCKDOWN_HOURS):  1.0 x peak
      last FIRE_KNOCKDOWN_HOURS:             linear 1.0 -> FIRE_KNOCKDOWN_END_MULT
      beyond end:                            0.0

    Every step in ``range(horizon_steps)`` gets a row (empty if nothing
    burns). Folding all events into one dict with ``per_node_ignition=False``
    gives the cross-event aggregate behind the metadata peak, which ramps
    every node from the EVENT start; a fresh dict per event with the default
    gives that burst's own request. Storing only its own contribution per
    burst avoids double-counting where events share junctions: the
    environment sums across bursts to get the aggregate.
    """
    sph = max(1, int(60.0 / dt_minutes))  # steps per hour
    t_start = event["start_step"]
    t_end = t_start + event["duration_steps"]

    # PER-NODE IGNITION. Under the propagation model each node joins the
    # fire when the front reaches it, so its ramp is measured from ITS OWN
    # ignition step, not from the event start -- that is what makes the
    # cluster grow over time instead of switching on at once. The event
    # still ends together at t_end (one knockdown for the whole fire).
    # Without `ignition_step_by_j` every node falls back to t_start.
    ignition_by_j: Dict[str, int] = {}
    if per_node_ignition:
        ignition_by_j = event.get("ignition_step_by_j") or {}
    for step in range(horizon_steps):
        row = result.setdefault(step, {})
        if t_start <= step < t_end:
            for jid, val in event["fire_demand_by_j"].items():
                j_start = int(ignition_by_j.get(jid, t_start))
                if step < j_start:
                    continue              # front has not arrived yet
                j_duration = max(1, t_end - j_start)
                fire_mult = _fire_mult_at_step(step - j_start, j_duration, sph)
                row[jid] = row.get(jid, 0.0) + val * fire_mult

    return result


def _events_to_bursts(
    events: List[Dict[str, Any]],
    horizon_steps: int,
    dt_minutes: int = 60,
    required_pressure_m: float = 20.0,
    minimum_pressure_m: float = 0.1,
    pressure_exponent: float = 0.5,
) -> List[Dict[str, Any]]:
    """Convert events to burst format for the environment.

    Each burst stores per_step_requested_lps containing only THIS event's
    demand contribution.  The environment sums across active bursts at each
    step, producing the correct aggregate without double-counting at shared
    junctions.
    """
    bursts = []

    for event in events:
        t_start = event["start_step"]
        duration = event["duration_steps"]
        delay = event["damage_onset_delay"]
        footprint = event["footprint_junctions"]
        hydrant = event["hydrant_junctions"]

        per_step_demand = {
            s: d for s, d in _add_event_demand({}, event, horizon_steps, dt_minutes).items() if d
        }

        burst = {
            "burst_id": f"e{event['event_idx']:02d}",
            "event_type": "fire_cascade",
            "junction_ids": footprint,
            "hydrant_junction_ids": hydrant,
            "t_start_step": t_start,
            # t_end_step spans the horizon, but the per-step profile is
            # authoritative (it ends at fire_fighting_end_step).
            "t_end_step": horizon_steps,
            "fire_fighting_end_step": t_start + duration,
            "damage_onset_delay": delay,
            "per_step_requested_lps": per_step_demand,
            "requested_lps_by_junction": {
                jid: event["fire_demand_by_j"].get(jid, 0.0)
                for jid in footprint
            },
            "requested_total_lps": event["peak_total_demand_lps"],
            "magnitude": {
                "flow_per_junction_lps": event.get("flow_per_junction_lps", 0.0),
                "damage_fraction": event["damage_fraction"],
            },
            "objective": {
                "type": "pressure",
                "required_pressure_m": float(required_pressure_m),
                "minimum_pressure_m": float(minimum_pressure_m),
                "pressure_exponent": float(pressure_exponent),
            },
        }
        bursts.append(burst)

    return bursts


def _event_metadata(event: Dict[str, Any]) -> Dict[str, Any]:
    """Extract metadata from a propagation event for storage."""
    return {
        "ignition_junction": event["ignition_junction"],
        "n_burning_junctions": len(event["fire_demand_by_j"]),
        "reached_radius_m": float(event["reached_radius_m"]),
        "spread_rate_m_per_h": float(event["spread_rate_m_per_h"]),
        "ignition_step_by_j": dict(event.get("ignition_step_by_j") or {}),
        "flow_per_junction_lps": event.get("flow_per_junction_lps", 0.0),
        "damage_fraction": event["damage_fraction"],
        "start_step": event["start_step"],
        "duration_steps": event["duration_steps"],
        "peak_fire_demand_lps": event["peak_fire_demand_lps"],
        "peak_leakage_demand_lps": event["peak_leakage_demand_lps"],
        "peak_total_demand_lps": event["peak_total_demand_lps"],
    }


def _print_tier_stats(manifest: List[dict], split: str) -> None:
    """Print tier distribution and statistics."""
    if not manifest:
        return

    tier_names = {1: "Manageable", 2: "Stressful", 3: "Overwhelming"}
    print(f"\n  {split} tier distribution:")
    # Discover tiers dynamically (supports Tier 4+)
    for t in sorted({m["tier"] for m in manifest}):
        rows = [m for m in manifest if m["tier"] == t]
        ratios = [m["fire_ratio"] for m in rows]
        count = len(rows)
        pct = 100 * count / len(manifest)
        mean_d = np.mean([m["peak_fire_demand_lps"] for m in rows])
        tier_name = tier_names.get(t, f"Tier{t}")
        print(f"    Tier {t} ({tier_name}): {count} ({pct:.1f}%), "
              f"demand={mean_d:.0f}L/s, ratio={np.mean(ratios):.2f}+/-{np.std(ratios):.2f}")


def _resolve_inp_path(raw: str) -> Path:
    """Resolve INP path handling Windows/Unix path differences."""
    p = Path(raw).resolve()
    if p.exists():
        return p
    if "\\" in raw or "/" in raw:
        normalized = raw.replace("\\", "/")
        p_normalized = Path(normalized).resolve()
        if p_normalized.exists():
            return p_normalized
    return p


def _write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
