"""
Wildfire scenario generator: one fire per scenario through the impact chain.

hazard -> exposure -> damage -> response, in ``wds/fire/chain.py`` (see
``docs/fire_impact_chain.md``): Behave surface spread for a Scott & Burgan fuel
model and an elliptical fire; services exposed along pipe catchments; lost
structures leave meter-limited leaks and stop consuming; pumps lose power near
the front; engines draw the ISO needed fire flow. Each scenario's fire is a
``mode: bursts`` profile plus ``fire.impacts`` that the env applies each step.
Pressure collapse, curtailment and remote-node losses are emergent in EPANET.

Parameters, each marked SOURCED or ASSUMPTION, are in the config's ``fire.chain``
(template: ``data/scenario_configs/wildfire_generic.yaml``).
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
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import yaml

from wds.scenarios.library import scenario_list_hash
from wds.scenarios.scenario_spec import ScenarioSpec, canonical_json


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
            "experiment with other chain parameters."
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

    # Only consumer (J-*) junctions have services, draw fire flow or leak.
    _consumers = consumer_junctions(network_data["junction_ids"])
    if not _consumers:
        raise ValueError(
            f"{inp_path.stem}: no consumer (J-*) junctions found; refusing to "
            f"generate fire scenarios that could only land on assembly flanges."
        )
    from wds.fire.chain import load_geometry
    network_data["geometry"] = load_geometry(inp_path, _consumers)
    print(f"[*] Fire sites: the {len(_consumers)} consumer (J-*) junctions of "
          f"{len(network_data['junction_ids'])}")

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
    """The consumer (service) junctions: the only ones with services, so the only
    fire sites and leak sites. There is no hydrant list.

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

    Builds a ``NetworkProfile`` from the INP file and the junction ids. The
    fire geometry (coordinates, pipe catchments, pumps) is ``wds.fire.chain.load_geometry``.
    """
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))

    # Build NetworkProfile (auto-derives demands and the t=0 baseline)
    profile = NetworkProfile.from_network(wn)

    # Scenario-generation-specific data not in the profile
    junction_ids = list(wn.junction_name_list)

    return {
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
    workers: int = 1,
) -> Tuple[List[ScenarioSpec], List[dict], List[dict], List[str]]:
    """Build one split's scenarios.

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
    if "chain" not in fire_config:
        raise ValueError("fire.chain is missing: the impact chain's parameters "
                         "(template: data/scenario_configs/wildfire_generic.yaml)")
    chain_cfg = dict(fire_config["chain"])
    chain_cfg["tiers"] = {int(k): v for k, v in chain_cfg["tiers"].items()}
    delivery = fire_config.get("delivery", {})
    derived = {
        "chain": chain_cfg,
        "tier_distribution": fire_config.get("tier_distribution", [0.50, 0.35, 0.15]),
        "required_pressure_m": delivery.get("required_pressure_m", 20.0),
        "minimum_pressure_m": delivery.get("minimum_pressure_m", 0.1),
        "pressure_exponent": delivery.get("pressure_exponent", 0.5),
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
) -> Tuple[ScenarioSpec, dict, List[dict], str]:
    """One scenario: the tier (fire-danger class), then one fire through the chain.

    Pure function of (idx, read-only state), so serial and parallel runs agree.
    """
    from wds.fire.chain import build_chain_fire

    scenario_id = f"{split}_{idx:05d}"
    seed = base_seed + idx
    rng = np.random.default_rng(seed)
    tier = _sample_tier(rng, derived["tier_distribution"])
    out = build_chain_fire(rng, derived["chain"], tier, network_data["geometry"],
                           horizon_steps, dt_minutes)
    meta = out["metadata"]
    headroom = float(network_data["fire_headroom_lps"])
    meta["fire_headroom_lps"] = headroom
    meta["fire_ratio"] = meta["peak_fire_demand_lps"] / max(1.0, headroom)
    fire = {
        "mode": "bursts",
        "bursts": out["bursts"],
        "impacts": out["impacts"],
        "delivery": {
            "type": "pdd",
            "required_pressure_m": float(derived["required_pressure_m"]),
            "minimum_pressure_m": float(derived["minimum_pressure_m"]),
            "pressure_exponent": float(derived["pressure_exponent"]),
        },
        "objective": {"type": "pressure", "aggregation": "sum_weighted_deficit"},
        "metadata": meta,
    }
    spec, canonical_line = _canonicalize_spec(ScenarioSpec(
        scenario_id=scenario_id,
        seed=seed,
        dt_minutes=dt_minutes,
        horizon_steps=horizon_steps,
        demand={"type": "none"},
        fire=fire,
        controls={"disable_epanet_controls": disable_controls, "log_overrides": log_overrides},
    ))
    manifest_row = {
        "scenario_id": scenario_id, "seed": seed, "n_events": 1,
        "baseline_demand_lps": float(network_data["baseline_demand_lps"]),
        **{k: v for k, v in meta.items() if not isinstance(v, dict)},
    }
    event_rows = [{"scenario_id": scenario_id, "seed": seed, "tier": tier, "event_idx": 0,
                   **meta["hazard"]}]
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
