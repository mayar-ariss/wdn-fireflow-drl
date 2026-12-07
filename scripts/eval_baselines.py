#!/usr/bin/env python3
"""Evaluate the non-learning baseline policies on a scenario set.

Baselines (multi-discrete):

1. ``do_nothing``       -- all-hold every step.
2. ``max_pumps_valves`` -- every pump at max speed and every PRV at its highest
                           setpoint at step 0, then hold.

Reports per-episode data with scenario tier, convergence-failure detection,
per-tier 95 % confidence intervals and fire delivery conditional on fire being
active. Writes ``runs/<net>/baselines_md/baseline_results_md{,_full}.json``.

Usage:
    python scripts/eval_baselines.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml -n 300
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

from scripts.common import (
    configure_logging, load_config, mark_done,
    network_name_from_config, resolve_num_workers, resolve_scenario_path,
    design_fingerprint, reward_fingerprint, runs_dir_for_config, should_skip,
    silence_noisy_loggers, code_fingerprint, eval_stack_files
)

#: Source whose content defines what a baseline artifact CONTAINS. Stamped,
#: never put in the cache key. MUST match eval_policy.py's surface exactly --
#: `paired_vs_do_nothing` compares the two stamps directly.
_CODE_FILES = eval_stack_files()

# Pressures below this mean EPANET's PDA solve is numerically unreliable
# ("stressed but broken" rather than merely stressed).
CONVERGENCE_FAILURE_PRESSURE_THRESHOLD = -20.0  # metres
# Episodes whose when-active fire ratio sits below this are convergence-adjacent
# failures (non-physical PDA states) and are reported separately.
FIRE_RATIO_OUTLIER_THRESHOLD = 0.05


# =============================================================================
# Policies
# =============================================================================


class DoNothingPolicyMD:
    """All-hold action vector every step."""

    def __init__(self, n_actuators: int) -> None:
        self.n_actuators = n_actuators

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.zeros(self.n_actuators, dtype=np.int32)

    def reset(self) -> None:
        pass


class MaxPumpsValvesPolicyMD:
    """Max action (pumps at top speed, PRVs at top setpoint) at step 0, then hold."""

    def __init__(self, catalog) -> None:
        from wds.envs.catalog import make_max_action

        self.n_actuators = catalog.n_actuators
        self.max_action = make_max_action(catalog)
        self._step_count = 0

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self._step_count == 0:
            self._step_count += 1
            return self.max_action.copy()
        return np.zeros(self.n_actuators, dtype=np.int32)

    def reset(self) -> None:
        self._step_count = 0


POLICIES = {"do_nothing": lambda catalog: DoNothingPolicyMD(catalog.n_actuators),
            "max_pumps_valves": MaxPumpsValvesPolicyMD}


# =============================================================================
# Statistics helpers
# =============================================================================


def get_scenario_metadata(scenario: Dict[str, Any]) -> Dict[str, Any]:
    fire = scenario.get("fire", {})
    bursts = fire.get("bursts", [])
    total_fire_lps = sum(b.get("requested_total_lps", 0) for b in bursts)
    return {
        "tier": fire.get("metadata", {}).get("tier", 1),
        "n_bursts": len(bursts),
        "total_fire_lps": total_fire_lps,
        "has_fire": len(bursts) > 0 and total_fire_lps > 0,
    }


def compute_ci(values: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """``(mean, ci_low, ci_high)`` with a normal-approximation interval."""
    if not values:
        return (0.0, 0.0, 0.0)
    mean = float(np.mean(values))
    n = len(values)
    if n <= 1:
        return (mean, mean, mean)
    z = 1.96 if confidence == 0.95 else 2.576
    margin = z * float(np.std(values)) / math.sqrt(n)
    return (mean, mean - margin, mean + margin)


def format_ci(mean: float, ci_low: float, ci_high: float, fmt: str = ".2f") -> str:
    return f"{mean:{fmt}} [{ci_low:{fmt}}, {ci_high:{fmt}}]"


def load_scenarios_from_path(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        print(f"WARNING: Scenarios not found at {path}")
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_ACCUM_KEYS = (
    # band_fractions: the TWO-SIDED [floor, cap] compliance the band endpoints
    # are stated on. `violation_fracs` beside it is ONE-SIDED (below the floor
    # only), so the two are different statistics and must not be swapped. A
    # policy eval reports the two-sided one, so a baseline that reports only the
    # one-sided one cannot be paired against it.
    "band_fractions", "band_fractions_quiet",
    "violation_fracs", "fire_ratios", "negative_counts", "tank_min_fracs", "tank_mean_fracs",
    "min_pressures", "fire_pressures", "fire_active_steps",
    # demand-weighted band deficit per step, metres
    "band_deficits",
)


def make_metric_accumulators() -> Dict[str, list]:
    return {k: [] for k in _ACCUM_KEYS}


def record_step_metrics(info: Dict[str, Any], accum: Dict[str, list]) -> None:
    min_p = info.get("service_min_pressure_m", 100.0)
    _bf = info.get("band_fraction")
    if _bf is not None:
        accum["band_fractions"].append(float(_bf))
        if not info.get("fire_active", False):
            accum["band_fractions_quiet"].append(float(_bf))
    if info.get("band_deficit_m") is not None:
        accum["band_deficits"].append(float(info["band_deficit_m"]))
    accum["violation_fracs"].append(info.get("service_violation_frac", 0.0))
    accum["fire_ratios"].append(info.get("fire_flow_served_ratio", 1.0))
    accum["negative_counts"].append(info.get("negative_pressure_count", 0))
    accum["tank_min_fracs"].append(info.get("tank_min_level_frac", 1.0))
    accum["tank_mean_fracs"].append(info.get("tank_mean_level_frac", 1.0))
    accum["min_pressures"].append(min_p)
    accum["fire_pressures"].append(info.get("fire_pressure_min_m", 100.0))
    accum["fire_active_steps"].append(info.get("fire_active", False))


# =============================================================================
# Episode runner
# =============================================================================


def run_episode(env, policy, scenario: Dict[str, Any] | None = None, max_steps: int | None = None) -> Dict[str, Any]:
    """One episode of ``policy`` on ``scenario`` through a :class:`WDSEnv`; paper-quality metrics."""
    policy.reset()
    obs, info = env.reset(options={"scenario": scenario} if scenario is not None else None)
    mask = info["action_mask"]
    if max_steps is None:
        max_steps = int(scenario.get("horizon_steps", 24)) if scenario else 24
    scenario_meta = get_scenario_metadata(scenario) if scenario else {
        "tier": 1, "n_bursts": 0, "total_fire_lps": 0, "has_fire": False}

    total_return = 0.0
    step_count = 0
    accum = make_metric_accumulators()
    actions_changed_list: List[int] = []
    deficit_auc_accum = 0.0
    n_violation_steps = 0

    record_step_metrics(info, accum)
    deficit_auc_accum += info.get("service_deficit_sum_m", 0.0)
    if info.get("service_violation_frac", 0.0) > 0:
        n_violation_steps += 1
    initial_tank_total = info.get("tank_total_usable_level_m", 0.0)
    tank_max_capacity = info.get("tank_total_max_usable_level_m", 1.0)
    min_tank_mean_frac_seen = info.get("tank_mean_level_frac", 1.0)

    done = False
    while not done and step_count < max_steps:
        action = policy.select_action(obs, mask)
        actions_changed_list.append(int(np.sum(action != 0)))
        obs, reward, terminated, truncated, info = env.step(action)
        mask = info["action_mask"]
        done = bool(terminated or truncated)
        total_return += reward
        step_count += 1
        record_step_metrics(info, accum)
        deficit_auc_accum += info.get("service_deficit_sum_m", 0.0)
        if info.get("service_violation_frac", 0.0) > 0:
            n_violation_steps += 1
        min_tank_mean_frac_seen = min(min_tank_mean_frac_seen, info.get("tank_mean_level_frac", 1.0))

    min_pressures = accum["min_pressures"]
    tank_mean_fracs = accum["tank_mean_fracs"]
    fire_ratios = accum["fire_ratios"]
    fire_active_steps = accum["fire_active_steps"]
    worst_pressure = float(np.min(min_pressures))
    final_tank_frac = tank_mean_fracs[-1] if tank_mean_fracs else 1.0
    initial_tank_frac = tank_mean_fracs[0] if tank_mean_fracs else 1.0

    fire_active_any = any(fire_active_steps)
    fire_active_ratios = [r for r, active in zip(fire_ratios, fire_active_steps) if active]
    fire_ratio_when_active = float(np.mean(fire_active_ratios)) if fire_active_any and fire_active_ratios else 1.0

    valid_pressures = [p for p in min_pressures if p > CONVERGENCE_FAILURE_PRESSURE_THRESHOLD]
    # The SOLVER'S OWN STATUS decides a convergence failure, not a -20 m
    # pressure threshold. Under DDA a genuine hydraulic collapse reads far below
    # -20 m and a threshold rule would silently discard real deaths as
    # "solver failures".
    termination_reason = str(info.get("termination_reason") or ("horizon" if step_count >= max_steps else "unknown"))
    survived = termination_reason == "horizon" and step_count >= max_steps
    H = float(max(int(max_steps), 1))
    # `record_step_metrics` runs once on the RESET info and once per step, so a
    # full episode holds `step_count + 1` entries and the first describes the
    # t = 0 solve (a MEASUREMENT, not a default). Drop it for the horizon forms
    # so a survivor scores exactly `max_steps` steps -- guarded by the length
    # test rather than assumed.
    _bf_steps = accum["band_fractions"][1:] if len(accum["band_fractions"]) > step_count else accum["band_fractions"]
    _def_steps = accum["band_deficits"][1:] if len(accum["band_deficits"]) > step_count else accum["band_deficits"]
    _cap = float(info.get("hinge_cap_m", 25.0) or 25.0)
    band_full = float(np.mean(accum["band_fractions"])) if accum["band_fractions"] else float("nan")
    return {
        "scenario_id": scenario.get("scenario_id", "unknown") if scenario else "unknown",
        "tier": scenario_meta["tier"],
        "episode_return": float(total_return),
        "steps": step_count,
        "termination_reason": termination_reason,
        "survived": bool(survived),
        "band_full": band_full,
        "band_quiet": (float(np.mean(accum["band_fractions_quiet"]))
                       if accum["band_fractions_quiet"] else float("nan")),
        # objective endpoints, horizon-normalised (dead steps out of band / at the cap)
        "band_horizon": (float(np.mean(_bf_steps)) * len(_bf_steps) / H) if _bf_steps else float("nan"),
        "band_deficit_live": float(np.mean(_def_steps)) if _def_steps else float("nan"),
        "band_deficit_horizon": ((float(np.sum(_def_steps)) + _cap * max(0.0, H - len(_def_steps))) / H
                                 if _def_steps else float("nan")),
        "zero_violation_day": bool(survived and _bf_steps and min(_bf_steps) >= 1.0 - 1e-12),
        "violation_frac": float(np.mean(accum["violation_fracs"])),
        "max_violation_frac": float(np.max(accum["violation_fracs"])),
        "fire_ratio": float(np.mean(fire_ratios)),
        "fire_ratio_when_active": fire_ratio_when_active,
        "fire_active": fire_active_any,
        "n_fire_active_steps": sum(fire_active_steps),
        "fire_curtailment": fire_ratio_when_active < 0.99 if fire_active_any else False,
        "mean_pressure": float(np.mean(valid_pressures)) if valid_pressures else worst_pressure,
        "min_pressure": float(np.min(valid_pressures)) if valid_pressures else worst_pressure,
        "worst_pressure_raw": worst_pressure,
        "tank_final_level": float(final_tank_frac),
        "tank_worst_level": float(min_tank_mean_frac_seen),
        "tank_initial_level": float(initial_tank_frac),
        "tank_water_used_m": float(initial_tank_total - info.get("tank_total_usable_level_m", 0.0)),
        "early_termination": step_count < max_steps,
        # solver status, not a pressure threshold (see above); the
        # threshold verdict is kept beside it as a diagnostic only
        "convergence_failure": termination_reason == "pda_failure",
        "convergence_failure_by_threshold": worst_pressure < CONVERGENCE_FAILURE_PRESSURE_THRESHOLD,
        "deficit_auc": float(deficit_auc_accum),
        "violation_duration": float(n_violation_steps / max(1, len(accum["min_pressures"]))),
        "pressure_p5": float(np.percentile(accum["min_pressures"], 5)),
        "mean_actions_changed_per_step": float(np.mean(actions_changed_list)) if actions_changed_list else 0.0,
        # Fields kept for downstream readers of baseline_results_md_full.json
        "mean_violation_frac": float(np.mean(accum["violation_fracs"])),
        "mean_fire_ratio": float(np.mean(fire_ratios)),
        "min_fire_ratio": float(np.min(fire_ratios)),
        "mean_fire_pressure_m": float(np.mean(accum["fire_pressures"])),
        "min_fire_pressure_m": float(np.min(accum["fire_pressures"])),
        "mean_negative_count": float(np.mean(accum["negative_counts"])),
        "max_negative_count": int(np.max(accum["negative_counts"])),
        "total_negative_steps": int(np.sum(np.array(accum["negative_counts"]) > 0)),
        "mean_tank_min_frac": float(np.mean(accum["tank_min_fracs"])),
        "min_tank_frac": float(np.min(accum["tank_min_fracs"])),
        "mean_tank_mean_frac": float(np.mean(tank_mean_fracs)),
        "initial_tank_frac": float(initial_tank_frac),
        "final_tank_frac": float(final_tank_frac),
        "tank_lowest_mean_frac": float(min_tank_mean_frac_seen),
        "tank_max_capacity_m": float(tank_max_capacity),
        "worst_min_pressure": worst_pressure,
        # The env emits no leakage or smoothness penalty, so these two are
        # always 0.0; kept as literals so the artifact schema does not move.
        "mean_leakage_penalty": 0.0,
        "mean_smoothness_penalty": 0.0,
    }


# =============================================================================
# Aggregation
# =============================================================================


def aggregate_baseline_results(episode_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Paper-quality aggregate with CIs, fire analysis, severity and per-tier breakdown."""
    valid = [r for r in episode_results if not r["convergence_failure"]]
    n_fail = len(episode_results) - len(valid)
    if not valid:
        valid = episode_results

    returns = [r["episode_return"] for r in valid]
    return_ci = compute_ci(returns)
    # ALL-episode return, convergence failures included: under the absorbing-state
    # reward those episodes carry honest, very negative returns and the trainer's
    # learning curves include them, so a reference line compared against a policy must too.
    return_all_ci = compute_ci([r["episode_return"] for r in episode_results] or returns)
    violation_ci = compute_ci([r["violation_frac"] for r in valid])
    fire_ratio_ci = compute_ci([r["fire_ratio"] for r in valid])

    fire_active = [r for r in valid if r["fire_active"]]
    ratios_active = [r["fire_ratio_when_active"] for r in fire_active]
    fire_ratio_active_ci = compute_ci(ratios_active) if ratios_active else (1.0, 1.0, 1.0)
    ratios_filtered = [r for r in ratios_active if r >= FIRE_RATIO_OUTLIER_THRESHOLD]
    fire_ratio_filtered_ci = compute_ci(ratios_filtered) if ratios_filtered else (1.0, 1.0, 1.0)
    curtailed = [r for r in fire_active if r["fire_curtailment"]]

    deficit_auc_ci = compute_ci([r["deficit_auc"] for r in valid])
    violation_duration_ci = compute_ci([r["violation_duration"] for r in valid])
    pressure_p5_ci = compute_ci([r["pressure_p5"] for r in valid])

    tier_results: Dict[int, list] = defaultdict(list)
    for r in valid:
        tier_results[r["tier"]].append(r)
    per_tier: Dict[int, Dict[str, Any]] = {}
    for tier, eps in sorted(tier_results.items()):
        t_fire = [r["fire_ratio_when_active"] for r in eps if r["fire_active"]]
        t_fire_filtered = [r for r in t_fire if r >= FIRE_RATIO_OUTLIER_THRESHOLD]
        per_tier[tier] = {
            "n_episodes": len(eps),
            "return_ci": compute_ci([r["episode_return"] for r in eps]),
            "violation_ci": compute_ci([r["violation_frac"] for r in eps]),
            "fire_ratio_ci": compute_ci(t_fire) if t_fire else (1.0, 1.0, 1.0),
            "fire_ratio_filtered_ci": compute_ci(t_fire_filtered) if t_fire_filtered else (1.0, 1.0, 1.0),
            "n_fire_active": len(t_fire),
            "n_fire_near_zero": len(t_fire) - len(t_fire_filtered),
            "mean_pressure": float(np.mean([r["mean_pressure"] for r in eps])) if eps else 0,
            "deficit_auc_ci": compute_ci([r["deficit_auc"] for r in eps]),
            "violation_duration_ci": compute_ci([r["violation_duration"] for r in eps]),
            "pressure_p5_ci": compute_ci([r["pressure_p5"] for r in eps]),
        }

    mean_pressures = [r["mean_pressure"] for r in valid]
    min_pressures = [r["min_pressure"] for r in valid]
    return {
        "n_episodes": len(episode_results),
        "n_valid_episodes": len(valid),
        "n_convergence_failures": n_fail,
        "convergence_failure_rate": n_fail / len(episode_results) if episode_results else 0,
        "return_mean": return_ci[0], "return_ci_low": return_ci[1], "return_ci_high": return_ci[2],
        "return_std": float(np.std(returns)),
        "return_mean_all": return_all_ci[0], "return_all_ci_low": return_all_ci[1], "return_all_ci_high": return_all_ci[2],
        "violation_mean": violation_ci[0], "violation_ci_low": violation_ci[1], "violation_ci_high": violation_ci[2],
        "fire_ratio_mean": fire_ratio_ci[0], "fire_ratio_ci_low": fire_ratio_ci[1], "fire_ratio_ci_high": fire_ratio_ci[2],
        "n_fire_active_episodes": len(fire_active),
        "fire_ratio_when_active_mean": fire_ratio_active_ci[0],
        "fire_ratio_when_active_ci_low": fire_ratio_active_ci[1],
        "fire_ratio_when_active_ci_high": fire_ratio_active_ci[2],
        "fire_ratio_filtered_mean": fire_ratio_filtered_ci[0],
        "fire_ratio_filtered_ci_low": fire_ratio_filtered_ci[1],
        "fire_ratio_filtered_ci_high": fire_ratio_filtered_ci[2],
        "n_fire_near_zero": len(ratios_active) - len(ratios_filtered),
        "fire_ratio_outlier_threshold": FIRE_RATIO_OUTLIER_THRESHOLD,
        "curtailment_rate": len(curtailed) / len(fire_active) if fire_active else 0,
        "mean_curtailed_ratio": float(np.mean([r["fire_ratio_when_active"] for r in curtailed])) if curtailed else 1.0,
        "mean_pressure": float(np.mean(mean_pressures)) if mean_pressures else 0,
        "worst_min_pressure": float(np.min(min_pressures)) if min_pressures else -100,
        "deficit_auc_mean": deficit_auc_ci[0], "deficit_auc_ci_low": deficit_auc_ci[1], "deficit_auc_ci_high": deficit_auc_ci[2],
        "violation_duration_mean": violation_duration_ci[0],
        "violation_duration_ci_low": violation_duration_ci[1],
        "violation_duration_ci_high": violation_duration_ci[2],
        "pressure_p5_mean": pressure_p5_ci[0], "pressure_p5_ci_low": pressure_p5_ci[1], "pressure_p5_ci_high": pressure_p5_ci[2],
        "mean_tank_final": float(np.mean([r["tank_final_level"] for r in valid])) if valid else 0,
        "worst_tank_level": float(np.min([r["tank_worst_level"] for r in valid])) if valid else 0,
        "mean_actions_changed_per_step": float(np.mean([r.get("mean_actions_changed_per_step", 0) for r in valid])) if valid else 0.0,
        "per_tier": per_tier,
        "episode_details": episode_results,
    }


def print_comparison_table(results: Dict[str, Any]) -> None:
    policies = results.get("policies", {})
    print(f"\n{'=' * 160}\nMULTI-DISCRETE BASELINE COMPARISON (95% CI, excluding convergence failures)\n{'=' * 160}")
    print(f"{'Policy':<20} {'Return (95% CI)':<22} {'Violat (95% CI)':<20} {'Fire Ratio':<12} "
          f"{'Deficit AUC':<12} {'Act/Step':<10} {'Conv Fail':>10}\n{'-' * 160}")
    for name in POLICIES:
        if name not in policies:
            continue
        p = policies[name]
        viol_str = f"{p['violation_mean'] * 100:.1f}% [{p['violation_ci_low'] * 100:.1f}, {p['violation_ci_high'] * 100:.1f}]"
        print(f"{name:<20} {format_ci(p['return_mean'], p['return_ci_low'], p['return_ci_high'], '.1f'):<22} "
              f"{viol_str:<20} {p['fire_ratio_mean']:<12.3f} {p.get('deficit_auc_mean', 0):<12.1f} "
              f"{p.get('mean_actions_changed_per_step', 0):<10.1f} {p['convergence_failure_rate'] * 100:>9.1f}%")
    print(f"{'=' * 160}")


# =============================================================================
# Parallel evaluation
# =============================================================================


def _worker_run_chunk(config, policy_name, scenarios_chunk, max_steps):
    """One worker: its own env (EPANET is not thread-safe) + a fresh policy."""
    from wds.envs.env import make_env

    silence_noisy_loggers()
    env = make_env(config)
    policy = POLICIES[policy_name](env.catalog)
    results = [run_episode(env, policy, scenario, max_steps) for scenario in scenarios_chunk]
    env.close()
    return results


def evaluate_policy(config, policy_name, scenarios, max_steps, num_workers) -> List[Dict[str, Any]]:
    if num_workers <= 1:
        return _worker_run_chunk(config, policy_name, scenarios, max_steps)
    from concurrent.futures import ProcessPoolExecutor, as_completed

    chunk_size = max(1, (len(scenarios) + num_workers - 1) // num_workers)
    chunks = [scenarios[i:i + chunk_size] for i in range(0, len(scenarios), chunk_size)]
    out: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(num_workers, len(chunks))) as pool:
        futures = [pool.submit(_worker_run_chunk, config, policy_name, chunk, max_steps) for chunk in chunks]
        for future in as_completed(futures):
            out.extend(future.result())
    return out


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate multi-discrete baseline policies")
    # REQUIRED, never defaulted. A default naming a SPECIFIC network would let a
    # bare invocation silently measure the wrong network's bar, and the pin
    # cannot catch that: it tests MEMBERSHIP of the closed set.
    parser.add_argument("--config", required=True)
    # 0 = ALL scenarios, matching eval_policy.py's default. A bar measured on a
    # different number of scenarios than the policy it is quoted against can
    # reverse the sign of an unpaired comparison.
    parser.add_argument("--episodes", "-n", type=int, default=0,
                        help="Episodes per policy (0 = all scenarios, the default)")
    parser.add_argument("--max-steps", type=int, default=None, help="Max steps per episode (default: scenario horizon)")
    parser.add_argument("--output-dir", default=None, help="Default: runs/<network>/baselines_md")
    parser.add_argument("--scenarios-path", type=str, default=None, help="Override scenarios.jsonl")
    parser.add_argument("--num-workers", type=int, default=0, help="Parallel workers (0=auto, 1=sequential)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if the cache says up-to-date. The cache key covers the "
                             "resolved config + episodes + scenarios path only and is BLIND TO CODE, "
                             "so a correctness fix to the stamping or metric logic cannot invalidate "
                             "it. Equivalent manual lever: delete "
                             "<output-dir>/.baseline_results_md_full.hash")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        return 1
    print(f"Loading config from {config_path}")
    config = load_config(config_path)
    network_name_from_config(config)  # network pin

    output_dir = Path(args.output_dir) if args.output_dir else runs_dir_for_config(config) / "baselines_md"
    results_file = output_dir / "baseline_results_md_full.json"
    # Hash the RESOLVED config, not just the top-level YAML: the reward weights
    # live in `data/networks/<net>/configs/env.yaml` and arrive through
    # `env: !include env.yaml`, so hashing the top-level YAML alone would NOT
    # invalidate the bar when a reward weight changes, and bars measured under
    # different rewards would accumulate under one directory. `--episodes` and
    # the scenarios path are in the key too, so `-n 300` after `-n 10` re-runs
    # instead of hitting the cache.
    input_hash = hashlib.sha256("|".join([
        json.dumps(config, sort_keys=True, default=str),
        str(args.episodes), str(args.scenarios_path), str(args.max_steps),
    ]).encode("utf-8")).hexdigest()[:16]
    if not args.force and should_skip(results_file, input_hash, label="baselines_md"):
        print("  (pass --force to re-run anyway; the cache key does not cover the baseline CODE)")
        return 0

    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import catalog_path_from_config

    catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(config)))
    print(f"Loaded multi-discrete catalog: {catalog.n_actuators} actuators, {catalog.max_levels} max levels")

    if args.scenarios_path:
        scenario_path = Path(args.scenarios_path)
    else:
        scenario_path = resolve_scenario_path(config, "eval")
    from wds.scenarios.library import scenario_list_hash as _scenario_list_hash
    scenarios = load_scenarios_from_path(scenario_path)
    if not scenarios:
        print(f"ERROR: No scenarios found at {scenario_path}")
        return 1
    print(f"Loaded {len(scenarios)} scenarios")

    env_cfg = config.get("evaluation", {}).get("env", config.get("env", {}))
    n_eps = len(scenarios) if args.episodes <= 0 else min(args.episodes, len(scenarios))
    results: Dict[str, Any] = {
        "config_path": str(config_path),
        "action_space_type": "multi_discrete",
        "action_catalog_md_hash": catalog.hash(),
        "n_episodes": n_eps,
        "max_steps": args.max_steps,
        # A convergence failure is the solver's own status
        # (`termination_reason == pda_failure`); None tells the paired reader
        # NOT to apply a pressure threshold on this bar.
        "convergence_failure_threshold": None,
        "convergence_failure_rule": "termination_reason == pda_failure",
        "legacy_pressure_threshold_m": CONVERGENCE_FAILURE_PRESSURE_THRESHOLD,
        "reward_scale": env_cfg.get("reward_scale", 1.0),
        "reward_clip": env_cfg.get("reward_clip", None),
        # Reward stamp: a policy paired against this bar must carry the same
        # one, or the two sides are measuring different rewards.
        "reward_fingerprint": reward_fingerprint(
            env_cfg,
            # mirror the `evaluation:` override applied to env_cfg above; a
            # config that overrides the env for evaluation but is stamped with
            # the TOP-LEVEL action_space would misreport its own reward
            config.get("evaluation", {}).get("action_space", config.get("action_space"))),
        "code_fingerprint": code_fingerprint(*_CODE_FILES),
        "design_fingerprint": design_fingerprint(env_cfg),
        # THE DYNAMICS, in words beside the fingerprint: a PDA bar and a DDA
        # bar of the same design differ sharply in survival, so the artifact
        # names the difference.
        "demand_model": str(env_cfg.get("demand_model", "PDA")).upper(),
        # THE CORPUS CONTENT, hashed. The bar is joined to a policy evaluation
        # by scenario id, and ids are NOT unique across corpora -- two corpora
        # that both use `eval_00215` pair silently. A content hash on both sides
        # is what makes that detectable. Stamped, not keyed, for the reason in
        # `code_fingerprint`.
        "scenario_corpus_path": str(scenario_path),
        "scenario_corpus_hash": _scenario_list_hash(scenarios),
        "scenario_corpus_n": len(scenarios),
        "policies": {},
    }
    num_workers = resolve_num_workers(None if args.num_workers <= 0 else args.num_workers)

    for name in POLICIES:
        print(f"\n{'=' * 60}\nEvaluating: {name}\n{'=' * 60}")
        t0 = time.time()
        episode_results = evaluate_policy(config, name, scenarios[:n_eps], args.max_steps, num_workers)
        print(f"  {len(episode_results)} episodes in {time.time() - t0:.1f}s ({num_workers} workers)")
        pr = aggregate_baseline_results(episode_results)
        results["policies"][name] = pr
        print(f"\n{name} Summary:\n  Return: {format_ci(pr['return_mean'], pr['return_ci_low'], pr['return_ci_high'], '.1f')}")
        print(f"  Violation: {pr['violation_mean'] * 100:.2f}%\n  Actions/step: {pr.get('mean_actions_changed_per_step', 0):.1f}")

    print_comparison_table(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(results)
    summary["policies"] = {n: {k: v for k, v in pr.items() if k != "episode_details"} for n, pr in results["policies"].items()}
    (output_dir / "baseline_results_md.json").write_text(json.dumps(summary, indent=2))
    results_file.write_text(json.dumps(results, indent=2))
    mark_done(results_file, input_hash)
    print(f"\nResults saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
