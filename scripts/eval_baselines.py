#!/usr/bin/env python3
"""Evaluate the non-learning baseline policies on a scenario set.

Baselines (multi-discrete):

1. ``do_nothing``       -- all-hold every step.
2. ``max_pumps_valves`` -- every pump at max speed and every PRV at its highest
                           setpoint at step 0, then hold.

Reports per-episode data with scenario tier, convergence-failure detection,
per-tier 95 % confidence intervals and fire delivery conditional on fire being
active. Writes ``runs/<net>/baselines_md/baseline_results_md_full.json``.

Usage:
    python scripts/eval_baselines.py --config data/networks/morganfield/configs/h1_bar.yaml -n 300
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import argparse
import hashlib
import json
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from scripts.common import (
    configure_logging, load_config, resolve_num_workers, silence_noisy_loggers
)
from scripts.episodes import play_episode
from scripts.paired_stats import mean_ci
from scripts.provenance import (
    design_fingerprint, reward_fingerprint, code_fingerprint, eval_stack_files
)
from scripts.runs import mark_done, runs_dir_for_config, should_skip
from wds.paths import network_name_from_config, resolve_scenario_path

#: Stamped, never keyed; shared with eval_policy.py so paired stamps match.
_CODE_FILES = eval_stack_files()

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

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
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

    def select_action(self, obs: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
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


def format_ci(mean: float, ci_low: float, ci_high: float, fmt: str = ".2f") -> str:
    return f"{mean:{fmt}} [{ci_low:{fmt}}, {ci_high:{fmt}}]"


def _ci(name: str, vals) -> Dict[str, float]:
    m, lo, hi = mean_ci([v for v in vals if v is not None])
    return {f"{name}_mean": m, f"{name}_ci_low": lo, f"{name}_ci_high": hi}


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The 95 % CI block over :func:`scripts.episodes.play_episode` rows."""
    fire = [r["fire_ratio"] for r in rows if r["fire_ratio"] is not None]
    kept = [f for f in fire if f >= FIRE_RATIO_OUTLIER_THRESHOLD]
    return {
        "n_episodes": len(rows),
        **_ci("return", [r["episode_return"] for r in rows]),
        # fraction of steps with any junction below its floor
        **_ci("violation", [r["violation_steps"] / max(r["episode_length"], 1) for r in rows]),
        **_ci("fire_ratio_when_active", fire),
        **_ci("fire_ratio_filtered", kept),
        "n_fire_active_episodes": len(fire),
        "n_fire_near_zero": len(fire) - len(kept),
        "curtailment_rate": sum(f < 0.99 for f in fire) / len(fire) if fire else 0.0,
        **_ci("deficit_auc", [r["deficit_auc"] for r in rows]),
        **_ci("pressure_p5", [r["pressure_p5_m"] for r in rows]),
        **_ci("mean_min_pressure", [r["mean_min_pressure_m"] for r in rows]),
    }


def aggregate_baseline_results(episode_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """CIs, fire delivery over the steps fire flows, and a per-tier breakdown.
    Convergence failures are counted and left out of all but ``return_all``."""
    valid = [r for r in episode_results if not r["convergence_failure"]] or episode_results
    n_fail = sum(bool(r["convergence_failure"]) for r in episode_results)
    by_tier: Dict[Any, list] = defaultdict(list)
    for r in valid:
        by_tier[r["tier"]].append(r)
    col = lambda k: [r[k] for r in valid if r[k] is not None]
    return {
        **_summary(valid),
        "n_episodes": len(episode_results),
        "n_valid_episodes": len(valid),
        "n_convergence_failures": n_fail,
        "convergence_failure_rate": n_fail / len(episode_results) if episode_results else 0,
        # every episode, failures included, as in the trainer's learning curves
        **_ci("return_all", [r["episode_return"] for r in episode_results]),
        "return_std": float(np.std(col("episode_return"))),
        "worst_min_pressure_m": min(col("min_pressure_m"), default=float("nan")),
        "worst_tank_min_frac": min(col("tank_min_frac"), default=float("nan")),
        "mean_tank_final_frac": float(np.mean(col("tank_final_frac"))),
        "mean_actions_changed_per_step": float(np.mean(col("actuators_changed_per_step"))),
        "fire_ratio_outlier_threshold": FIRE_RATIO_OUTLIER_THRESHOLD,
        "per_tier": {t: _summary(eps) for t, eps in sorted(by_tier.items())},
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
              f"{viol_str:<20} {p['fire_ratio_when_active_mean']:<12.3f} {p['deficit_auc_mean']:<12.1f} "
              f"{p.get('mean_actions_changed_per_step', 0):<10.1f} {p['convergence_failure_rate'] * 100:>9.1f}%")
    print(f"{'=' * 160}")


# =============================================================================
# Parallel evaluation
# =============================================================================


def _worker_run_chunk(config, policy_name, scenarios_chunk):
    """One worker: its own env (EPANET is not thread-safe) + a fresh policy."""
    from wds.envs.env import make_env

    silence_noisy_loggers()
    env = make_env(config)
    policy = POLICIES[policy_name](env.catalog)
    results = []
    for scenario in scenarios_chunk:
        policy.reset()
        results.append(play_episode(env, policy.select_action, scenario))
    env.close()
    return results


def evaluate_policy(config, policy_name, scenarios, num_workers) -> List[Dict[str, Any]]:
    if num_workers <= 1:
        return _worker_run_chunk(config, policy_name, scenarios)
    from concurrent.futures import ProcessPoolExecutor, as_completed

    chunk_size = max(1, (len(scenarios) + num_workers - 1) // num_workers)
    chunks = [scenarios[i:i + chunk_size] for i in range(0, len(scenarios), chunk_size)]
    out: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(num_workers, len(chunks))) as pool:
        futures = [pool.submit(_worker_run_chunk, config, policy_name, chunk) for chunk in chunks]
        for future in as_completed(futures):
            out.extend(future.result())
    return out


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate multi-discrete baseline policies")
    # Required: a network default could measure the wrong network's bar, and the
    # pin only tests membership of the shipped set.
    parser.add_argument("--config", required=True)
    # 0 = all scenarios, matching eval_policy.py; a bar on a different set can
    # reverse an unpaired comparison.
    parser.add_argument("--episodes", "-n", type=int, default=0,
                        help="Episodes per policy (0 = all scenarios, the default)")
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
    # Hash the resolved config, so reward weights pulled in by `!include`
    # invalidate the bar; episodes and the scenarios path are keyed too.
    input_hash = hashlib.sha256("|".join([
        json.dumps(config, sort_keys=True, default=str),
        str(args.episodes), str(args.scenarios_path),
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
    from wds.scenarios.library import load_scenarios, scenario_list_hash as _scenario_list_hash
    scenarios = [sp.to_dict(include_hash=True) for sp in load_scenarios(scenario_path)]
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
        # None tells the paired reader to apply no pressure threshold: the
        # failure rule is the solver's own status.
        "convergence_failure_threshold": None,
        "convergence_failure_rule": "termination_reason == pda_failure",
        "reward_scale": env_cfg.get("reward_scale", 1.0),
        "reward_clip": env_cfg.get("reward_clip", None),
        # Reward stamp: a policy paired against this bar must carry the same
        # one, or the two sides are measuring different rewards.
        "reward_fingerprint": reward_fingerprint(
            env_cfg,
            # mirror the `evaluation:` override applied to env_cfg above
            config.get("evaluation", {}).get("action_space", config.get("action_space"))),
        "code_fingerprint": code_fingerprint(*_CODE_FILES),
        "design_fingerprint": design_fingerprint(env_cfg),
        # Scenario ids repeat across corpora, so only a content hash detects a
        # corpus mismatch. Stamped, not keyed (see `code_fingerprint`).
        "scenario_corpus_path": str(scenario_path),
        "scenario_corpus_hash": _scenario_list_hash(scenarios),
        "scenario_corpus_n": len(scenarios),
        "policies": {},
    }
    num_workers = resolve_num_workers(None if args.num_workers <= 0 else args.num_workers)

    for name in POLICIES:
        print(f"\n{'=' * 60}\nEvaluating: {name}\n{'=' * 60}")
        t0 = time.time()
        episode_results = evaluate_policy(config, name, scenarios[:n_eps], num_workers)
        print(f"  {len(episode_results)} episodes in {time.time() - t0:.1f}s ({num_workers} workers)")
        pr = aggregate_baseline_results(episode_results)
        results["policies"][name] = pr
        print(f"\n{name} Summary:\n  Return: {format_ci(pr['return_mean'], pr['return_ci_low'], pr['return_ci_high'], '.1f')}")
        print(f"  Violation: {pr['violation_mean'] * 100:.2f}%\n  Actions/step: {pr.get('mean_actions_changed_per_step', 0):.1f}")

    print_comparison_table(results)

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2))
    mark_done(results_file, input_hash)
    print(f"\nResults saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
