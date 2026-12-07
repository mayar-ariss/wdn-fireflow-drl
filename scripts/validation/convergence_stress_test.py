#!/usr/bin/env python3
"""EPANET convergence stress test: random masked actions on N training scenarios.

Reports NaN observations/rewards, PDA convergence failures, pressure-invalid
exits and early terminations, and writes ``runs/stress_test_results.json``.

Usage:
    python scripts/validation/convergence_stress_test.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml --n 300
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import json
import time

import numpy as np

from scripts import ROOT
from scripts.common import configure_logging, load_config, resolve_scenario_path


def load_scenarios(cfg: dict, n: int) -> list:
    path = resolve_scenario_path(cfg, "train")
    scenarios = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                scenarios.append(json.loads(line))
                if len(scenarios) >= n:
                    break
    return scenarios


def run_episode(env, spec: dict, rng: np.random.Generator) -> dict:
    """One episode with uniformly random masked actions."""
    from wds.envs.env import sample_valid_action

    result = {
        "scenario_id": spec["scenario_id"], "converged": True, "nan_obs": False, "nan_reward": False,
        "done_early": False, "n_steps": 0, "min_pressure": float("inf"), "max_pressure": float("-inf"),
        "total_reward": 0.0, "fire_active_steps": 0, "fire_ratio_sum": 0.0, "pda_failure": False,
        "pressure_invalid": False, "terminate_violation": False, "terminate_tank": False,
    }
    try:
        obs, info = env.reset(options={"scenario": spec})
        if not np.all(np.isfinite(obs)):
            result.update(nan_obs=True, converged=False)
            return result
        horizon = int(spec.get("horizon_steps", 24))
        for step in range(1, horizon + 1):
            action = sample_valid_action(info["action_mask"], rng)
            obs, reward, terminated, truncated, info = env.step(action)
            result["n_steps"] = step
            if not np.all(np.isfinite(obs)):
                result.update(nan_obs=True, converged=False)
                break
            if not np.isfinite(reward):
                result.update(nan_reward=True, converged=False)
                break
            result["total_reward"] += reward
            result["min_pressure"] = min(result["min_pressure"], float(info.get("service_min_pressure_m", 0.0)))
            result["max_pressure"] = max(result["max_pressure"], float(np.max(info.get("junction_pressure_m", np.zeros(1)))))
            if info.get("fire_active"):
                result["fire_active_steps"] += 1
                result["fire_ratio_sum"] += float(info.get("fire_flow_served_ratio", 0.0))
            for key, flag in (("pda_convergence_failure", "pda_failure"), ("pressure_invalid", "pressure_invalid"),
                              ("terminate_violation", "terminate_violation"), ("terminate_tank_violation", "terminate_tank")):
                if info.get(key):
                    result[flag] = True
            if terminated or truncated:
                result["done_early"] = step < horizon
                break
        if result["min_pressure"] < -20.0:
            result["converged"] = False
    except Exception as e:  # noqa: BLE001 - the whole point is to catch solver blow-ups
        result["converged"] = False
        result["error"] = str(e)
    if result["min_pressure"] == float("inf"):
        result["min_pressure"] = 0.0
    if result["max_pressure"] == float("-inf"):
        result["max_pressure"] = 0.0
    return result


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml")
    parser.add_argument("--n", type=int, default=300, help="Number of scenarios")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from wds.envs.env import make_env

    cfg = load_config(Path(args.config))
    rng = np.random.default_rng(args.seed)
    scenarios = load_scenarios(cfg, args.n)
    print(f"Loaded {len(scenarios)} scenarios")
    env = make_env(cfg)

    results = []
    t0 = time.time()
    for i, spec in enumerate(scenarios):
        results.append(run_episode(env, spec, rng))
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            pct_ok = 100.0 * sum(r["converged"] for r in results) / len(results)
            print(f"  [{i + 1:3d}/{len(scenarios)}]  {(i + 1) / elapsed:.1f} ep/s  converged={pct_ok:.0f}%  elapsed={elapsed:.0f}s")
    env.close()
    print(f"\nCompleted {len(results)} episodes in {time.time() - t0:.1f}s")

    n_total = len(results)
    counts = {k: sum(bool(r.get(k)) for r in results) for k in
              ("converged", "nan_obs", "nan_reward", "pda_failure", "pressure_invalid", "terminate_violation", "terminate_tank", "done_early")}
    n_errors = sum("error" in r for r in results)
    print("\n" + "=" * 60 + "\nCONVERGENCE STRESS TEST RESULTS\n" + "=" * 60)
    print(f"  Total episodes:          {n_total}")
    print(f"  Converged:               {counts['converged']} ({100 * counts['converged'] / max(n_total, 1):.1f}%)")
    for label, key in (("NaN in obs", "nan_obs"), ("NaN in reward", "nan_reward"), ("PDA convergence fail", "pda_failure"),
                       ("Pressure invalid", "pressure_invalid"), ("Terminate (pressure)", "terminate_violation"),
                       ("Terminate (tank)", "terminate_tank"), ("Done early (any cause)", "done_early")):
        print(f"  {label + ':':<25}{counts[key]}")
    print(f"  {'Exceptions:':<25}{n_errors}")

    converged = [r for r in results if r["converged"]]
    if converged:
        min_ps = [r["min_pressure"] for r in converged]
        rewards = [r["total_reward"] for r in converged]
        steps = [r["n_steps"] for r in converged]
        print(f"\n--- Converged Episodes ({len(converged)}) ---")
        print(f"  Min pressure:  min={min(min_ps):.1f}m  p5={np.percentile(min_ps, 5):.1f}m  median={np.median(min_ps):.1f}m")
        print(f"  Max pressure:  max={max(r['max_pressure'] for r in converged):.1f}m")
        print(f"  Total reward:  min={min(rewards):.3f}  mean={np.mean(rewards):.3f}  max={max(rewards):.3f}")
        print(f"  Steps:         min={min(steps)}  mean={np.mean(steps):.1f}  max={max(steps)}")
        fire_eps = [r for r in converged if r["fire_active_steps"] > 0]
        if fire_eps:
            ratios = [r["fire_ratio_sum"] / r["fire_active_steps"] for r in fire_eps]
            print(f"\n--- Fire Episodes ({len(fire_eps)}) ---")
            print(f"  Fire ratio:    min={min(ratios):.3f}  mean={np.mean(ratios):.3f}  max={max(ratios):.3f}")

    failed = [r for r in results if not r["converged"]]
    if failed:
        print(f"\n--- Failed Episodes ({len(failed)}) ---")
        for r in failed[:10]:
            reason = [k for k in ("nan_obs", "nan_reward") if r[k]]
            if r.get("error"):
                reason.append(f"error:{r['error'][:50]}")
            if r["min_pressure"] < -20:
                reason.append(f"min_p={r['min_pressure']:.0f}m")
            print(f"  {r['scenario_id']}: {', '.join(reason)}")

    convergence_rate = counts["converged"] / max(n_total, 1)
    print("\n" + "=" * 60)
    if convergence_rate >= 0.95 and counts["nan_obs"] == 0 and counts["nan_reward"] == 0 and n_errors == 0:
        print(f"VERDICT: PASS (convergence rate {convergence_rate:.1%})")
    elif convergence_rate >= 0.80:
        print(f"VERDICT: MARGINAL (convergence rate {convergence_rate:.1%})")
    else:
        print(f"VERDICT: FAIL (convergence rate {convergence_rate:.1%})")

    out_path = ROOT / "runs" / "stress_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "n_total": n_total, "n_converged": counts["converged"], "convergence_rate": convergence_rate,
        "n_nan_obs": counts["nan_obs"], "n_nan_reward": counts["nan_reward"], "n_pda_failure": counts["pda_failure"],
        "n_pressure_invalid": counts["pressure_invalid"], "n_early_termination": counts["done_early"], "n_errors": n_errors,
    }, indent=2))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
