#!/usr/bin/env python3
"""EPANET convergence stress test: random masked actions on N training scenarios.

Reports non-finite observations and returns, how each episode ended (PDA
failure, invalid pressure, the pressure floor) and solver exceptions, and
writes ``runs/<net>/stress_test_results.json``. Exits 1 on a FAIL verdict.

Usage:
    python scripts/validation/convergence_stress_test.py --config data/networks/<net>/configs/<run>.yaml --n 300
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import json
import time

import numpy as np

from scripts.common import configure_logging, load_config
from scripts.episodes import play_episode
from scripts.runs import runs_dir_for_config
from wds.paths import resolve_scenario_path
from wds.scenarios.library import load_scenarios


#: termination_reason -> the counter it feeds
_ENDINGS = {"pda_failure": "PDA convergence fail", "pressure_invalid": "Pressure invalid",
            "terminate_below_m": "Terminate (pressure)"}


def run_episode(env, spec, rng: np.random.Generator) -> dict:
    """One :func:`play_episode` row under uniformly random masked actions, plus
    ``converged``: no exception or solver failure, finite return, worst pressure above -20 m.
    The env raises on a non-finite step observation; ``act`` checks the reset one."""
    from wds.envs.env import sample_valid_action

    def act(obs, info):
        if not np.all(np.isfinite(obs)):
            raise FloatingPointError("non-finite observation")
        return sample_valid_action(info["action_mask"], rng)

    try:
        row = play_episode(env, act, spec)
    except Exception as e:  # noqa: BLE001 - the whole point is to catch solver blow-ups
        return {"scenario_id": spec.scenario_id, "converged": False, "error": str(e)}
    row["converged"] = bool(not row["convergence_failure"] and np.isfinite(row["episode_return"]) and row["min_pressure_m"] >= -20.0)
    row["done_early"] = row["episode_length"] < spec.horizon_steps
    return row


def main(argv=None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="data/networks/<net>/configs/<run>.yaml")
    parser.add_argument("--n", type=int, default=300, help="Number of scenarios")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from wds.envs.env import make_env

    cfg = load_config(Path(args.config))
    rng = np.random.default_rng(args.seed)
    scenarios = load_scenarios(resolve_scenario_path(cfg, "train"))[: args.n]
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
    ok = [r for r in results if "error" not in r]
    counts = {"converged": sum(r["converged"] for r in results),
              "nan_return": sum(not np.isfinite(r["episode_return"]) for r in ok),
              "done_early": sum(r["done_early"] for r in ok),
              **{k: sum(r["termination_reason"] == k for r in ok) for k in _ENDINGS}}
    n_errors = n_total - len(ok)
    print("\n" + "=" * 60 + "\nCONVERGENCE STRESS TEST RESULTS\n" + "=" * 60)
    print(f"  Total episodes:          {n_total}")
    print(f"  Converged:               {counts['converged']} ({100 * counts['converged'] / max(n_total, 1):.1f}%)")
    for label, key in (("Non-finite return", "nan_return"), *((v, k) for k, v in _ENDINGS.items()),
                       ("Done early (any cause)", "done_early")):
        print(f"  {label + ':':<25}{counts[key]}")
    print(f"  {'Exceptions:':<25}{n_errors}")

    converged = [r for r in results if r["converged"]]
    if converged:
        min_ps = [r["min_pressure_m"] for r in converged]
        rewards = [r["episode_return"] for r in converged]
        steps = [r["episode_length"] for r in converged]
        print(f"\n--- Converged Episodes ({len(converged)}) ---")
        print(f"  Min pressure:  min={min(min_ps):.1f}m  p5={np.percentile(min_ps, 5):.1f}m  median={np.median(min_ps):.1f}m")
        print(f"  Total reward:  min={min(rewards):.3f}  mean={np.mean(rewards):.3f}  max={max(rewards):.3f}")
        print(f"  Steps:         min={min(steps)}  mean={np.mean(steps):.1f}  max={max(steps)}")
        ratios = [r["fire_ratio"] for r in converged if r["fire_ratio"] is not None]
        if ratios:
            print(f"\n--- Fire Episodes ({len(ratios)}) ---")
            print(f"  Fire ratio:    min={min(ratios):.3f}  mean={np.mean(ratios):.3f}  max={max(ratios):.3f}")

    failed = [r for r in results if not r["converged"]]
    if failed:
        print(f"\n--- Failed Episodes ({len(failed)}) ---")
        for r in failed[:10]:
            why = (f"error:{r['error'][:50]}" if "error" in r else
                   f"return={r['episode_return']}, min_p={r['min_pressure_m']:.0f}m")
            print(f"  {r['scenario_id']}: {why}")

    convergence_rate = counts["converged"] / max(n_total, 1)
    print("\n" + "=" * 60)
    if convergence_rate >= 0.95 and counts["nan_return"] == 0 and n_errors == 0:
        print(f"VERDICT: PASS (convergence rate {convergence_rate:.1%})")
    elif convergence_rate >= 0.80:
        print(f"VERDICT: MARGINAL (convergence rate {convergence_rate:.1%})")
    else:
        print(f"VERDICT: FAIL (convergence rate {convergence_rate:.1%})")

    out_path = runs_dir_for_config(cfg) / "stress_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "n_total": n_total, "n_converged": counts["converged"], "convergence_rate": convergence_rate,
        "n_nan_return": counts["nan_return"], "n_pda_failure": counts["pda_failure"],
        "n_pressure_invalid": counts["pressure_invalid"], "n_early_termination": counts["done_early"], "n_errors": n_errors,
    }, indent=2))
    print(f"\nResults saved to {out_path}")
    return int(convergence_rate < 0.80)


if __name__ == "__main__":
    sys.exit(main())
