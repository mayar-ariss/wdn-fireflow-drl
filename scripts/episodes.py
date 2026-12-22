"""One episode, played the same way for the policy evaluation, the do-nothing bar,
and the scenario labels, so a row means the same thing in each."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np

from scripts.paired_stats import horizon_endpoints


def play_in_parallel(play_chunk: Callable[[list], List[Dict[str, Any]]], scenarios: list,
                     num_workers: int) -> List[Dict[str, Any]]:
    """The rows of ``play_chunk(scenarios)``, in order, from up to ``num_workers`` processes:
    one chunk each, so one env each. Spawned: a fork of a process that runs JAX can hang."""
    if num_workers <= 1 or len(scenarios) < 2:
        return play_chunk(scenarios)
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    size = -(-len(scenarios) // num_workers)
    chunks = [scenarios[i:i + size] for i in range(0, len(scenarios), size)]
    with ProcessPoolExecutor(len(chunks), mp_context=get_context("spawn")) as pool:
        return [row for rows in pool.map(play_chunk, chunks) for row in rows]


def play_episode(env, act: Callable[[Any, Dict[str, Any]], Any], scenario) -> Dict[str, Any]:
    """Play ``act(obs, info) -> action`` on ``scenario`` until the day ends; one row.

    Every metric is over the steps taken, not the reset state. A step draws fire
    flow when ``fire_injected_total_lps > 0``: ``fire_ratio`` averages delivery
    over those steps (None on a day with none) and ``band_quiet`` the band over
    the rest.
    """
    spec = scenario.to_dict(include_hash=True) if hasattr(scenario, "to_dict") else scenario
    horizon = int(spec["horizon_steps"])
    obs, info = env.reset(options={"scenario": spec})
    ret, viol_steps, deficit_auc = 0.0, 0, 0.0
    bands, defs, quiet, fire, minp, tank, moved = [], [], [], [], [], [], []
    for _ in range(horizon):
        action = act(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += float(reward)
        moved.append(int(np.count_nonzero(action)))      # level 0 is hold
        bands.append(float(info["band_fraction"]))
        defs.append(float(info["band_deficit_m"]))
        minp.append(float(info["service_min_pressure_m"]))
        tank.append(float(info["tank_min_level_frac"]))
        viol_steps += float(info["service_violation_count"]) > 0
        deficit_auc += float(info["service_deficit_sum_m"])
        if float(info["fire_injected_total_lps"]) > 0:
            fire.append(float(info["fire_flow_served_ratio"]))
        else:
            quiet.append(bands[-1])
        if terminated or truncated:
            break
    n = len(bands)
    reason = str(info.get("termination_reason") or ("horizon" if n >= horizon else "unknown"))
    return {
        "scenario_id": spec.get("scenario_id"),
        "tier": ((spec.get("fire") or {}).get("metadata") or {}).get("tier"),
        "episode_return": ret,
        "episode_length": n,
        "termination_reason": reason,
        # the solver's own status, not a pressure threshold
        "convergence_failure": reason == "pda_failure",
        **horizon_endpoints(bands, defs, n, horizon, float(info.get("hinge_cap_m", 25.0)), reason),
        "band_full": float(np.mean(bands)) if n else None,
        "band_quiet": float(np.mean(quiet)) if quiet else None,
        "min_pressure_m": min(minp) if n else None,
        "violation_steps": int(viol_steps),
        "deficit_auc": deficit_auc,
        "fire_ratio": float(np.mean(fire)) if fire else None,
        "tank_min_frac": min(tank) if n else None,
        "actuators_changed_per_step": float(np.mean(moved)) if n else 0.0,
    }
