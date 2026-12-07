#!/usr/bin/env python3
"""Feasibility gate: can fixed policies survive the scenario sets at all?

Runs ``noop`` (all-hold), ``fixed_max`` (every actuator at its top level at
step 0, then hold) and ``noop`` with the model's own ``[CONTROLS]`` enabled
over the first N train and eval scenarios, then a random masked-action scan
that reports every pressure-invalid event. Pressure-invalid rates, service
violation rates and deficit AUC per policy are printed for each split.

Usage:
    python scripts/validation/feasibility_gate.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
from typing import Any, Dict, List

import numpy as np

from scripts import ROOT
from scripts.common import configure_logging, load_config, resolve_scenario_path


def _scenario_split(cfg: Dict[str, Any], split: str, n: int) -> List[Any]:
    from wds.scenarios.library import load_scenarios

    path = resolve_scenario_path(cfg, split, filename=None)
    specs = load_scenarios(path)
    if not specs:
        raise ValueError(f"scenario list empty at {path}")
    return specs[: max(1, n)]


class _Agg:
    def __init__(self) -> None:
        self.steps = 0
        self.steps_with_head = 0
        self.invalid_steps = 0
        self.invalid_episodes = 0
        self.violation_any_steps = 0
        self.violation_frac_sum = 0.0
        self.deficit_aucs: List[float] = []
        self.clip_count_sum = 0
        self.clip_steps = 0
        self.episodes = 0

    def summary(self) -> Dict[str, float]:
        steps, steps_head = max(1, self.steps), max(1, self.steps_with_head)
        return {
            "pressure_invalid_rate": self.invalid_steps / steps,
            "episode_terminate_invalid_rate": self.invalid_episodes / max(1, self.episodes),
            "violation_rate_any": self.violation_any_steps / steps_head,
            "violation_frac_mean": self.violation_frac_sum / steps_head,
            "deficit_auc_mean": float(np.mean(self.deficit_aucs)) if self.deficit_aucs else float("nan"),
            "pressure_clip_mean": self.clip_count_sum / max(1, self.clip_steps),
        }


def _select_action(policy: str, step: int, env, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from wds.envs.catalog import make_hold_action, make_max_action
    from wds.envs.env import sample_valid_action

    if policy == "fixed_max" and step == 0:
        return make_max_action(env.catalog)
    if policy == "random":
        return sample_valid_action(mask, rng)
    return make_hold_action(env.n_actuators)


def _run_policy(*, policy: str, specs: List[Any], env, enable_inp_controls: bool, rng: np.random.Generator) -> _Agg:
    agg = _Agg()
    for spec in specs:
        payload = spec.to_dict(include_hash=True)
        if enable_inp_controls:
            controls = dict(payload.get("controls") or {})
            controls["disable_epanet_controls"] = False
            payload["controls"] = controls
            payload.pop("scenario_hash", None)

        obs, info = env.reset(options={"scenario": payload})
        mask = info["action_mask"]
        ep_deficit, ep_invalid, step = 0.0, False, 0
        while True:
            obs, reward, terminated, truncated, info = env.step(_select_action(policy, step, env, mask, rng))
            mask = info["action_mask"]
            agg.steps += 1
            step += 1
            if info.get("pressure_invalid"):
                agg.invalid_steps += 1
                ep_invalid = True
            if "pressure_clip_count" in info:
                agg.clip_steps += 1
                agg.clip_count_sum += int(info.get("pressure_clip_count", 0))
            min_pressure = info.get("service_min_pressure_m")
            if min_pressure is not None and np.isfinite(float(min_pressure)):
                agg.steps_with_head += 1
                if int(info.get("service_violation_count", 0) or 0) > 0:
                    agg.violation_any_steps += 1
                ep_deficit += float(info.get("service_deficit_mean_m", 0.0) or 0.0)
                agg.violation_frac_sum += float(info.get("service_violation_frac", 0.0) or 0.0)
            if terminated or truncated:
                agg.invalid_episodes += int(ep_invalid)
                break
        agg.deficit_aucs.append(ep_deficit)
        agg.episodes += 1
    return agg


def _random_stress_scan(*, specs: List[Any], env, episodes: int, rng: np.random.Generator) -> None:
    print("\n[random_scan] episodes=", episodes)
    found = 0
    for spec in specs[: max(1, min(episodes, len(specs)))]:
        obs, info = env.reset(options={"scenario": spec.to_dict(include_hash=True)})
        mask = info["action_mask"]
        step = 0
        while True:
            obs, reward, terminated, truncated, info = env.step(_select_action("random", step, env, mask, rng))
            mask = info["action_mask"]
            step += 1
            if info.get("pressure_invalid"):
                p = np.asarray(info.get("junction_pressure_m", []), dtype=np.float32)
                print("[invalid]", "scenario_id=", spec.scenario_id, "step=", step,
                      "reason=", info.get("pressure_invalid_reason"), "junction_id=", info.get("pressure_invalid_junction_id"),
                      "value_m=", info.get("pressure_invalid_value_m"), "penalty=", info.get("pressure_invalid_penalty"),
                      "p_min=", float(p.min()) if p.size else float("nan"), "p_max=", float(p.max()) if p.size else float("nan"),
                      "clip_count=", info.get("pressure_clip_count"))
                found += 1
                break
            if terminated or truncated:
                break
    if found == 0:
        print("[random_scan] no invalid events found")


def main() -> int:
    configure_logging()
    ap = argparse.ArgumentParser(description="Feasibility gate for invalid pressures and service constraints.")
    ap.add_argument("--config", default=str(ROOT / "data" / "networks" / "morganfield" / "configs" / "1_mlp_ppo_small_md.yaml"))
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--random-episodes", type=int, default=3)
    args = ap.parse_args()

    from wds.envs.env import make_env

    cfg = load_config(Path(args.config))
    env = make_env(cfg)
    rng = np.random.default_rng(0)

    print("[gate] config=", args.config)
    print(f"[gate] service_pressure_min_m= {env.service_pressure_min_m:.1f}m (flat design floor)")
    print("[gate] policies=noop,fixed_max,inp_controls")

    for split_name, n in (("train", args.n_train), ("eval", args.n_eval)):
        specs = _scenario_split(cfg, split_name, n)
        print("\n" + "=" * 80 + f"\n[split] {split_name} scenarios={len(specs)}")
        for policy, enable_controls in (("noop", False), ("fixed_max", False), ("noop", True)):
            label = "inp_controls" if enable_controls else policy
            agg = _run_policy(policy=policy, specs=specs, env=env, enable_inp_controls=enable_controls, rng=rng)
            print(f"[{label}] {agg.summary()}")
        if args.random_episodes > 0:
            _random_stress_scan(specs=specs, env=env, episodes=args.random_episodes, rng=rng)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
