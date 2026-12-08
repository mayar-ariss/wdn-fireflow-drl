#!/usr/bin/env python3
"""Train the CONTINUOUS-action PPO agent on a Kentucky water network.

The continuous track: the policy commands a slew-rate-limited POSITION per
actuator, referenced to the design setpoint --
``want = clip(design + a * scale, lo, hi)``, then the move to it is clipped to
one rate-limit step -- so pump speeds and PRV setpoints are fine-tuned to exact
values rather than snapped to a lattice. See :mod:`wds.envs.continuous` for why
that parameterisation is the one that makes this benchmark trainable
(``a = 0`` IS the verified design and is a fixed point, env-enforced rate
limits, no grid to miss).

**NOT A DELTA.** The increment form ``target = clip(current + a * step, lo,
hi)`` makes every constant policy output an INTEGRATOR, which walks the
actuators across their whole range and collapses the network.

Everything not action-space-specific is SHARED with the multi-discrete trainer
(``scripts/train_ppo.py``): the scenario cursor and its shuffled sweep, the
winnable-distribution sampling, episode bookkeeping, the optimizer and its
schedules and the run-artifact contract. The loop
differs only where masks and categorical heads would appear.

Selection discipline: the training curve MIS-RANKS checkpoints on this
benchmark, so never select by ``episode_return_mean``. This trainer runs a
periodic GREEDY paired probe on a fixed scenario subset and logs
``probe_delta_vs_dn`` into ``metrics.jsonl`` as a collapse tripwire; select
checkpoints on the paired evaluation (see :func:`_probe_scenarios`).

Usage::

    python scripts/train_ppo_cont.py --config data/networks/morganfield/configs/c1_mlp_cont.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import functools
import hashlib
import json
import logging
import os
import pickle
import time
from typing import Any, Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np
import yaml

from scripts import ROOT
from scripts.common import (
    resolve_labels_path,
    configure_logging,
    load_config,
    mark_done,
    network_name_from_config,
    resolve_num_workers,
    runs_dir_for_config,
    apply_seed_override,
    find_completed_run,
    training_provenance,
    graph_spec_hash,
)
from scripts.train_ppo import (
    EpisodeStats,
    ScenarioCursor,
    apply_sampling,
    build_optimizer,
    build_ppo_config,
    load_scenario_split,
    ppo_epochs,
    resolve_run_dir,
    scenario_hashes_for,
)

logger = logging.getLogger("train_ppo_cont")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO agent (continuous actions).")
    p.add_argument("--config", required=True)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--max-env-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--force", action="store_true",
                   help="Re-train even if the cache says up-to-date. The key covers the "
                        "RESOLVED config only and is BLIND TO CODE, so an env/reward/trainer "
                        "correctness fix cannot invalidate it and the re-run silently no-ops. "
                        "Equivalent manual lever: delete "
                        "<run-dir>/checkpoints/.run_hash, or scripts.common.purge_run_dir.")
    return p.parse_args(argv)


def _labels_dn_is_comparable(cfg: Dict[str, Any]) -> bool:
    """Is the labels file's ``dn_return`` on THIS run's reward scale?

    ``scenario_labels.json`` carries do-nothing returns under the indicator
    income reward. A run under any other reward (the graded quantile, the
    demand-weighted hinge) that subtracts it is differencing two scales.
    """
    env = cfg.get("env") or {}
    return (str(env.get("band_score_mode", "indicator")) == "indicator"
            and float(env.get("fire_reward_weight", 10.0)) != 0.0)


def _assert_truncation_is_bootstrapped(cfg: Dict[str, Any], ppo_cfg,
                                       *, implements_bootstrap: bool = True) -> None:
    """Refuse a config where ENDING THE EPISODE EARLY is the argmax.

    ``env.solver_failure_is_truncation`` removes the absorbing charge from a
    solver failure; ``rl.buffer.compute_gae`` zeroes the bootstrap on every done
    row and both trainers fold ``truncated`` into ``done``. With a reward
    bounded above by 0 (the demand-weighted hinge) the two together make a crashed solve
    score exactly 0 for every remaining step -- better than any surviving
    continuation. ``ppo.bootstrap_truncation`` is what makes the flag sound.
    """
    if not bool((cfg.get("env") or {}).get("solver_failure_is_truncation", False)):
        return
    if not implements_bootstrap:
        # The MULTI-DISCRETE trainer reads `bootstrap_truncation` into PPOConfig
        # and applies it nowhere, so telling its operator to set the flag would
        # silence this guard and change nothing -- leaving exactly the hazard
        # the guard exists to prevent.
        raise ValueError(
            "env.solver_failure_is_truncation is set, but this trainer does not "
            "implement the truncation bootstrap (only scripts/train_ppo_cont.py "
            "does). Setting ppo.bootstrap_truncation here would silence this "
            "check and add nothing: an un-charged early exit would still score 0 "
            "for every remaining step and beat surviving. Turn the env flag off "
            "so a solver failure pays the absorbing charge, or train on the "
            "continuous track.")
    if getattr(ppo_cfg, "bootstrap_truncation", False):
        return
    raise ValueError(
        "env.solver_failure_is_truncation is set but ppo.bootstrap_truncation is not. "
        "A truncation is folded into `done` and GAE zeroes the bootstrap there, so an "
        "un-charged early exit scores 0 for every remaining step -- under a reward "
        "bounded above by 0 that is better than surviving, and the policy is rewarded "
        "for crashing the hydraulic solver. Set ppo.bootstrap_truncation: true (adds "
        "gamma * V(final_obs) to the truncated transition) or turn the env flag off so "
        "a solver failure pays the absorbing charge.")


def continuous_spec_dir(cfg: Dict[str, Any]) -> Path:
    """``env.spec_dir`` for the continuous track, resolved against the repo root.

    There is no default: raises ``ValueError`` when ``env.spec_dir`` is unset.
    """
    from scripts.common import _guard_network_path

    p = cfg.get("env", {}).get("spec_dir")
    if not p:
        raise ValueError("env.spec_dir must point at the continuous spec directory")
    path = Path(p)
    if not path.is_absolute():
        path = ROOT / path
    _guard_network_path(path, "env.spec_dir")
    return path


def continuous_action_spec_path(cfg: Dict[str, Any]) -> Path:
    """``action_space.continuous_spec``, resolved against the repo root: the file the env loads."""
    p = Path(cfg["action_space"]["continuous_spec"])
    return p if p.is_absolute() else ROOT / p


def _warm_start_bias(cfg: Dict[str, Any], action_spec):
    """Initial commanded position, in action units, from ``ppo.warm_start``.

    ``{prv_delta_m: -5.0, pump_speed: 1.0}`` initialises the policy AT that
    static posture -- starting from a known-good policy with no behaviour-cloning
    pipeline, because reference postures are constants in exactly these
    coordinates. Absent -> ``None`` -> start at the verified DESIGN, which
    is correct on every network where no static posture beats do-nothing.
    """
    ws = cfg.get("ppo", {}).get("warm_start")
    if not ws:
        return None
    bias = np.zeros(action_spec.n, dtype=np.float64)
    d_m = ws.get("prv_delta_m")
    spd = ws.get("pump_speed")
    for k in range(action_spec.n):
        if action_spec.is_pump[k]:
            if spd is not None:
                bias[k] = (float(spd) - action_spec.design[k]) / action_spec.scale[k]
        elif d_m is not None:
            bias[k] = float(d_m) / action_spec.scale[k]
    bias = np.clip(bias, -0.99, 0.99)
    logger.info("warm start: %s -> mean init bias %s", ws, np.round(bias, 3).tolist())
    return bias


def save_checkpoint(path: Path, params, opt_state, rng, env_step: int, update_count: int,
                    provenance: Dict[str, Any] | None = None) -> None:
    """Write a checkpoint, STAMPED with the design and corpus it was trained on.

    ``provenance`` is :func:`scripts.common.training_provenance`. It travels
    inside the pickle so a checkpoint carries its own answer to "what was this
    trained on", independently of whether its run directory is still intact.
    Optional; readers must treat an absent stamp as UNVERIFIED, never as
    matching.
    """
    with open(path, "wb") as f:
        pickle.dump({"params": params, "opt_state": opt_state, "rng": rng,
                     "env_step": env_step, "update_count": update_count,
                     "action_space": "continuous", "provenance": provenance}, f)


def save_run_artifacts(run_dir: Path, cfg, obs_map, action_spec, params, scenario_hashes) -> None:
    import platform

    import jax

    from rl.model_factory import graph_spec_file
    from scripts.run_spec import build_run_spec_md
    from wds.envs.env import observation_norm_fingerprint

    (run_dir / "observation_map.json").write_text(json.dumps(obs_map, indent=2))
    (run_dir / "action_spec_cont.json").write_text(json.dumps(action_spec.to_json(), indent=2))
    # THE GRAPH IS PART OF THE MODEL on a GNN trunk, so it travels with the run
    # like the observation map and the action spec.
    _gs = graph_spec_file(continuous_spec_dir(cfg))
    if _gs.exists():
        (run_dir / "graph_spec.json").write_bytes(_gs.read_bytes())
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    run_spec = build_run_spec_md(
        config=cfg,
        contracts={"obs_contract_hash": obs_map.get("contract_hash", ""),
                   "action_spec_cont_hash": action_spec.hash(),
                   # The observation CONDITIONING actually applied ("none" when
                   # off); an absent stamp is not the same as matching.
                   "graph_spec_hash": graph_spec_hash(continuous_spec_dir(cfg)),
                   "observation_norm_fingerprint": observation_norm_fingerprint(
                       bool((cfg.get("env", {}).get("observation_norm") or {}).get("enabled", False)),
                       obs_map),
                   # DESIGN + CORPUS CONTENT; see `training_provenance`.
                   **training_provenance(cfg, scenario_hashes)},
        runtime={"jax": jax.__version__, "platform": platform.platform(),
                 "python": platform.python_version()},
        seeds={"seed": int(cfg.get("seed", 42))},
        dims={"obs_dim": int(obs_map["obs_dim"]), "n_actuators": action_spec.n, "max_levels": 0},
        network={"type": cfg.get("network", {}).get("type", "mlp"),
                 "n_params": int(sum(x.size for x in jax.tree_util.tree_leaves(params)))},
        replay_schema={},
        action_space={"type": "continuous", "n_actions": action_spec.n,
                      "actuator_ids": action_spec.actuator_ids,
                      "spec_hash": action_spec.hash()},
        hostname=platform.node(),
    )
    run_spec["water_network"] = network_name_from_config(cfg)
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec, indent=2))


# =============================================================================
# Greedy paired probe (a collapse tripwire)
# =============================================================================

def _probe_scenarios(cfg, train_scenarios, n: int) -> List[Any]:
    """A FIXED subset, rescuable-death-first when labels exist.

    A probe on quiet scenarios cannot separate policies (every posture survives
    them); the rescuable deaths are where the whole treatment effect lives, so
    they go first and the remainder is a deterministic slice for coverage.

    **THIS IS A TRIPWIRE, NOT A SELECTOR.** It can rank checkpoints BACKWARDS
    against the reported paired endpoint.

    TWO COMPOUNDING CAUSES, and neither is fixed by a bigger ``n``. Its standard
    error at a handful of scenarios is far larger than the between-checkpoint
    spread, i.e. **too coarse for the signal it is asked to resolve**; and it
    scores TRAIN scenarios the policy is simultaneously training on, so a
    checkpoint that has fit them recently looks better than one that generalises.
    SELECT ON THE PAIRED EVALUATION over a shortlist of checkpoints; use this to
    notice a collapse between checkpoints, which is what it CAN do.
    """
    labels_path = resolve_labels_path(cfg)   # network-pinned
    if not labels_path or n <= 0:
        return list(train_scenarios[:n])
    try:
        labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    except Exception:
        return list(train_scenarios[:n])
    def sid_of(sp):
        return str(sp.scenario_id if hasattr(sp, "scenario_id") else sp.get("scenario_id"))
    # rescue-first, then DEATHS, then the rest: a probe on quiet scenarios
    # cannot separate policies. When `rescuable` is empty (see the sampling
    # note in main), the death set is what carries the signal.
    def _rank(sp):
        lab = labels.get(sid_of(sp), {})
        return 0 if lab.get("rescuable") else (1 if lab.get("died") else 2)
    # DEDUPLICATE: `train_scenarios` is the oversampled SLOT LIST (deaths x2),
    # so a positional slice would put the same scenario in the probe twice and
    # spend probe budget on nothing.
    seen: set = set()
    uniq = []
    for sp in train_scenarios:
        sid = sid_of(sp)
        if sid not in seen:
            seen.add(sid)
            uniq.append(sp)
    resc = [sp for sp in uniq if _rank(sp) <= 1]
    rest = [sp for sp in uniq if _rank(sp) == 2]
    picked = resc[: max(n // 2, 1)] + rest[: n - min(len(resc), max(n // 2, 1))]
    return picked[:n]


def _greedy_probe(cfg, obs_map, action_spec, network, params, scenarios, labels,
                  apply_jit=None, reference=None) -> Dict[str, float]:
    """Greedy rollouts on the probe set: mean return, mean paired delta vs do-nothing.

    ``apply_jit`` is the caller's JITTED ``apply_fn``. Pass it. Without it this
    falls back to an EAGER ``network.apply`` at batch 1, once per step, whose
    dispatch cost dwarfs the jitted call and can dominate total training wall
    clock.

    The fallback is kept so the function still runs standalone, but the trainer
    always passes the jitted one.

    NOT A GPU PROBLEM: the jitted policy forward is a small fraction of the
    EPANET solve in each training step.
    """
    import jax.numpy as jnp

    from rl.networks_cont import eval_action_cont
    from wds.envs.continuous import make_continuous_env

    if apply_jit is None:
        def apply_jit(p, o, train=False):
            return network.apply(p, o, train=train)

    env = make_continuous_env(cfg, observation_map=obs_map, spec=action_spec)
    rows: Dict[str, Dict[str, float]] = {}
    rets, deltas, lens, moved = [], [], [], []
    try:
        for sp in scenarios:
            spec = sp.to_dict(include_hash=True) if hasattr(sp, "to_dict") else sp
            sid = str(spec.get("scenario_id"))
            horizon = int(spec.get("horizon_steps", 288))
            obs, info = env.reset(options={"scenario": spec})
            ret, n_steps, changes = 0.0, 0, 0
            defs, bands = [], []
            for _ in range(horizon):
                out = apply_jit(params, jnp.asarray(obs[None, :]), train=False)
                a = np.asarray(eval_action_cont(out.mean))[0]
                obs, r, term, trunc, info = env.step(a)
                ret += float(r)
                n_steps += 1
                changes += int(info.get("n_actuators_changed", 0))
                defs.append(float(info.get("band_deficit_m", 0.0) or 0.0))
                bands.append(float(info.get("band_fraction", 0.0) or 0.0))
                if term or trunc:
                    break
            rows[sid] = _episode_endpoints(ret, n_steps, defs, bands, horizon,
                                           float(info.get("hinge_cap_m", 25.0) or 25.0),
                                           str(info.get("termination_reason") or "horizon"))
            rets.append(ret)
            lens.append(n_steps)
            moved.append(changes / max(n_steps, 1))
            if reference is None:
                # THE LABELS' dn_return IS AN INDICATOR-INCOME RETURN.
                # Subtracting it under any other reward differences two scales,
                # so it is only emitted when this run's reward matches (see
                # _labels_dn_is_comparable).
                if _labels_dn_is_comparable(cfg):
                    dn = labels.get(sid, {}).get("dn_return")
                    if dn is not None:
                        deltas.append(ret - float(dn))
            elif sid in reference:
                deltas.append(ret - float(reference[sid]["return"]))
    finally:
        env.close()
    out = {"probe_return_mean": float(np.mean(rets)) if rets else float("nan"),
           "probe_len_mean": float(np.mean(lens)) if lens else float("nan"),
           "probe_actuators_changed_per_step": float(np.mean(moved)) if moved else float("nan"),
           "probe_n": len(rets)}
    if deltas:
        out["probe_delta_vs_dn"] = float(np.mean(deltas))
        out["probe_delta_win_rate"] = float(np.mean([d > 0 for d in deltas]))
        # WHICH do-nothing this was subtracted from: the run reference or the
        # labels' `dn_return`. A reader (or `summarize_cont_runs.py`) cannot
        # tell the two apart from the number, so the source is written beside it.
        out["probe_delta_source"] = "run_reference" if reference else "labels_dn_return"
    if reference:
        # REWARD-FREE paired endpoints against a do-nothing
        # reference measured at run start on the SAME scenarios under the SAME
        # env. `probe_delta_vs_dn` above is then a same-reward return delta;
        # these two are the objective's own units.
        dd = [float(reference[s]["band_deficit_horizon"]) - float(rows[s]["band_deficit_horizon"])
              for s in rows if s in reference]
        db = [float(rows[s]["band_horizon"]) - float(reference[s]["band_horizon"])
              for s in rows if s in reference]
        ps = sum(1 for s in rows if s in reference and rows[s]["survived"])
        rs = sum(1 for s in rows if s in reference and reference[s]["survived"])
        if dd:
            out["probe_ddeficit_vs_dn_m"] = float(np.mean(dd))          # + = less deficit
            out["probe_ddeficit_win_rate"] = float(np.mean([d > 0 for d in dd]))
            out["probe_dband_vs_dn"] = float(np.mean(db))
            out["probe_survivors"] = int(ps)
            out["probe_dn_survivors"] = int(rs)
            out["probe_survival_delta"] = int(ps - rs)
            out["probe_solver_truncations"] = int(
                sum(1 for s in rows if rows[s].get("solver_truncated")))
    return out


def _episode_endpoints(ret: float, n_steps: int, defs, bands, horizon: int, cap: float,
                       reason: str) -> Dict[str, float]:
    H = float(max(horizon, 1))
    survived = (reason == "horizon") and n_steps >= horizon
    # A SOLVER FAILURE IS NEITHER. Under `solver_failure_is_truncation` the
    # reward does not charge it, so pricing its remaining steps at the cap and
    # counting it as a collapse would make the probe disagree with the objective
    # it is selecting on. Reported, excluded from both counts.
    truncated = (reason == "pda_failure")
    return {"return": float(ret), "length": int(n_steps),
            "survived": bool(survived), "solver_truncated": bool(truncated),
            "band_horizon": (float(np.mean(bands)) * len(bands) / H) if bands else 0.0,
            "band_deficit_horizon": (float(np.mean(defs)) if truncated and defs else
                                     ((float(np.sum(defs)) + cap * max(0.0, H - len(defs))) / H
                                      if defs else cap))}


def _probe_reference(cfg, obs_map, action_spec, scenarios, run_dir: Path) -> Dict[str, Dict[str, float]]:
    """Do-nothing (``a = 0`` = the verified design) on the probe scenarios,
    under THIS run's env, cached in the run dir.

    Why not the labels' ``dn_return``: those are returns under the indicator
    income reward, so under any other reward the probe would subtract two
    different scales. A reference measured here is reward-matched by
    construction, and the band-deficit / survival endpoints it carries are
    reward-FREE.
    """
    from wds.envs.continuous import make_continuous_env

    cache = run_dir / "probe_reference.json"
    want = {str(sp.scenario_id if hasattr(sp, "scenario_id") else sp.get("scenario_id")) for sp in scenarios}
    if cache.exists():
        try:
            doc = json.loads(cache.read_text(encoding="utf-8"))
            if set(doc.get("rows", {})) >= want:
                return {k: v for k, v in doc["rows"].items() if k in want}
        except Exception:                                       # noqa: BLE001
            pass
    env = make_continuous_env(cfg, observation_map=obs_map, spec=action_spec)
    rows: Dict[str, Dict[str, float]] = {}
    try:
        for sp in scenarios:
            spec = sp.to_dict(include_hash=True) if hasattr(sp, "to_dict") else sp
            sid = str(spec.get("scenario_id"))
            horizon = int(spec.get("horizon_steps", 288))
            obs, info = env.reset(options={"scenario": spec})
            ret, n_steps, defs, bands = 0.0, 0, [], []
            for _ in range(horizon):
                obs, r, term, trunc, info = env.step(np.zeros(action_spec.n))
                ret += float(r)
                n_steps += 1
                defs.append(float(info.get("band_deficit_m", 0.0) or 0.0))
                bands.append(float(info.get("band_fraction", 0.0) or 0.0))
                if term or trunc:
                    break
            rows[sid] = _episode_endpoints(ret, n_steps, defs, bands, horizon,
                                           float(info.get("hinge_cap_m", 25.0) or 25.0),
                                           str(info.get("termination_reason") or "horizon"))
    finally:
        env.close()
    cache.write_text(json.dumps({"policy": "do_nothing (a = 0)", "rows": rows}, indent=1),
                     encoding="utf-8")
    return rows


# =============================================================================
# PPO update
# =============================================================================

def ppo_update(params, opt_state, rng, *, buffer, last_obs, ppo_cfg, apply_fn,
               update_step_jit):
    """One PPO phase over a full buffer (continuous batches carry no mask)."""
    import jax.numpy as jnp

    from rl.buffer import ppo_batch_cont_to_jax

    last_value = np.asarray(apply_fn(params, jnp.asarray(last_obs), train=False).value.squeeze(-1))
    buffer.compute_returns_and_advantages(last_value=last_value, gamma=ppo_cfg.gamma,
                                          gae_lambda=ppo_cfg.gae_lambda)
    return ppo_epochs(
        params, opt_state, rng, buffer=buffer, ppo_cfg=ppo_cfg, update_step_jit=update_step_jit,
        to_jax=ppo_batch_cont_to_jax)


# =============================================================================
# Main
# =============================================================================

def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv)
    cfg = load_config(Path(args.config))
    collection = cfg.setdefault("collection", {})
    if args.num_envs is not None:
        collection["num_envs"] = args.num_envs
    if collection.get("num_envs") in (None, 0, "auto"):
        collection["num_envs"] = resolve_num_workers()
    if args.max_env_steps is not None:
        collection["max_env_steps"] = args.max_env_steps
    network_name_from_config(cfg)  # network pin, before anything else runs

    # `env:` and `scenarios:` come in through `!include`, so the continuous
    # track's two overrides are applied here rather than duplicating those two
    # files per track: the spec dir (the AUGMENTED observation map lives there)
    # and the winnable-distribution sampling block.
    acfg = cfg.get("action_space", {})
    if acfg.get("spec_dir"):
        cfg.setdefault("env", {})["spec_dir"] = acfg["spec_dir"]
    if cfg.get("scenario_sampling"):
        cfg.setdefault("scenarios", {})["sampling"] = cfg["scenario_sampling"]
    if cfg.get("env_scenario_baseline"):
        cfg.setdefault("env", {})["scenario_baseline"] = cfg["env_scenario_baseline"]

    _sc_seed = collection.get("scenario_seed", collection.get("base_seed"))
    if _sc_seed is None:
        _sc_seed = int(cfg.get("seed", 42))
    collection["scenario_seed"] = int(_sc_seed)
    collection["scenario_shuffle"] = bool(collection.get("scenario_shuffle", True))

    # --seed MUST reach the hashed config and the run NAME, not just the PRNG.
    # Every shipped continuous config pins `collection.base_seed`, which is the
    # mode where, without this, a second `--seed` would SILENTLY NO-OP on the
    # first seed's checkpoints. See `scripts.common.apply_seed_override`.
    run_name, seed = apply_seed_override(cfg, args.seed, "ppo_cont_run")
    run_cfg = cfg.get("run", {})
    run_output_dir = Path(run_cfg.get("output_dir", str(runs_dir_for_config(cfg))))
    train_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    # Look across the base dir AND its numeric forks: `resolve_run_dir` may have
    # forked a previous run, and `mark_done` stamps the FORK, so checking only
    # the base name misses a completed identical run forever (see
    # `scripts.common.find_completed_run`).
    _done = find_completed_run(run_output_dir, run_name, train_hash)
    if _done is not None and not args.force:
        print(f"  Up-to-date ({_done.name}) — skipping; pass --force to re-train "
              f"(the key does not cover the trainer CODE)")
        return

    np.random.seed(seed)

    import jax
    import jax.numpy as jnp

    from scripts.logger import JsonlLogger
    from rl.buffer import RolloutBufferCont
    from rl.model_factory import build_actor_critic_cont
    from rl.networks_cont import make_rollout_step_cont
    from rl.ppo import make_ppo_update_step
    from rl.ppo_cont import ppo_loss_cont
    from wds.envs.continuous import ContinuousActionSpec, make_continuous_env
    from wds.envs.vector_env import VectorEnv

    logger.info("JAX devices: %s", jax.devices())

    spec_dir = continuous_spec_dir(cfg)
    obs_map = json.loads((spec_dir / "observation_map.json").read_text(encoding="utf-8"))
    obs_dim = int(obs_map["obs_dim"])
    action_spec = ContinuousActionSpec.from_json(continuous_action_spec_path(cfg))
    logger.info("Observation dim: %d, continuous action dims: %d (%d pump / %d PRV)",
                obs_dim, action_spec.n, int(action_spec.is_pump.sum()),
                int((~action_spec.is_pump).sum()))

    train_scenarios, train_path = load_scenario_split(cfg, "train")
    # The corpus AS LOADED, before the sampling block rewrites `train_scenarios`
    # into an oversampled slot list. Needed for `train_corpus_hash`.
    _raw_train_scenarios = list(train_scenarios)
    # log the RESOLVED corpus: a run scored against the wrong network's fires is
    # otherwise indistinguishable in the log from a correct one
    logger.info("Loaded %d training scenarios from %s",
                len(train_scenarios), train_path)

    labels: Dict[str, Any] = {}
    sampling = cfg.get("scenarios", {}).get("sampling")
    _lp = resolve_labels_path(cfg)   # network-pinned
    if sampling and _lp is not None and Path(_lp).exists():
        labels = json.loads(Path(_lp).read_text(encoding="utf-8"))
        # WHICH scenarios get oversampled. `rescuable` means "a STATIC
        # posture at +-delta rescued this do-nothing death", and that set can
        # be EMPTY on a design whose floor is set by the source grade rather
        # than by the valves (a uniform PRV lift moves the mean but not the
        # network MINIMUM); oversampling it would then boost nothing.
        # `deaths` is the honest target for a policy that is not
        # cloning a posture: those are the episodes where control can change
        # the outcome, whether or not a static lift could.
        train_scenarios = apply_sampling(cfg, train_scenarios, labels,
                                         str(sampling.get("oversample", "deaths")))
    elif sampling and _lp is not None:
        # train_hash sees only the path string, so falling back to the full corpus
        # here would train a different distribution under the same hash.
        raise FileNotFoundError(
            f"scenarios.sampling.labels_path {_lp} does not exist; run "
            f"scripts/data/compute_scenario_baselines.py for this corpus first")
    elif sampling:
        logger.warning("scenarios.sampling has no labels_path; training on the full corpus")

    scenario_hashes = scenario_hashes_for(cfg, train_scenarios=train_scenarios,
                                          raw_train_scenarios=_raw_train_scenarios)

    run_dir = resolve_run_dir(run_output_dir, run_name)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", run_dir)

    ppo_cfg = build_ppo_config(cfg)   # refuses per_head_clipping and the other unimplemented options
    _assert_truncation_is_bootstrapped(cfg, ppo_cfg)
    # WHAT THE CONFIG RESOLVES TO, not what it declares (see
    # rl.model_factory.describe_network_config).
    from rl.model_factory import describe_network_config
    logger.info("network resolves to: %s", describe_network_config(cfg))
    network = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=action_spec.n, spec_dir=spec_dir,
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)),
        mean_init_bias=_warm_start_bias(cfg, action_spec))
    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    params = network.init(init_rng, jnp.zeros((1, obs_dim)))
    logger.info("Network initialized: %s parameters",
                f"{sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    save_run_artifacts(run_dir, cfg, obs_map, action_spec, params, scenario_hashes)
    # Same stamp the run_spec carries, travelling INSIDE every checkpoint so a
    # .pkl answers "what design and corpus was this trained on" on its own.
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(
        ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer, loss_fn=ppo_loss_cont))
    # The gradient path above is jitted; these jit the two other hot paths --
    # the per-step rollout forward+sample (fused into one dispatch) and the
    # once-per-rollout GAE bootstrap value. `apply_fn` itself stays UNJITTED
    # for `make_ppo_update_step`, which traces it inside the outer jit;
    # jitting it there would only nest.
    rollout_step_jit = make_rollout_step_cont(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    num_envs = int(collection.get("num_envs", 8))
    buffer = RolloutBufferCont(ppo_cfg.rollout_steps, num_envs, obs_dim, action_spec.n)

    _ret_acc = np.zeros(num_envs, dtype=np.float64)
    _rn = {"count": 1e-4, "mean": 0.0, "m2": 1.0}

    def _rn_update(x: np.ndarray) -> None:
        n = x.size
        if n == 0:
            return
        bm, bv = float(x.mean()), float(x.var())
        d = bm - _rn["mean"]
        tot = _rn["count"] + n
        _rn["mean"] += d * n / tot
        _rn["m2"] += bv * n + d * d * _rn["count"] * n / tot
        _rn["count"] = tot

    env = VectorEnv(
        functools.partial(make_continuous_env, cfg, observation_map=obs_map, spec=action_spec),
        num_envs=num_envs, base_seed=int(collection.get("base_seed", 123)))
    cursor = ScenarioCursor(train_scenarios, seed=int(collection["scenario_seed"]),
                            shuffle=bool(collection["scenario_shuffle"]))

    checkpoint_every = int(cfg.get("checkpoint", {}).get("every_env_steps", 50000))
    probe_scenarios = _probe_scenarios(cfg, train_scenarios,
                                       int(cfg.get("checkpoint", {}).get("probe_scenarios", 12)))
    # a reward-matched, reward-free do-nothing reference for the probe
    probe_reference: Dict[str, Dict[str, float]] = {}
    if probe_scenarios:
        # SAY WHAT THE PROBE IS AND IS NOT, in the run's own log: it is scored on
        # TRAIN scenarios the policy is training on, and it can rank checkpoints
        # backwards against the paired endpoint (see _probe_scenarios).
        logger.warning(
            "probe: %d TRAIN scenarios -- a COLLAPSE TRIPWIRE, not a checkpoint "
            "selector (it can rank checkpoints inversely to the paired endpoint, "
            "and its SE is far larger than the between-checkpoint spread). "
            "Select on the paired evaluation.", len(probe_scenarios))
        try:
            probe_reference = _probe_reference(cfg, obs_map, action_spec, probe_scenarios, run_dir)
            logger.info("probe reference (do-nothing, this env): %d scenarios, %d survive, "
                        "mean band deficit %.3f m",
                        len(probe_reference),
                        sum(1 for v in probe_reference.values() if v["survived"]),
                        float(np.mean([v["band_deficit_horizon"] for v in probe_reference.values()])))
        except Exception as e:                                  # noqa: BLE001
            logger.warning("probe reference failed (%s); falling back to labels' dn_return", e)
    metrics_logger = JsonlLogger(run_dir / "logs" / "metrics.jsonl")
    episodes_logger = JsonlLogger(run_dir / "logs" / "episodes.jsonl")

    logger.info("Starting continuous PPO: num_envs=%d rollout=%d epochs=%d minibatch=%d "
                "max_env_steps=%d entropy=%g init_log_std=%g probe_scenarios=%d",
                num_envs, ppo_cfg.rollout_steps, ppo_cfg.n_epochs, ppo_cfg.minibatch_size,
                max_env_steps, ppo_cfg.entropy_coef,
                float(cfg.get("ppo", {}).get("init_log_std", -1.2)), len(probe_scenarios))

    _n_clipped = 0
    _n_terminal_over = 0
    _crashed = False
    _interrupted = False
    obs, infos = env.reset(options=cursor.next_options(num_envs))
    stats = EpisodeStats(num_envs)
    env_step = 0
    update_count = 0
    last_checkpoint_step = 0
    t0 = time.time()

    try:
        while env_step < max_env_steps:
            for _ in range(ppo_cfg.rollout_steps):
                action, log_prob, _, value, rng = rollout_step_jit(
                    params, jnp.asarray(obs), rng)
                action_np = np.asarray(action)

                next_obs, reward, terminated, truncated, infos = env.step(action_np)
                done = terminated | truncated

                # BOOTSTRAP A SOLVER-FAILURE TRUNCATION (opt-in). `compute_gae`
                # zeroes the bootstrap on every done row, so without this an
                # un-charged early exit scores 0 for all remaining steps --
                # which, under a reward bounded above by 0, beats surviving.
                # Add gamma * V(s_final) using the FINAL observation, i.e.
                # before `reset_subset` overwrites it below.
                #
                # THE MASK IS THE ENV'S OWN FLAG, NOT `truncated & ~terminated`.
                # `WDSEnv` reports the natural 288-step HORIZON as `truncated`
                # too, so that mask would select every SURVIVING episode's last
                # step and bootstrap none of the solver failures. Bootstrapping
                # the horizon is wrong on this MDP twice over -- the day
                # genuinely ends (the reward charges a death as
                # `-C x (horizon - step)`, i.e. finite-horizon) and the clock IS
                # observed (`fire_phase` carries t/288), which is the textbook
                # argument against bootstrapping a time limit -- and it would
                # inject gamma*V at a state that never appears as a buffer row,
                # so V there is unconstrained extrapolation landing on
                # SURVIVORS ONLY.
                _solver_trunc = np.array(
                    [bool((infos[i] or {}).get("solver_failure_truncated", False))
                     for i in range(num_envs)], dtype=bool)
                _trunc_idx = np.flatnonzero(_solver_trunc & truncated & ~terminated)
                _boot = np.zeros_like(np.asarray(reward, dtype=np.float64))
                if ppo_cfg.bootstrap_truncation and _trunc_idx.size:
                    _vf = np.asarray(apply_fn_jit(
                        params, jnp.asarray(next_obs[_trunc_idx]), train=False).value.squeeze(-1))
                    _boot[_trunc_idx] = ppo_cfg.gamma * _vf

                # THE VecNormalize REWARD CLIP, WITH TERMINAL ROWS EXEMPT.
                #
                # `EpanetControlEnv._assert_absorbing_dominance` RAISES a ValueError to
                # guarantee that dying can never beat surviving. Clipping terminal rows
                # here would apply a NON-AFFINE transform the env cannot see and destroy
                # that ordering: every early enough death would store the identical
                # clipped value, so a collapse at step 70 and one at step 162 would be
                # byte-identical to the optimiser.
                #
                # The clip's PURPOSE is bounding the per-step variance the running
                # normaliser has to absorb, and the absorbing charge is not a per-step
                # reward -- it is a one-shot lump many times the per-step scale. Exempting
                # terminal rows keeps the variance control on live steps, where it belongs,
                # and lets the charge through at its true magnitude, which is the ONLY way
                # the env's assertion survives into the buffer. `reward_clip` is a
                # PPOConfig field so the bound is explicit and stamped rather than a
                # literal; `None` disables the clip entirely.
                if ppo_cfg.normalize_returns:
                    _ret_acc[:] = _ret_acc * ppo_cfg.gamma + reward
                    _rn_update(_ret_acc)
                    _rn_std = float(np.sqrt(max(_rn["m2"] / _rn["count"], 1e-8)))
                    _scaled = np.asarray(reward, dtype=np.float64) / (_rn_std + 1e-8)
                    _live = ~np.asarray(done, dtype=bool)
                    buffer_reward = _scaled.copy()
                    if ppo_cfg.reward_clip is not None:
                        _c = float(ppo_cfg.reward_clip)
                        buffer_reward[_live] = np.clip(_scaled[_live], -_c, _c)
                        _n_clipped += int((np.abs(_scaled[_live]) > _c).sum())
                        _n_terminal_over += int((np.abs(_scaled[~_live]) > _c).sum())
                    _ret_acc[np.asarray(done)] = 0.0
                else:
                    buffer_reward = reward
                # the critic predicts NORMALISED returns, so the bootstrap is
                # added after the normalisation, in the same units
                if _boot.any():
                    buffer_reward = np.asarray(buffer_reward, dtype=np.float64) + _boot

                stats.update(reward, infos)
                for i in np.flatnonzero(done):
                    episodes_logger.log(stats.finish(int(i), infos[i], env_step))
                done_idx = np.flatnonzero(done)
                if done_idx.size:
                    reset_obs, _reset_infos = env.reset_subset(done_idx, cursor.next_options(len(done_idx)))
                    next_obs[done_idx] = reset_obs

                buffer.add(obs=obs, action=action_np, reward=buffer_reward, done=done,
                           value=np.asarray(value), log_prob=np.asarray(log_prob))
                obs = next_obs
                env_step += num_envs

            params, opt_state, rng, agg, n_updates = ppo_update(
                params, opt_state, rng, buffer=buffer, last_obs=obs, ppo_cfg=ppo_cfg,
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit)
            update_count += n_updates
            if agg:
                # WHAT THE REWARD CLIP TOUCHED. `reward_clip_terminal_over` must
                # stay 0 by construction (terminal rows are exempt); it is logged
                # so the exemption is verifiable from the artifact rather than
                # trusted.
                agg["reward_clip_live_events"] = int(_n_clipped)
                agg["reward_clip_terminal_over"] = int(_n_terminal_over)
                if ppo_cfg.normalize_returns:
                    agg["return_norm_std"] = float(np.sqrt(max(_rn["m2"] / _rn["count"], 1e-8)))
                agg.update({"env_step": env_step, "update_count": update_count,
                            "elapsed_s": time.time() - t0, "action_space": "continuous"})
                agg.update(cursor.coverage())
                if stats.finished_returns:
                    agg["episode_return_mean"] = float(np.mean(stats.finished_returns[-100:]))
                    agg["episode_length_mean"] = float(np.mean(stats.finished_lengths[-100:]))
                metrics_logger.log(agg)
                if update_count % 10 == 0:
                    logger.info(
                        "Step %s | Return %.2f | Len %.0f | Ent %.2f | Std %.3f | Clip %.3f | "
                        "EV %.3f | |a| %.3f | sat %.3f",
                        f"{env_step:,}", agg.get("episode_return_mean", 0.0),
                        agg.get("episode_length_mean", 0.0), agg.get("entropy", 0.0),
                        agg.get("policy_std_mean", 0.0), agg.get("clip_fraction", 0.0),
                        agg.get("explained_variance", 0.0), agg.get("action_abs_mean", 0.0),
                        agg.get("action_saturation", 0.0))

            if env_step - last_checkpoint_step >= checkpoint_every:
                save_checkpoint(run_dir / "checkpoints" / f"step_{env_step}.pkl",
                                params, opt_state, rng, env_step, update_count, provenance=_provenance)
                last_checkpoint_step = env_step
                if probe_scenarios:
                    try:
                        pr = _greedy_probe(cfg, obs_map, action_spec, network, params,
                                           probe_scenarios, labels, apply_jit=apply_fn_jit,
                                           reference=probe_reference or None)
                        pr["env_step"] = env_step
                        metrics_logger.log(pr)
                        logger.info("probe @%s: return %.1f len %.0f delta_vs_dn %s "
                                    "ddeficit %s m surv %s/%s moves/step %.1f", f"{env_step:,}",
                                    pr["probe_return_mean"], pr["probe_len_mean"],
                                    f"{pr['probe_delta_vs_dn']:+.1f}" if "probe_delta_vs_dn" in pr else "n/a",
                                    f"{pr['probe_ddeficit_vs_dn_m']:+.3f}" if "probe_ddeficit_vs_dn_m" in pr else "n/a",
                                    pr.get("probe_survivors", "n/a"), pr.get("probe_dn_survivors", "n/a"),
                                    pr["probe_actuators_changed_per_step"])
                    except Exception as e:
                        logger.warning("probe failed: %s", e)
                logger.info("Saved checkpoint at step %s", f"{env_step:,}")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        _interrupted = True
    except BaseException:
        _crashed = True
        logger.exception("Training FAILED with an unhandled exception")
        raise
    finally:
        # env.close() must run on EVERY path -- it removes this run's
        # TEMP/wdsrl_epanet_ctl_* workdir.
        try:
            cov = cursor.coverage()
            logger.info("Scenarios seen %d/%d (%.1f%%)", cov["scenarios_seen"],
                        cov["scenarios_total"], 100.0 * cov["scenario_coverage"])
        finally:
            env.close()

        # A CRASHED RUN MUST NOT LOOK COMPLETE -- see train_ppo.py for the rationale.
        if _crashed:
            logger.error(
                "Run CRASHED at env_step %s -- NOT writing final.pkl and NOT marking done. "
                "The run dir %s is incomplete; inspect logs/metrics.jsonl.",
                f"{env_step:,}", run_dir)
        else:
            save_checkpoint(run_dir / "checkpoints" / "final.pkl", params, opt_state, rng,
                            env_step, update_count, provenance=_provenance)
            if _interrupted:
                logger.info("Interrupted at step %s: final.pkl written, run NOT marked done.",
                            f"{env_step:,}")
            else:
                logger.info("Training complete. Final step: %s", f"{env_step:,}")
                mark_done(run_dir / "checkpoints", train_hash)


if __name__ == "__main__":
    main()
