#!/usr/bin/env python3
"""Train the continuous-action PPO agent on a Kentucky water network.

The policy commands a slew-rate-limited position per actuator, referenced to
the design setpoint: ``want = clip(design + a * scale, lo, hi)``, with the move
clipped to one rate-limit step (see :mod:`wds.envs.continuous`). Not a delta:
``target = current + a * step`` integrates any constant output and walks the
actuators into collapse. Everything else is shared through ``scripts/train_common.py``.

The training curve mis-ranks checkpoints, so never select on
``episode_return_mean``; the periodic greedy probe (``probe_delta_vs_dn``) is a
collapse tripwire. Select on the paired evaluation (see :func:`_probe_scenarios`).

Usage::

    python scripts/train_ppo_cont.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import functools
import json
import logging
import os
import time
from typing import Any, Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np
import yaml

from scripts import ROOT
from scripts.common import configure_logging, load_config
from scripts.provenance import graph_spec_hash, training_provenance
from scripts.train_common import (
    EpisodeStats, ReturnNormalizer, ScenarioCursor, apply_cli_overrides, apply_sampling,
    assert_truncation_is_bootstrapped, build_optimizer, build_ppo_config, finish_run,
    load_labels, load_scenario_split, ppo_update, prepare_run, resolve_run_dir, save_checkpoint,
    scenario_hashes_for,
)
from wds.paths import network_name_from_config, resolve_labels_path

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
                        "<run-dir>/checkpoints/.run_hash, or scripts.runs.purge_run_dir.")
    return p.parse_args(argv)


def continuous_spec_dir(cfg: Dict[str, Any]) -> Path:
    """``env.spec_dir`` for the continuous track, resolved against the repo root.

    There is no default: raises ``ValueError`` when ``env.spec_dir`` is unset.
    """
    from wds.paths import _guard_network_path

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


def save_run_artifacts(run_dir: Path, cfg, obs_map, action_spec, params, scenario_hashes) -> None:
    import platform

    import jax

    from rl.model_factory import graph_spec_file
    from scripts.run_spec import build_run_spec_md
    from wds.envs.env import observation_norm_fingerprint

    (run_dir / "observation_map.json").write_text(json.dumps(obs_map, indent=2))
    (run_dir / "action_spec_cont.json").write_text(json.dumps(action_spec.to_json(), indent=2))
    # the graph is part of a GNN model, so it travels with the run
    _gs = graph_spec_file(continuous_spec_dir(cfg))
    if _gs.exists():
        (run_dir / "graph_spec.json").write_bytes(_gs.read_bytes())
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    run_spec = build_run_spec_md(
        config=cfg,
        contracts={"obs_contract_hash": obs_map.get("contract_hash", ""),
                   "action_spec_cont_hash": action_spec.hash(),
                   # observation conditioning applied ("none" when off);
                   # an absent stamp is not matching
                   "graph_spec_hash": graph_spec_hash(continuous_spec_dir(cfg)),
                   "observation_norm_fingerprint": observation_norm_fingerprint(
                       bool((cfg.get("env", {}).get("observation_norm") or {}).get("enabled", False)),
                       obs_map),
                   # design + corpus content; see `training_provenance`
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

def _probe_scenarios(labels: Dict[str, Any] | None, train_scenarios, n: int) -> List[Any]:
    """A fixed probe subset, rescuable deaths first when labels exist.

    Quiet scenarios cannot separate policies, so rescuable deaths go first and the
    rest is a deterministic slice.

    This is a TRIPWIRE, NOT A SELECTOR: its SE dwarfs the between-checkpoint
    spread and it scores train scenarios, so it can rank checkpoints backwards.
    Select on the paired evaluation.
    """
    if not labels or n <= 0:
        return list(train_scenarios[:n])
    def sid_of(sp):
        return str(sp.scenario_id if hasattr(sp, "scenario_id") else sp.get("scenario_id"))
    # rescue-first, then deaths (the signal when `rescuable` is empty), then the rest
    def _rank(sp):
        lab = labels.get(sid_of(sp), {})
        return 0 if lab.get("rescuable") else (1 if lab.get("died") else 2)
    # deduplicate: `train_scenarios` is the oversampled slot list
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

    Pass ``apply_jit`` (the caller's jitted ``apply_fn``): the eager fallback runs
    a batch-1 ``network.apply`` per step and can dominate training wall clock.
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
                # fallback: the labels' do-nothing return (measured under h1_bar)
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
        # the number alone does not say which do-nothing it was subtracted from
        out["probe_delta_source"] = "run_reference" if reference else "labels_dn_return"
    if reference:
        # reward-free paired endpoints against the run-start do-nothing reference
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
    # a solver failure is neither survival nor collapse: the reward may not charge
    # it, so it is reported and excluded from both counts
    truncated = (reason == "pda_failure")
    return {"return": float(ret), "length": int(n_steps),
            "survived": bool(survived), "solver_truncated": bool(truncated),
            "band_horizon": (float(np.mean(bands)) * len(bands) / H) if bands else 0.0,
            "band_deficit_horizon": (float(np.mean(defs)) if truncated and defs else
                                     ((float(np.sum(defs)) + cap * max(0.0, H - len(defs))) / H
                                      if defs else cap))}


def _probe_reference(cfg, obs_map, action_spec, scenarios, run_dir: Path) -> Dict[str, Dict[str, float]]:
    """Do-nothing (``a = 0``, the verified design) on the probe scenarios under
    this run's env, cached in the run dir.

    Unlike the labels' ``dn_return`` (measured under h1_bar's env), this is
    reward-matched by construction.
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
# Main
# =============================================================================

def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(Path(args.config)), args)
    network_name_from_config(cfg)  # network pin, before anything else runs

    # `env:` and `scenarios:` come in through `!include`, so this track's spec dir
    # and sampling overrides are applied here instead of duplicating those files.
    acfg = cfg.get("action_space", {})
    if acfg.get("spec_dir"):
        cfg.setdefault("env", {})["spec_dir"] = acfg["spec_dir"]
    if cfg.get("scenario_sampling"):
        cfg.setdefault("scenarios", {})["sampling"] = cfg["scenario_sampling"]

    prepared = prepare_run(cfg, args, "ppo_cont_run")
    if prepared is None:
        return
    run_name, seed, run_output_dir, train_hash = prepared
    collection = cfg["collection"]

    np.random.seed(seed)

    import jax
    import jax.numpy as jnp

    from scripts.logger import JsonlLogger
    from rl.buffer import RolloutBufferCont, ppo_batch_cont_to_jax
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
    # the corpus as loaded, before sampling rewrites it (for `train_corpus_hash`)
    _raw_train_scenarios = list(train_scenarios)
    # log the resolved corpus, or a run on the wrong network's fires looks correct
    logger.info("Loaded %d training scenarios from %s",
                len(train_scenarios), train_path)

    labels: Dict[str, Any] = {}
    sampling = cfg.get("scenarios", {}).get("sampling")
    _lp = resolve_labels_path(cfg)   # network-pinned
    if sampling and _lp is not None and Path(_lp).exists():
        labels = load_labels(cfg, _raw_train_scenarios)
        # default `deaths`: `rescuable` (a static posture rescued it) can be empty
        # on this design, and deaths are where control can change the outcome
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
    assert_truncation_is_bootstrapped(cfg, ppo_cfg)
    # log what the config resolves to, not what it declares
    from rl.model_factory import describe_network_config
    logger.info("network resolves to: %s", describe_network_config(cfg))
    network = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=action_spec.n, spec_dir=spec_dir,
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)))
    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    params = network.init(init_rng, jnp.zeros((1, obs_dim)))
    logger.info("Network initialized: %s parameters",
                f"{sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    save_run_artifacts(run_dir, cfg, obs_map, action_spec, params, scenario_hashes)
    # the run_spec's provenance stamp, also stored inside every checkpoint
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(
        ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer, loss_fn=ppo_loss_cont))
    # `apply_fn` stays unjitted for `make_ppo_update_step`, which traces it inside
    # its own jit; the rollout step and GAE bootstrap value are jitted here.
    rollout_step_jit = make_rollout_step_cont(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    num_envs = int(collection.get("num_envs", 8))
    buffer = RolloutBufferCont(ppo_cfg.rollout_steps, num_envs, obs_dim, action_spec.n)

    normalizer = ReturnNormalizer(num_envs, ppo_cfg)

    env = VectorEnv(
        functools.partial(make_continuous_env, cfg, observation_map=obs_map, spec=action_spec),
        num_envs=num_envs, base_seed=int(collection.get("base_seed", 123)))
    cursor = ScenarioCursor(train_scenarios, seed=int(collection["scenario_seed"]),
                            shuffle=bool(collection["scenario_shuffle"]))

    checkpoint_every = int(cfg.get("checkpoint", {}).get("every_env_steps", 50000))
    probe_scenarios = _probe_scenarios(labels, train_scenarios,
                                       int(cfg.get("checkpoint", {}).get("probe_scenarios", 12)))
    # a reward-matched, reward-free do-nothing reference for the probe
    probe_reference: Dict[str, Dict[str, float]] = {}
    if probe_scenarios:
        # say in the run log what the probe is (see _probe_scenarios)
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

                # BOOTSTRAP A SOLVER-FAILURE TRUNCATION (opt-in): GAE zeroes done rows,
                # so an uncharged early exit would score 0 and beat surviving. Uses the
                # final obs, before `reset_subset` overwrites it. Mask on the env's own
                # flag: the 288-step horizon is also `truncated`, but the day really
                # ends and the clock is observed, so it must not be bootstrapped.
                _solver_trunc = np.array(
                    [bool((infos[i] or {}).get("solver_failure_truncated", False))
                     for i in range(num_envs)], dtype=bool)
                _trunc_idx = np.flatnonzero(_solver_trunc & truncated & ~terminated)
                _boot = np.zeros_like(np.asarray(reward, dtype=np.float64))
                if ppo_cfg.bootstrap_truncation and _trunc_idx.size:
                    _vf = np.asarray(apply_fn_jit(
                        params, jnp.asarray(next_obs[_trunc_idx]), train=False).value.squeeze(-1))
                    _boot[_trunc_idx] = ppo_cfg.gamma * _vf

                buffer_reward = normalizer(reward, done)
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
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit, to_jax=ppo_batch_cont_to_jax)
            update_count += n_updates
            if agg:
                normalizer.log_into(agg)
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
                                params, opt_state, rng, env_step, update_count,
                                action_space="continuous", provenance=_provenance)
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
        finish_run(run_dir, train_hash, env=env, cursor=cursor, crashed=_crashed,
                   interrupted=_interrupted,
                   checkpoint=dict(params=params, opt_state=opt_state, rng=rng, env_step=env_step,
                                   update_count=update_count, action_space="continuous",
                                   provenance=_provenance))


if __name__ == "__main__":
    main()
