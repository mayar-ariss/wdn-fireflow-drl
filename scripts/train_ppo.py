#!/usr/bin/env python3
"""Train the multi-discrete PPO agent on a Kentucky water network.

Standard on-policy loop over a subprocess :class:`VectorEnv` of
:class:`wds.envs.env.WDSEnv` (Gymnasium API)::

    obs, infos = env.reset(options=scenarios)
    for each rollout:
        for rollout_steps:
            action, log_prob, value = policy(obs, mask)
            obs, reward, terminated, truncated, infos = env.step(action)
            buffer.add(...); reset the envs that finished onto their next scenario
        GAE -> n_epochs x minibatch PPO updates -> metrics.jsonl -> checkpoint

Usage:
    python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_bar.yaml

Outputs under ``runs/<network>/<run.name>/``: ``config.yaml``, ``run_spec.json``,
``observation_map.json``, ``action_catalog_md.json``, ``checkpoints/step_*.pkl``
+ ``final.pkl``, ``logs/metrics.jsonl`` (one row per PPO update) and
``logs/episodes.jsonl`` (one row per finished episode).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import argparse
import functools
import json
import logging
import os
import time
from typing import Any, Dict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # XLA compiler spam
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np
import yaml

from scripts.common import configure_logging, load_config
from scripts.provenance import training_provenance
from scripts.train_common import (
    EpisodeStats, ReturnNormalizer, ScenarioCursor, apply_cli_overrides, apply_sampling,
    assert_truncation_is_bootstrapped, build_optimizer, build_ppo_config, finish_run,
    load_labels, load_scenario_split, ppo_update, prepare_run, resolve_run_dir, save_checkpoint,
    scenario_hashes_for,
)
from wds.paths import network_name_from_config, resolve_labels_path, resolve_spec_dir

logger = logging.getLogger("train_ppo")


# =============================================================================
# Config helpers
# =============================================================================


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO agent (multi-discrete).")
    # no default: a bare run would silently train whichever network it named
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-env-steps", type=int, default=None)
    parser.add_argument("--force", action="store_true",
                        help="Re-train even if the cache says up-to-date. The key covers the "
                             "RESOLVED config only and is BLIND TO CODE, so an env/reward/trainer "
                             "correctness fix cannot invalidate it and the re-run silently no-ops. "
                             "Equivalent manual lever: delete "
                             "<run-dir>/checkpoints/.run_hash, or scripts.runs.purge_run_dir.")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def save_run_artifacts(run_dir: Path, cfg: Dict[str, Any], obs_map: Dict[str, Any], catalog, params, scenario_hashes: Dict[str, str]) -> None:
    """``run_spec.json`` (via :func:`scripts.run_spec.build_run_spec_md`) + contract copies for evaluation."""
    import platform

    import jax

    from scripts.run_spec import build_replay_schema_md, build_run_spec_md
    from wds.envs.env import observation_norm_fingerprint

    (run_dir / "observation_map.json").write_text(json.dumps(obs_map, indent=2))
    (run_dir / "action_catalog_md.json").write_text(json.dumps(catalog.to_catalog_json(), indent=2))
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    network_cfg = cfg.get("network", {})
    dims = {"obs_dim": int(obs_map["obs_dim"]), "n_actuators": catalog.n_actuators, "max_levels": catalog.max_levels}
    run_spec = build_run_spec_md(
        config=cfg,
        contracts={
            "obs_contract_hash": obs_map.get("contract_hash", ""),
            "action_catalog_md_hash": catalog.hash(),
            # observation conditioning actually applied ("none" when off);
            # an absent stamp is not matching
            "observation_norm_fingerprint": observation_norm_fingerprint(
                bool((cfg.get("env", {}).get("observation_norm") or {}).get("enabled", False)),
                obs_map),
            # design and corpus content: `train_hash` sees only path strings
            **training_provenance(cfg, scenario_hashes),
        },
        runtime={"jax": jax.__version__, "platform": platform.platform(), "python": platform.python_version()},
        seeds={"seed": int(cfg.get("seed", 42))},
        dims=dims,
        network={
            "type": network_cfg.get("type", "mlp"),
            "n_params": int(sum(x.size for x in jax.tree_util.tree_leaves(params))),
        },
        replay_schema=build_replay_schema_md(dims["obs_dim"], catalog.n_actuators, catalog.max_levels),
        action_space={
            "type": "multi_discrete",
            "n_actuators": catalog.n_actuators,
            "max_levels": catalog.max_levels,
            "action_nvec": [int(x) for x in catalog.action_nvec],
        },
        hostname=platform.node(),
    )
    # The water network is derived from THIS run's config, never a constant.
    run_spec["water_network"] = network_name_from_config(cfg)
    run_spec["action_catalog_md_hash"] = catalog.hash()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec, indent=2))


def _progress_line(env_step: int, agg: Dict[str, Any]) -> str:
    core = (
        f"Step {env_step:,} | Return: {agg.get('episode_return_mean', 0):.2f} | "
        f"Entropy: {agg.get('entropy', 0):.3f} | Clip: {agg.get('clip_fraction', 0):.3f} | "
        f"EV: {agg.get('explained_variance', 0):.3f}"
    )
    extras = []
    if "clip_per_head_mean" in agg:
        extras.append(f"ClipPH mean/max: {agg['clip_per_head_mean']:.3f}/{agg.get('clip_per_head_max', 0):.3f}")
    if "entropy_per_head_min" in agg:
        extras.append(f"EntPH min/max: {agg['entropy_per_head_min']:.3f}/{agg.get('entropy_per_head_max', 0):.3f}")
    if "ratio_mean" in agg:
        extras.append(f"Ratio mean/std/max: {agg['ratio_mean']:.3f}/{agg.get('ratio_std', 0):.3f}/{agg.get('ratio_max', 0):.3f}")
    if "value_mean" in agg:
        extras.append(f"V mean/std: {agg['value_mean']:.3f}/{agg.get('value_std', 0):.3f}")
    if "advantage_mean" in agg:
        extras.append(f"Adv mean/std: {agg['advantage_mean']:.3f}/{agg.get('advantage_std', 0):.3f}")
    return core + (" | " + " | ".join(extras) if extras else "")


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(Path(args.config)), args)
    network_name_from_config(cfg)  # network pin, before anything else runs

    prepared = prepare_run(cfg, args, "ppo_md_run")
    if prepared is None:
        return
    run_name, seed, run_output_dir, train_hash = prepared

    np.random.seed(seed)

    import jax
    import jax.numpy as jnp

    from scripts.logger import JsonlLogger
    from rl.buffer import RolloutBufferMD, ppo_batch_md_to_jax
    from rl.model_factory import build_actor_critic_md
    from rl.networks import make_rollout_step_md, recompute_log_prob_and_entropy_md
    from rl.ppo import make_ppo_update_step
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import catalog_path_from_config, make_env, stack_action_masks
    from wds.envs.vector_env import VectorEnv

    logger.info("JAX devices: %s", jax.devices())

    # --- contracts ---------------------------------------------------------
    spec_dir = resolve_spec_dir(cfg)
    obs_map = json.loads((spec_dir / "observation_map.json").read_text(encoding="utf-8"))
    obs_dim = int(obs_map["obs_dim"])
    catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(cfg)))
    logger.info("Observation dim: %d, Actuators: %d, Max levels: %d", obs_dim, catalog.n_actuators, catalog.max_levels)

    train_scenarios, train_path = load_scenario_split(cfg, "train")
    # the corpus as loaded, before sampling rewrites it (for `train_corpus_hash`)
    _raw_train_scenarios = list(train_scenarios)
    # log the resolved corpus, or a run on the wrong network's fires looks correct
    logger.info("Loaded %d training scenarios from %s",
                len(train_scenarios), train_path)

    # --- winnable-distribution sampling ------------------------------------
    # labels from scripts/data/compute_scenario_baselines.py: tier_exclude drops the
    # physics-infeasible scenarios, rescuable do-nothing deaths are oversampled.
    sampling = cfg.get("scenarios", {}).get("sampling")
    if sampling:
        labels = load_labels(cfg, _raw_train_scenarios)   # network-pinned, corpus-stamped
        if labels is None:
            raise FileNotFoundError(f"scenarios.sampling needs labels at {resolve_labels_path(cfg)}; run "
                                    "scripts/data/compute_scenario_baselines.py for this corpus first")
        train_scenarios = apply_sampling(cfg, train_scenarios, labels, "rescuable")
    scenario_hashes = scenario_hashes_for(cfg, train_scenarios=train_scenarios,
                                          raw_train_scenarios=_raw_train_scenarios)

    # --- run directory -----------------------------------------------------
    run_dir = resolve_run_dir(run_output_dir, run_name)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", run_dir)

    # --- policy, optimizer, update step ------------------------------------
    ppo_cfg = build_ppo_config(cfg)
    # `implements_bootstrap=False`: this trainer's rollout loop does not apply it
    assert_truncation_is_bootstrapped(cfg, ppo_cfg, implements_bootstrap=False)
    # log what the config resolves to, not what it declares
    from rl.model_factory import describe_network_config
    logger.info("network resolves to: %s", describe_network_config(cfg))
    network = build_actor_critic_md(
        cfg.get("network", {}),
        n_actuators=catalog.n_actuators,
        max_levels=catalog.max_levels,
        action_nvec=catalog.action_nvec,
        spec_dir=spec_dir,
    )
    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    params = network.init(init_rng, jnp.zeros((1, obs_dim)))
    logger.info("Network initialized: %s parameters", f"{sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    save_run_artifacts(run_dir, cfg, obs_map, catalog, params, scenario_hashes)
    # the run_spec's provenance stamp, also stored inside every checkpoint
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(
        ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer))
    # `apply_fn` stays unjitted for `make_ppo_update_step`, which traces it inside
    # its own jit; the rollout step and GAE bootstrap value are jitted here.
    rollout_step_jit = make_rollout_step_md(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    # --- environments ------------------------------------------------------
    collection = cfg.get("collection", {})
    num_envs = int(collection.get("num_envs", 8))
    buffer = RolloutBufferMD(ppo_cfg.rollout_steps, num_envs, obs_dim, catalog.n_actuators, catalog.max_levels)

    normalizer = ReturnNormalizer(num_envs, ppo_cfg)
    env = VectorEnv(
        functools.partial(make_env, cfg, observation_map=obs_map, catalog=catalog),
        num_envs=num_envs,
        base_seed=int(collection.get("base_seed", 123)),
    )
    cursor = ScenarioCursor(train_scenarios,
                            seed=int(collection["scenario_seed"]),
                            shuffle=bool(collection["scenario_shuffle"]))

    checkpoint_every = int(cfg.get("checkpoint", {}).get("every_env_steps", 50000))
    metrics_logger = JsonlLogger(run_dir / "logs" / "metrics.jsonl")
    episodes_logger = JsonlLogger(run_dir / "logs" / "episodes.jsonl")

    logger.info(
        "Starting PPO: num_envs=%d rollout_steps=%d n_epochs=%d minibatch=%d max_env_steps=%d entropy_coef=%g",
        num_envs, ppo_cfg.rollout_steps, ppo_cfg.n_epochs, ppo_cfg.minibatch_size, max_env_steps, ppo_cfg.entropy_coef,
    )
    logger.info("Scenario cursor: %d train scenarios, shuffle=%s, seed=%d",
                cursor.coverage()["scenarios_total"], cursor._shuffle, cursor._seed)

    # --- training loop -----------------------------------------------------
    obs, infos = env.reset(options=cursor.next_options(num_envs))
    mask = stack_action_masks(infos)
    stats = EpisodeStats(num_envs)
    env_step = 0
    update_count = 0
    last_checkpoint_step = 0
    _crashed = False
    _interrupted = False
    logged_initial = False
    t0 = time.time()

    try:
        while env_step < max_env_steps:
            for _ in range(ppo_cfg.rollout_steps):
                jmask = jnp.asarray(mask)
                action, log_prob, per_head_log_prob, value, logits, rng = rollout_step_jit(
                    params, jnp.asarray(obs), jmask, rng)
                if not logged_initial:
                    logged_initial = True
                    _, ent, _, _ = recompute_log_prob_and_entropy_md(logits, jmask, action)
                    logger.info(
                        "Initial policy: joint_entropy=%.3f logits=[%.3f, %.3f]",
                        float(ent.mean()), float(logits.min()), float(logits.max()),
                    )
                action_np = np.asarray(action)

                next_obs, reward, terminated, truncated, infos = env.step(action_np)
                done = terminated | truncated
                next_mask = stack_action_masks(infos)

                buffer_reward = normalizer(reward, done)

                stats.update(reward, infos)
                for i in np.flatnonzero(done):
                    episodes_logger.log(stats.finish(int(i), infos[i], env_step))
                done_idx = np.flatnonzero(done)
                if done_idx.size:
                    reset_obs, reset_infos = env.reset_subset(done_idx, cursor.next_options(len(done_idx)))
                    next_obs[done_idx] = reset_obs
                    next_mask[done_idx] = stack_action_masks(reset_infos)

                buffer.add(
                    obs=obs, action=action_np, reward=buffer_reward, done=done,
                    value=np.asarray(value), log_prob=np.asarray(log_prob),
                    mask=mask, per_head_log_prob=np.asarray(per_head_log_prob),
                )
                obs, mask = next_obs, next_mask
                env_step += num_envs

            params, opt_state, rng, agg, n_updates = ppo_update(
                params, opt_state, rng, buffer=buffer, last_obs=obs, ppo_cfg=ppo_cfg,
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit, to_jax=ppo_batch_md_to_jax,
            )
            update_count += n_updates
            if agg:
                agg.update({"env_step": env_step, "update_count": update_count, "elapsed_s": time.time() - t0,
                            "action_space": "multi_discrete"})
                agg.update(cursor.coverage())
                if stats.finished_returns:
                    agg["episode_return_mean"] = float(np.mean(stats.finished_returns[-100:]))
                    agg["episode_length_mean"] = float(np.mean(stats.finished_lengths[-100:]))
                normalizer.log_into(agg)
                metrics_logger.log(agg)
                if update_count % 10 == 0:
                    logger.info(_progress_line(env_step, agg))

            if env_step - last_checkpoint_step >= checkpoint_every:
                save_checkpoint(run_dir / "checkpoints" / f"step_{env_step}.pkl",
                                params, opt_state, rng, env_step, update_count,
                                action_space="multi_discrete", provenance=_provenance)
                last_checkpoint_step = env_step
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
                                   update_count=update_count, action_space="multi_discrete",
                                   provenance=_provenance))


if __name__ == "__main__":
    main()
