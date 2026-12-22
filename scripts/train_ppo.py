#!/usr/bin/env python3
"""Train the PPO agent on a Kentucky water network: one categorical head per
actuator over its catalog levels, masked by the rate limits.

Standard on-policy loop over a subprocess :class:`VectorEnv`::

    obs, infos = env.reset(options=scenarios)
    for each rollout:
        for rollout_steps:
            action, log_prob, value = policy(obs, mask)
            obs, reward, terminated, truncated, infos = env.step(action)
            buffer.add(...); reset the envs that finished onto their next scenario
        GAE -> n_epochs x minibatch PPO updates -> metrics.jsonl -> checkpoint

The training curve mis-ranks checkpoints, so never select on
``episode_return_mean``. Select on the paired evaluation of the ``val``
split (``eval_policy.py --scenario-set val``); ``eval`` is for the reported result.

Usage::

    python scripts/train_ppo.py --config data/networks/<net>/configs/<run>.yaml --num-envs 12 --seed 42

Outputs under ``runs/<network>/<run.name>/``: ``config.yaml``, ``run_spec.json``,
``observation_map.json``, ``graph_spec.json`` (GNN), ``action_catalog_md.json``,
``checkpoints/step_*.pkl`` + ``final.pkl``, ``logs/metrics.jsonl`` (one row per PPO update) and
``logs/episodes.jsonl`` (one row per finished episode).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import functools
import logging
import os
import time
from typing import Any, Dict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # XLA compiler spam
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np

from scripts.common import configure_logging, load_config
from scripts.provenance import training_provenance
from scripts.train_common import (
    EpisodeStats, ReturnNormalizer, ScenarioCursor, apply_cli_overrides,
    assert_truncation_is_bootstrapped, build_optimizer, build_ppo_config, check_config_keys, finish_run,
    load_scenario_split, parse_args, ppo_update, prepare_run, resolve_run_dir,
    sample_train_scenarios, save_checkpoint, save_run_artifacts, scenario_hashes_for,
    truncation_bootstrap,
)
from wds.paths import network_name_from_config

logger = logging.getLogger("train_ppo")


def _progress_line(env_step: int, agg: Dict[str, Any]) -> str:
    parts = [f"Step {env_step:,}", f"Return {agg.get('episode_return_mean', 0):.2f}",
             f"Len {agg.get('episode_length_mean', 0):.0f}", f"Ent {agg.get('entropy', 0):.3f}",
             f"Clip {agg.get('clip_fraction', 0):.3f}", f"EV {agg.get('explained_variance', 0):.3f}"]
    # whichever diagnostics this update logged
    extras = {"entropy_per_head_min": "EntPH min", "ratio_std": "Ratio std",
              "value_mean": "V mean", "advantage_std": "Adv std"}
    parts += [f"{label} {agg[k]:.3f}" for k, label in extras.items() if k in agg]
    return " | ".join(parts)



# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv, "Train a multi-discrete PPO agent.")
    cfg = apply_cli_overrides(load_config(Path(args.config)), args)
    check_config_keys(cfg)
    network_name_from_config(cfg)  # network pin, before anything else runs
    space = (cfg.get("action_space") or {}).get("type", "multi_discrete")
    if space != "multi_discrete":
        # a config written for the removed continuous track must not train as multi-discrete
        raise ValueError(f"action_space.type is {space!r}; only multi_discrete exists")

    # `scenarios:` comes in through `!include`, so a track's sampling override is
    # applied here instead of duplicating that file.
    if cfg.get("scenario_sampling"):
        cfg.setdefault("scenarios", {})["sampling"] = cfg["scenario_sampling"]

    prepared = prepare_run(cfg, args, "ppo_md_run")
    if prepared is None:
        return
    run_name, seed, run_output_dir, train_hash = prepared
    collection = cfg["collection"]
    # refused before the run dir exists, so a bad config leaves no empty folder
    ppo_cfg = build_ppo_config(cfg)
    assert_truncation_is_bootstrapped(cfg, ppo_cfg)
    # log what the config resolves to, not what it declares
    from rl.model_factory import describe_network_config
    logger.info("network resolves to: %s", describe_network_config(cfg))

    np.random.seed(seed)

    import jax
    import jax.numpy as jnp

    from scripts.logger import JsonlLogger
    from rl.buffer import RolloutBufferMD
    from rl.model_factory import build_actor_critic_md, normalize_network_config
    from rl.networks import make_rollout_step_md, recompute_log_prob_and_entropy_md
    from rl.ppo import make_ppo_update_step
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import build_observation_map, catalog_path_from_config, make_env, stack_action_masks
    from wds.graph_spec import graph_spec_for_env
    from wds.envs.vector_env import VectorEnv

    logger.info("JAX devices: %s", jax.devices())

    # both derived from the model; the run dir keeps copies for evaluation
    obs_map = build_observation_map(cfg["env"]["inp_path"])
    graph_spec = (graph_spec_for_env(cfg["env"])
                  if normalize_network_config(cfg)["type"] == "graph_gnn" else None)

    # the corpus as loaded, before sampling rewrites it (for `train_corpus_hash`)
    _raw_train_scenarios, train_path = load_scenario_split(cfg, "train")
    # log the resolved corpus, or a run on the wrong network's fires looks correct
    logger.info("Loaded %d training scenarios from %s", len(_raw_train_scenarios), train_path)
    # winnable-distribution sampling, when the config asks for it
    train_scenarios = sample_train_scenarios(cfg, _raw_train_scenarios)
    scenario_hashes = scenario_hashes_for(cfg, train_scenarios=train_scenarios,
                                          raw_train_scenarios=_raw_train_scenarios)

    run_dir = resolve_run_dir(run_output_dir, run_name)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", run_dir)

    num_envs = int(collection.get("num_envs", 8))
    catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(cfg)))
    obs_dim = int(obs_map["obs_dim"])
    logger.info("Observation dim: %d, Actuators: %d, Max levels: %d",
                obs_dim, catalog.n_actuators, catalog.max_levels)
    network = build_actor_critic_md(
        cfg.get("network", {}), n_actuators=catalog.n_actuators,
        max_levels=catalog.max_levels, action_nvec=catalog.action_nvec,
        actuator_ids=catalog.actuator_ids, graph_spec=graph_spec, observation_map=obs_map)
    artifacts = dict(
        action_files={"action_catalog_md.json": catalog.to_catalog_json()},
        contracts={"action_catalog_md_hash": catalog.hash()},
        dims={"n_actuators": catalog.n_actuators, "max_levels": catalog.max_levels},
        action_space={"type": "multi_discrete", "n_actuators": catalog.n_actuators,
                      "max_levels": catalog.max_levels,
                      "action_nvec": [int(x) for x in catalog.action_nvec]})
    buffer = RolloutBufferMD(ppo_cfg.rollout_steps, num_envs, obs_dim,
                             catalog.n_actuators, catalog.max_levels)

    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    params = network.init(init_rng, jnp.zeros((1, obs_dim)))
    logger.info("Network initialized: %s parameters",
                f"{sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    save_run_artifacts(run_dir, cfg, obs_map, params, scenario_hashes, graph_spec=graph_spec, **artifacts)
    # the run_spec's provenance stamp, also stored inside every checkpoint
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer))
    # `apply_fn` stays unjitted for `make_ppo_update_step`, which traces it inside
    # its own jit; the rollout step and GAE bootstrap value are jitted here.
    rollout_step_jit = make_rollout_step_md(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    normalizer = ReturnNormalizer(num_envs, ppo_cfg)
    env = VectorEnv(functools.partial(make_env, cfg, observation_map=obs_map, catalog=catalog), num_envs=num_envs)
    cursor = ScenarioCursor(train_scenarios, seed=int(collection["scenario_seed"]),
                            shuffle=bool(collection["scenario_shuffle"]))

    checkpoint_every = int(cfg.get("checkpoint", {}).get("every_env_steps", 50000))
    metrics_logger = JsonlLogger(run_dir / "logs" / "metrics.jsonl")
    episodes_logger = JsonlLogger(run_dir / "logs" / "episodes.jsonl")

    logger.info("Starting PPO: num_envs=%d rollout_steps=%d n_epochs=%d minibatch=%d "
                "max_env_steps=%d entropy_coef=%g",
                num_envs, ppo_cfg.rollout_steps, ppo_cfg.n_epochs, ppo_cfg.minibatch_size,
                max_env_steps, ppo_cfg.entropy_coef)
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
    t0 = time.time()

    try:
        while env_step < max_env_steps:
            for _ in range(ppo_cfg.rollout_steps):
                jmask = jnp.asarray(mask)
                action, log_prob, per_head_log_prob, value, logits, rng = rollout_step_jit(
                    params, jnp.asarray(obs), jmask, rng)
                if env_step == 0:
                    _, ent, _, _ = recompute_log_prob_and_entropy_md(logits, jmask, action)
                    logger.info("Initial policy: joint_entropy=%.3f logits=[%.3f, %.3f]",
                                float(ent.mean()), float(logits.min()), float(logits.max()))
                action_np = np.asarray(action)

                next_obs, reward, terminated, truncated, infos = env.step(action_np)
                done = terminated | truncated

                boot = truncation_bootstrap(params, apply_fn=apply_fn_jit, ppo_cfg=ppo_cfg,
                                            next_obs=next_obs, terminated=terminated,
                                            truncated=truncated, infos=infos)
                buffer_reward = normalizer(reward, done) + boot

                stats.update(reward, infos)
                done_idx = np.flatnonzero(done)
                for i in done_idx:
                    episodes_logger.log(stats.finish(int(i), infos[i], env_step))
                if done_idx.size:
                    reset_obs, reset_infos = env.reset_subset(done_idx, cursor.next_options(len(done_idx)))
                    next_obs[done_idx] = reset_obs

                buffer.add(obs=obs, action=action_np, reward=buffer_reward, done=done,
                           value=np.asarray(value), log_prob=np.asarray(log_prob),
                           mask=mask, per_head_log_prob=np.asarray(per_head_log_prob))
                obs = next_obs
                mask = stack_action_masks(infos)
                if done_idx.size:
                    mask[done_idx] = stack_action_masks(reset_infos)
                env_step += num_envs

            params, opt_state, rng, agg, n_updates = ppo_update(
                params, opt_state, rng, buffer=buffer, last_obs=obs, ppo_cfg=ppo_cfg,
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit)
            update_count += n_updates
            if agg:
                agg.update({"env_step": env_step, "update_count": update_count,
                            "elapsed_s": time.time() - t0, "action_space": space})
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
                                action_space=space, provenance=_provenance)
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
                                   update_count=update_count, action_space=space,
                                   provenance=_provenance))


if __name__ == "__main__":
    main()
