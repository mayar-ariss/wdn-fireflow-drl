#!/usr/bin/env python3
"""Train the PPO agent on a Kentucky water network. The config's
``action_space.type`` picks the track:

* ``multi_discrete``: one categorical head per actuator, masked by the rate limits.
* ``continuous``: a slew-rate-limited position per actuator, referenced to the
  design setpoint: ``want = clip(design + a * scale, lo, hi)``, with the move
  clipped to one rate-limit step (see :mod:`wds.envs.continuous`). Not a delta:
  ``target = current + a * step`` integrates any constant output and walks the
  actuators into collapse.

Standard on-policy loop over a subprocess :class:`VectorEnv`::

    obs, infos = env.reset(options=scenarios)
    for each rollout:
        for rollout_steps:
            action, log_prob, value = policy(obs[, mask])
            obs, reward, terminated, truncated, infos = env.step(action)
            buffer.add(...); reset the envs that finished onto their next scenario
        GAE -> n_epochs x minibatch PPO updates -> metrics.jsonl -> checkpoint

The training curve mis-ranks checkpoints, so never select on
``episode_return_mean``; the continuous track's periodic greedy probe
(``probe_delta_vs_dn``) is a collapse tripwire. Select on the paired evaluation
(see :func:`_probe_scenarios`).

Usage::

    python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_bar.yaml
    python scripts/train_ppo.py --config data/networks/morganfield/configs/h1_prv_hinge.yaml --num-envs 12 --seed 42

Outputs under ``runs/<network>/<run.name>/``: ``config.yaml``, ``run_spec.json``,
``observation_map.json``, the action contract (``action_catalog_md.json`` or
``action_spec_cont.json``), ``checkpoints/step_*.pkl`` + ``final.pkl``,
``logs/metrics.jsonl`` (one row per PPO update, plus probe rows) and
``logs/episodes.jsonl`` (one row per finished episode).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import functools
import json
import logging
import os
import time
from typing import Any, Dict, List

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # XLA compiler spam
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np

from scripts.common import configure_logging, load_config
from scripts.provenance import training_provenance
from scripts.train_common import (
    EpisodeStats, ReturnNormalizer, ScenarioCursor, apply_cli_overrides,
    assert_truncation_is_bootstrapped, build_optimizer, build_ppo_config, finish_run,
    load_scenario_split, parse_args, ppo_update, prepare_run, resolve_run_dir,
    sample_train_scenarios, save_checkpoint, save_run_artifacts, scenario_hashes_for,
    truncation_bootstrap,
)
from wds.paths import network_name_from_config, resolve_spec_dir

logger = logging.getLogger("train_ppo")


def _progress_line(env_step: int, agg: Dict[str, Any]) -> str:
    parts = [f"Step {env_step:,}", f"Return {agg.get('episode_return_mean', 0):.2f}",
             f"Len {agg.get('episode_length_mean', 0):.0f}", f"Ent {agg.get('entropy', 0):.3f}",
             f"Clip {agg.get('clip_fraction', 0):.3f}", f"EV {agg.get('explained_variance', 0):.3f}"]
    # whichever track-specific diagnostics this update logged
    extras = {"entropy_per_head_min": "EntPH min", "policy_std_mean": "Std",
              "action_abs_mean": "|a|", "action_saturation": "sat", "ratio_std": "Ratio std",
              "value_mean": "V mean", "advantage_std": "Adv std"}
    parts += [f"{label} {agg[k]:.3f}" for k, label in extras.items() if k in agg]
    return " | ".join(parts)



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

    if apply_jit is None:
        def apply_jit(p, o, train=False):
            return network.apply(p, o, train=train)

    def act(obs):
        out = apply_jit(params, jnp.asarray(obs[None, :]), train=False)
        return np.asarray(eval_action_cont(out.mean))[0]

    rows = _probe_episodes(cfg, obs_map, action_spec, scenarios, act)
    deltas = []
    for sid, row in rows.items():
        if reference is None:
            # fallback: the labels' do-nothing return (measured under h1_bar)
            dn = labels.get(sid, {}).get("dn_return")
            if dn is not None:
                deltas.append(row["return"] - float(dn))
        elif sid in reference:
            deltas.append(row["return"] - float(reference[sid]["return"]))
    mean_of = lambda k: float(np.mean([r[k] for r in rows.values()])) if rows else float("nan")
    out = {"probe_return_mean": mean_of("return"),
           "probe_len_mean": mean_of("length"),
           "probe_actuators_changed_per_step": mean_of("moved"),
           "probe_n": len(rows)}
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


def _probe_episodes(cfg, obs_map, action_spec, scenarios, act) -> Dict[str, Dict[str, Any]]:
    """One episode per probe scenario under ``act(obs) -> action``, by scenario id:
    return, length, actuator moves per step and the shared horizon endpoints.

    A solver failure is flagged ``solver_truncated``: the reward may not charge it.
    """
    from scripts.paired_stats import horizon_endpoints
    from wds.envs.continuous import make_continuous_env

    env = make_continuous_env(cfg, observation_map=obs_map, spec=action_spec)
    rows: Dict[str, Dict[str, Any]] = {}
    try:
        for sp in scenarios:
            spec = sp.to_dict(include_hash=True) if hasattr(sp, "to_dict") else sp
            horizon = int(spec.get("horizon_steps", 288))
            obs, info = env.reset(options={"scenario": spec})
            ret, n_steps, changes, defs, bands = 0.0, 0, 0, [], []
            for _ in range(horizon):
                obs, r, term, trunc, info = env.step(act(obs))
                ret += float(r)
                n_steps += 1
                changes += int(info.get("n_actuators_changed", 0))
                defs.append(float(info.get("band_deficit_m", 0.0) or 0.0))
                bands.append(float(info.get("band_fraction", 0.0) or 0.0))
                if term or trunc:
                    break
            reason = str(info.get("termination_reason") or "horizon")
            rows[str(spec.get("scenario_id"))] = {
                "return": ret, "length": n_steps, "moved": changes / max(n_steps, 1),
                "solver_truncated": reason == "pda_failure",
                **horizon_endpoints(bands, defs, n_steps, horizon,
                                    float(info.get("hinge_cap_m", 25.0) or 25.0), reason)}
    finally:
        env.close()
    return rows


def _probe_reference(cfg, obs_map, action_spec, scenarios, run_dir: Path) -> Dict[str, Dict[str, float]]:
    """Do-nothing (``a = 0``, the verified design) on the probe scenarios under
    this run's env, written to the run dir.

    Unlike the labels' ``dn_return`` (measured under h1_bar's env), this is
    reward-matched by construction.
    """
    rows = _probe_episodes(cfg, obs_map, action_spec, scenarios,
                           lambda obs: np.zeros(action_spec.n))
    (run_dir / "probe_reference.json").write_text(
        json.dumps({"policy": "do_nothing (a = 0)", "rows": rows}, indent=1), encoding="utf-8")
    return rows


# =============================================================================
# Main
# =============================================================================


def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv, "Train a PPO agent (multi-discrete or continuous, by action_space.type).")
    cfg = apply_cli_overrides(load_config(Path(args.config)), args)
    network_name_from_config(cfg)  # network pin, before anything else runs
    space = (cfg.get("action_space") or {}).get("type")
    if space not in ("multi_discrete", "continuous"):
        raise ValueError(f"action_space.type is {space!r}; expected multi_discrete or continuous")
    is_cont = space == "continuous"

    # `env:` and `scenarios:` come in through `!include`, so a track's spec dir and
    # sampling overrides are applied here instead of duplicating those files.
    if cfg["action_space"].get("spec_dir"):
        cfg.setdefault("env", {})["spec_dir"] = cfg["action_space"]["spec_dir"]
    if cfg.get("scenario_sampling"):
        cfg.setdefault("scenarios", {})["sampling"] = cfg["scenario_sampling"]

    prepared = prepare_run(cfg, args, "ppo_cont_run" if is_cont else "ppo_md_run")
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
    from rl.buffer import RolloutBufferCont, RolloutBufferMD, ppo_batch_cont_to_jax, ppo_batch_md_to_jax
    from rl.model_factory import build_actor_critic_cont, build_actor_critic_md
    from rl.networks import make_rollout_step_md, recompute_log_prob_and_entropy_md
    from rl.networks_cont import make_rollout_step_cont
    from rl.ppo import make_ppo_update_step
    from rl.ppo_cont import ppo_loss_cont
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.continuous import ContinuousActionSpec, continuous_spec_path, make_continuous_env
    from wds.envs.env import catalog_path_from_config, make_env, stack_action_masks
    from wds.envs.vector_env import VectorEnv

    logger.info("JAX devices: %s", jax.devices())

    spec_dir = resolve_spec_dir(cfg)
    obs_map = json.loads((spec_dir / "observation_map.json").read_text(encoding="utf-8"))
    obs_dim = int(obs_map["obs_dim"])

    # the corpus as loaded, before sampling rewrites it (for `train_corpus_hash`)
    _raw_train_scenarios, train_path = load_scenario_split(cfg, "train")
    # log the resolved corpus, or a run on the wrong network's fires looks correct
    logger.info("Loaded %d training scenarios from %s", len(_raw_train_scenarios), train_path)
    # winnable-distribution sampling. Continuous defaults to `deaths`: `rescuable`
    # (a static posture rescued it) can be empty on this design, and deaths are
    # where control can change the outcome.
    train_scenarios, labels = sample_train_scenarios(
        cfg, _raw_train_scenarios, "deaths" if is_cont else "rescuable")
    scenario_hashes = scenario_hashes_for(cfg, train_scenarios=train_scenarios,
                                          raw_train_scenarios=_raw_train_scenarios)

    run_dir = resolve_run_dir(run_output_dir, run_name)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", run_dir)

    # --- what differs between the tracks: action contract, network, buffer, env
    num_envs = int(collection.get("num_envs", 8))
    if is_cont:
        action_spec = ContinuousActionSpec.from_json(continuous_spec_path(cfg))
        logger.info("Observation dim: %d, continuous action dims: %d (%d pump / %d PRV)",
                    obs_dim, action_spec.n, int(action_spec.is_pump.sum()),
                    int((~action_spec.is_pump).sum()))
        network = build_actor_critic_cont(
            cfg.get("network", {}), n_actions=action_spec.n, spec_dir=spec_dir,
            actuator_ids=action_spec.actuator_ids,
            init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
            min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)))
        artifacts = dict(
            action_files={"action_spec_cont.json": action_spec.to_json()},
            contracts={"action_spec_cont_hash": action_spec.hash()},
            dims={"n_actuators": action_spec.n},
            action_space={"type": "continuous", "n_actions": action_spec.n,
                          "actuator_ids": action_spec.actuator_ids, "spec_hash": action_spec.hash()})
        buffer = RolloutBufferCont(ppo_cfg.rollout_steps, num_envs, obs_dim, action_spec.n)
        make_one_env = functools.partial(make_continuous_env, cfg, observation_map=obs_map,
                                         spec=action_spec)
        make_rollout_step, to_jax, loss_kw = make_rollout_step_cont, ppo_batch_cont_to_jax, {
            "loss_fn": ppo_loss_cont}
    else:
        catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(cfg)))
        logger.info("Observation dim: %d, Actuators: %d, Max levels: %d",
                    obs_dim, catalog.n_actuators, catalog.max_levels)
        network = build_actor_critic_md(
            cfg.get("network", {}), n_actuators=catalog.n_actuators,
            max_levels=catalog.max_levels, action_nvec=catalog.action_nvec,
            spec_dir=spec_dir, actuator_ids=catalog.actuator_ids)
        artifacts = dict(
            action_files={"action_catalog_md.json": catalog.to_catalog_json()},
            contracts={"action_catalog_md_hash": catalog.hash()},
            dims={"n_actuators": catalog.n_actuators, "max_levels": catalog.max_levels},
            action_space={"type": "multi_discrete", "n_actuators": catalog.n_actuators,
                          "max_levels": catalog.max_levels,
                          "action_nvec": [int(x) for x in catalog.action_nvec]})
        buffer = RolloutBufferMD(ppo_cfg.rollout_steps, num_envs, obs_dim,
                                 catalog.n_actuators, catalog.max_levels)
        make_one_env = functools.partial(make_env, cfg, observation_map=obs_map, catalog=catalog)
        make_rollout_step, to_jax, loss_kw = make_rollout_step_md, ppo_batch_md_to_jax, {}

    rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
    params = network.init(init_rng, jnp.zeros((1, obs_dim)))
    logger.info("Network initialized: %s parameters",
                f"{sum(x.size for x in jax.tree_util.tree_leaves(params)):,}")
    save_run_artifacts(run_dir, cfg, obs_map, params, scenario_hashes, **artifacts)
    # the run_spec's provenance stamp, also stored inside every checkpoint
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(
        ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer, **loss_kw))
    # `apply_fn` stays unjitted for `make_ppo_update_step`, which traces it inside
    # its own jit; the rollout step and GAE bootstrap value are jitted here.
    rollout_step_jit = make_rollout_step(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    normalizer = ReturnNormalizer(num_envs, ppo_cfg)
    env = VectorEnv(make_one_env, num_envs=num_envs)
    cursor = ScenarioCursor(train_scenarios, seed=int(collection["scenario_seed"]),
                            shuffle=bool(collection["scenario_shuffle"]))

    checkpoint_every = int(cfg.get("checkpoint", {}).get("every_env_steps", 50000))
    probe_scenarios = (_probe_scenarios(labels, train_scenarios,
                                        int(cfg.get("checkpoint", {}).get("probe_scenarios", 12)))
                       if is_cont else [])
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

    logger.info("Starting PPO (%s): num_envs=%d rollout_steps=%d n_epochs=%d minibatch=%d "
                "max_env_steps=%d entropy_coef=%g probe_scenarios=%d",
                space, num_envs, ppo_cfg.rollout_steps, ppo_cfg.n_epochs, ppo_cfg.minibatch_size,
                max_env_steps, ppo_cfg.entropy_coef, len(probe_scenarios))
    logger.info("Scenario cursor: %d train scenarios, shuffle=%s, seed=%d",
                cursor.coverage()["scenarios_total"], cursor._shuffle, cursor._seed)

    # --- training loop -----------------------------------------------------
    obs, infos = env.reset(options=cursor.next_options(num_envs))
    mask = None if is_cont else stack_action_masks(infos)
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
                if is_cont:
                    action, log_prob, _, value, rng = rollout_step_jit(params, jnp.asarray(obs), rng)
                    md_rows = {}
                else:
                    jmask = jnp.asarray(mask)
                    action, log_prob, per_head_log_prob, value, logits, rng = rollout_step_jit(
                        params, jnp.asarray(obs), jmask, rng)
                    if env_step == 0:
                        _, ent, _, _ = recompute_log_prob_and_entropy_md(logits, jmask, action)
                        logger.info("Initial policy: joint_entropy=%.3f logits=[%.3f, %.3f]",
                                    float(ent.mean()), float(logits.min()), float(logits.max()))
                    md_rows = {"mask": mask, "per_head_log_prob": np.asarray(per_head_log_prob)}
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
                           value=np.asarray(value), log_prob=np.asarray(log_prob), **md_rows)
                obs = next_obs
                if not is_cont:
                    mask = stack_action_masks(infos)
                    if done_idx.size:
                        mask[done_idx] = stack_action_masks(reset_infos)
                env_step += num_envs

            params, opt_state, rng, agg, n_updates = ppo_update(
                params, opt_state, rng, buffer=buffer, last_obs=obs, ppo_cfg=ppo_cfg,
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit, to_jax=to_jax)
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
                    except Exception as e:                      # noqa: BLE001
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
                                   update_count=update_count, action_space=space,
                                   provenance=_provenance))


if __name__ == "__main__":
    main()
