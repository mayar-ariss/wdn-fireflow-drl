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
    python scripts/train_ppo.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml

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
import hashlib
import json
import logging
import os
import pickle
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # XLA compiler spam
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np
import yaml

from scripts.common import (
    resolve_labels_path,
    apply_seed_override, configure_logging,
    find_completed_run,
    training_provenance,
    load_config, mark_done,
    load_conveyance_labels, network_name_from_config, resolve_num_workers,
    resolve_scenario_path,
    resolve_spec_dir, runs_dir_for_config, should_skip
)

logger = logging.getLogger("train_ppo")


# =============================================================================
# Config helpers
# =============================================================================


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO agent (multi-discrete).")
    # REQUIRED. A default naming a specific network would make a bare
    # `python scripts/train_ppo.py` silently train that network, and the
    # network pin cannot catch it when the named network is a shipped one.
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-env-steps", type=int, default=None)
    parser.add_argument("--force", action="store_true",
                        help="Re-train even if the cache says up-to-date. The key covers the "
                             "RESOLVED config only and is BLIND TO CODE, so an env/reward/trainer "
                             "correctness fix cannot invalidate it and the re-run silently no-ops. "
                             "Equivalent manual lever: delete "
                             "<run-dir>/checkpoints/.run_hash, or scripts.common.purge_run_dir.")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """``--num-envs`` / ``--max-env-steps`` win over the config; ``num_envs`` 0/null/auto is memory-aware."""
    collection = cfg.setdefault("collection", {})
    if args.num_envs is not None:
        collection["num_envs"] = args.num_envs
    if collection.get("num_envs") in (None, 0, "auto"):
        collection["num_envs"] = resolve_num_workers()
        logger.info("Auto-detected num_envs=%d (memory-aware)", collection["num_envs"])
    if args.max_env_steps is not None:
        collection["max_env_steps"] = args.max_env_steps
    return cfg


def build_ppo_config(cfg: Dict[str, Any]):
    """``PPOConfig`` from the ``ppo`` and ``learner`` blocks."""
    from rl.ppo import PPOConfig

    ppo = cfg.get("ppo", {})
    learner = cfg.get("learner", {})
    # Options that are not implemented. Refuse them on BOTH trainers, so a
    # config cannot silently train a loss it does not name.
    retired = [name for name, on in (
        ("ppo.per_head_clipping", ppo.get("per_head_clipping")),
        ("ppo.clip_value", ppo.get("clip_value")),
        ("ppo.per_head_entropy", ppo.get("per_head_entropy")),
        ("ppo.entropy_floor", float(ppo.get("entropy_floor", 0.0)) > 0.0),
        ("ppo.entropy_rampup", ppo.get("entropy_rampup")),
        ("bc_warmstart.kl_anneal", (cfg.get("bc_warmstart") or {}).get("kl_anneal")),
        ("ppo.advantage_control_variate", (ppo.get("advantage_control_variate") or {}).get("enabled")),
    ) if on]
    if retired:
        raise ValueError(f"retired training options are still selected: {retired}; remove them")
    return PPOConfig(
        clip_epsilon=float(ppo.get("clip_epsilon", 0.2)),
        vf_coef=float(ppo.get("vf_coef", 0.5)),
        entropy_coef=float(ppo.get("entropy_coef", 0.01)),
        gamma=float(learner.get("gamma", 0.99)),
        gae_lambda=float(ppo.get("gae_lambda", 0.95)),
        normalize_advantage=bool(ppo.get("normalize_advantage", True)),
        max_grad_norm=float(learner.get("max_grad_norm", 0.5)),
        n_epochs=int(ppo.get("n_epochs", 4)),
        minibatch_size=int(ppo.get("minibatch_size", 256)),
        target_kl=(float(ppo["target_kl"]) if ppo.get("target_kl") is not None else None),
        rollout_steps=int(ppo.get("rollout_steps", 256)),
        normalize_returns=bool(ppo.get("normalize_returns", False)),
        bc_kl_coef=float(ppo.get("bc_kl_coef", 0.0)),
        bootstrap_truncation=bool(ppo.get("bootstrap_truncation", False)),
        reward_clip=(None if ppo.get("reward_clip", 10.0) is None
                     else float(ppo.get("reward_clip", 10.0))),
    )


def build_optimizer(cfg: Dict[str, Any], ppo_cfg) -> Tuple[Any, int]:
    """Adam behind global-norm clipping, with an optional linear/cosine LR schedule."""
    import optax

    learner = cfg.get("learner", {})
    collection = cfg.get("collection", {})
    lr = float(learner.get("lr", 3e-4))
    lr_schedule = learner.get("lr_schedule", "constant")
    max_env_steps = int(collection.get("max_env_steps", 1_000_000))

    lr_fn: Any = lr
    if lr_schedule in ("linear", "cosine"):
        num_envs = int(collection.get("num_envs", 8))
        updates_per_rollout = (ppo_cfg.rollout_steps * num_envs) // ppo_cfg.minibatch_size
        total_rollouts = max_env_steps // (ppo_cfg.rollout_steps * num_envs)
        total_updates = max(total_rollouts * ppo_cfg.n_epochs * updates_per_rollout, 1)
        lr_end = float(learner.get("lr_end", 0.0))
        if lr_schedule == "linear":
            lr_fn = optax.linear_schedule(init_value=lr, end_value=lr_end, transition_steps=total_updates)
        else:
            lr_fn = optax.cosine_decay_schedule(
                init_value=lr, decay_steps=total_updates, alpha=lr_end / lr if lr > 0 else 0.0
            )
    optimizer = optax.chain(optax.clip_by_global_norm(ppo_cfg.max_grad_norm), optax.adam(learning_rate=lr_fn))
    return optimizer, max_env_steps


def load_scenario_split(cfg: Dict[str, Any], split: str) -> Tuple[list, Path]:
    """Scenarios for ``train`` / ``eval`` / ``stress`` (empty list + warning if the file is missing).

    Takes the WHOLE config, not its ``scenarios`` sub-block: the corpus is pinned
    to the network named by ``env.inp_path`` (see
    ``scripts.common.resolve_scenario_path``), so a config whose ``scenarios``
    block is missing cannot silently fall back to another network's fires.
    """
    from wds.scenarios.library import load_scenarios

    path = resolve_scenario_path(cfg, split)
    if path.exists():
        return load_scenarios(path), path
    logger.warning("Scenario file not found: %s", path)
    return [], path


def apply_sampling(cfg: Dict[str, Any], train_scenarios: list, labels: Dict[str, Any],
                   oversample: str) -> list:
    """``scenarios.sampling`` slot list: tier and (opt-in) conveyance filters, then hits x ``oversample_weight``."""
    sampling = cfg.get("scenarios", {}).get("sampling")
    excl = {int(t) for t in sampling.get("tier_exclude", [])}
    wt = int(sampling.get("oversample_weight", 1))
    # Conveyance-limited scenarios teach nothing. DEFAULT OFF: turning it on
    # changes the training distribution, and a default that did so would be
    # invisible to `train_hash` (an unset key is absent from the config), so
    # an existing config would silently train on a different corpus and
    # remain skip-eligible. Set explicitly it enters config, hash and
    # run_spec. See `scripts.common.load_conveyance_labels`.
    sev = load_conveyance_labels(cfg, "train") if sampling.get("exclude_conveyance_limited") else {}
    if sampling.get("exclude_conveyance_limited") and not sev:
        logger.warning("exclude_conveyance_limited set but no scenario_severity.json found; "
                       "run scripts/data/label_scenario_severity.py. NOT excluding.")
    field = "rescuable" if oversample == "rescuable" else "died"   # labels carry "died", never "deaths"
    kept, boosted, n_tier, n_conv = [], 0, 0, 0
    for sp in train_scenarios:
        sid = str(sp.scenario_id if hasattr(sp, "scenario_id") else sp.get("scenario_id"))
        lab = labels.get(sid, {})
        if int(lab.get("tier", 0)) in excl:
            n_tier += 1
            continue
        if sev.get(sid, {}).get("conveyance_limited"):
            n_conv += 1
            continue
        kept.append(sp)
        if wt > 1 and bool(lab.get(field, False)):
            kept.extend([sp] * (wt - 1))
            boosted += 1
    logger.info("Sampling: %d -> %d scenario slots (tier_exclude=%s dropped %d, "
                "%d conveyance-limited dropped, %d %s oversampled x%d)",
                len(train_scenarios), len(kept), sorted(excl), n_tier, n_conv, boosted,
                oversample, wt)
    return kept


def scenario_hashes_for(cfg: Dict[str, Any], train_scenarios: list,
                        raw_train_scenarios: list) -> Dict[str, Any]:
    """``run_spec`` scenario hashes; ``train_scenarios`` is the slot list after sampling."""
    from wds.scenarios.library import scenario_list_hash

    # TWO DIFFERENT QUANTITIES under one naming scheme.
    # `train_scenarios_hash` hashes `train_scenarios` AFTER the sampling block
    # rewrote it -- the oversampled SLOT LIST (with duplicates), which depends
    # on the labels file and the sampling config as much as on the corpus.
    # `eval_scenarios_hash` beside it hashes the raw corpus. Comparing the first
    # against a corpus hash reports drift on every run that oversamples.
    #
    # `*_corpus_hash` is the uniform one: the CONTENT of the split as it sits
    # on disk, which is what drift is about.
    scenario_hashes = {}
    for split in ("train", "eval", "stress"):
        raw = raw_train_scenarios if split == "train" else load_scenario_split(cfg, split)[0]
        specs = train_scenarios if split == "train" else raw
        if specs:
            scenario_hashes[f"{split}_scenarios_hash"] = scenario_list_hash(specs)
        if raw:
            scenario_hashes[f"{split}_corpus_hash"] = scenario_list_hash(raw)
    if len(train_scenarios) != len(raw_train_scenarios):
        scenario_hashes["train_sample_n"] = len(train_scenarios)
        scenario_hashes["train_corpus_n"] = len(raw_train_scenarios)
    return scenario_hashes


class ScenarioCursor:
    """Shuffled sweep over the training scenarios -> ``reset(options=...)`` payloads.

    Each PASS is a fresh permutation, reseeded from ``(seed, pass_index)``, so a
    same-seed run replays exactly (a 2M run repeats the 1M run's first half).
    ``shuffle=False`` gives a deterministic round-robin.

    WHY NOT A PLAIN ROUND-ROBIN. The cursor's period is the corpus length, and a
    run does not necessarily finish one pass: episode cost is 288 steps at most,
    so a fixed step budget buys fewer episodes the LONGER the policy survives.
    Under a round-robin a better policy trains on FEWER distinct scenarios, and
    the ones it misses are the same contiguous file tail every time. Under a
    shuffled sweep the unseen set is a random subset of one pass instead, and
    :meth:`coverage` reports it either way.

    The damage is limited because the corpus oversamples its own support (many
    records share a fire footprint). Do not shrink the corpus without the
    shuffle in place.
    """

    def __init__(self, specs: list, seed: int = 123, shuffle: bool = True):
        self._specs = [s.to_dict(include_hash=True) if hasattr(s, "to_dict") else s for s in specs]
        self._shuffle = bool(shuffle) and len(self._specs) > 1
        self._seed = int(seed)
        self._pass = 0
        self._order = self._new_order()
        self._index = 0
        self._served: set[int] = set()

    def _new_order(self) -> list:
        n = len(self._specs)
        if not self._shuffle:
            return list(range(n))
        return np.random.default_rng([self._seed, self._pass]).permutation(n).tolist()

    def next_options(self, count: int) -> List[Dict[str, Any] | None]:
        if not self._specs:
            return [None] * count
        out = []
        for _ in range(count):
            if self._index >= len(self._order):
                self._pass += 1
                self._order = self._new_order()
                self._index = 0
            idx = self._order[self._index]
            self._index += 1
            self._served.add(int(idx))
            out.append({"scenario": self._specs[idx]})
        return out

    def coverage(self) -> Dict[str, Any]:
        """How much of the training corpus this run has HANDED OUT.

        Counted at hand-out, not at episode completion, so it over-reports by at
        most ``num_envs`` (the episodes still in flight at exit) and counts a
        scenario whose episode died on step 1 as seen. That is the right quantity
        for "did the cursor get round the corpus"; for "which scenarios produced
        a finished episode", read ``logs/episodes.jsonl``.
        """
        n = len(self._specs)
        return {
            "scenarios_total": n,
            "scenarios_seen": len(self._served),
            "scenario_coverage": (len(self._served) / n) if n else 0.0,
            "scenario_passes": (self._pass + self._index / n) if n else 0.0,
        }


def resolve_run_dir(output_dir: Path, run_name: str) -> Path:
    """``<output_dir>/<run_name>``, with a numeric suffix if it already exists."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = output_dir / run_name
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = output_dir / f"{run_name}_{suffix}"
    candidate.mkdir(parents=True)
    return candidate


# =============================================================================
# Run artefacts
# =============================================================================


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
        pickle.dump(
            {
                "params": params,
                "opt_state": opt_state,
                "rng": rng,
                "env_step": env_step,
                "update_count": update_count,
                "action_space": "multi_discrete",
                "provenance": provenance,
            },
            f,
        )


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
            # The DESIGN and the CORPUS CONTENT these weights are trained on.
            # `train_hash` sees only path strings, and the files behind them can
            # be rewritten in place; see `training_provenance`.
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


# =============================================================================
# Episode bookkeeping (logs/episodes.jsonl)
# =============================================================================


class EpisodeStats:
    """Per-env running sums for the reward-signal audit trail."""

    def __init__(self, num_envs: int):
        self.n = num_envs
        self.returns = np.zeros(num_envs)
        self.lengths = np.zeros(num_envs, dtype=np.int32)
        self.fire_steps = np.zeros(num_envs, dtype=np.int32)
        self.components: Dict[str, np.ndarray] = {}
        self.finished_returns: List[float] = []
        self.finished_lengths: List[int] = []

    def update(self, reward: np.ndarray, infos: list) -> None:
        self.returns += reward
        self.lengths += 1
        for i, info in enumerate(infos):
            if not isinstance(info, dict):
                continue
            for k, v in (info.get("reward_components") or {}).items():
                self.components.setdefault(k, np.zeros(self.n))[i] += float(v)
            if info.get("fire_active", False):
                self.fire_steps[i] += 1

    def finish(self, i: int, info: Dict[str, Any], env_step: int) -> Dict[str, Any]:
        record = {
            "env_step": int(env_step + (i + 1)),
            "env_idx": int(i),
            "episode_return_scaled": float(self.returns[i]),
            "episode_length": int(self.lengths[i]),
            "termination_reason": str(info.get("termination_reason", "unknown")),
            "fire_active_steps": int(self.fire_steps[i]),
            "reward_components_raw_sum": {k: float(v[i]) for k, v in self.components.items()},
        }
        if info.get("scenario_id") is not None:
            record["scenario_id"] = str(info["scenario_id"])
        self.finished_returns.append(float(self.returns[i]))
        self.finished_lengths.append(int(self.lengths[i]))
        self.returns[i] = 0.0
        self.lengths[i] = 0
        self.fire_steps[i] = 0
        for v in self.components.values():
            v[i] = 0.0
        return record


# =============================================================================
# PPO update (GAE -> epochs -> aggregated metrics)
# =============================================================================


def ppo_epochs(params, opt_state, rng, *, buffer, ppo_cfg, update_step_jit, to_jax):
    """Both trainers' epoch x minibatch loop over a GAE-filled buffer (then reset); ``to_jax`` converts a batch."""
    import jax
    import jax.numpy as jnp

    step_metrics: List[Dict[str, float]] = []
    last_raw: Dict[str, Any] = {}
    # target_kl guard: stop the epoch loop once the update has moved the
    # policy target_kl far from the rollout policy (epoch-mean approx_kl),
    # and abort mid-epoch on a 4x runaway. The first epoch always runs.
    _tkl = getattr(ppo_cfg, "target_kl", None)
    kl_stop_epoch = -1
    for epoch in range(ppo_cfg.n_epochs):
        rng_np = np.random.default_rng(int(rng[0]) + epoch)
        epoch_kls: List[float] = []
        for indices in buffer.get_minibatch_indices(rng_np, ppo_cfg.minibatch_size):
            jax_batch = to_jax(buffer.get_batch(indices))
            rng, update_rng = jax.random.split(rng)
            # Ones, but a RUNTIME input: folding a constant 1.0 into the loss
            # moves the last bits of every update (see rl.ppo.ppo_loss_md).
            params, opt_state, rng, metrics = update_step_jit(
                params, opt_state, jax_batch, update_rng, jnp.ones(2, dtype=jnp.float32))
            last_raw = metrics
            scalars = {}
            for k, v in metrics.items():
                try:
                    scalars[k] = float(v)
                except (TypeError, ValueError):
                    continue  # per-head vectors are snapshotted below
            step_metrics.append(scalars)
            kl = scalars.get("approx_kl")
            if kl is not None:
                epoch_kls.append(kl)
                if _tkl is not None and kl > 4.0 * _tkl:
                    kl_stop_epoch = epoch
                    break
        if _tkl is not None and kl_stop_epoch < 0 and epoch_kls and float(np.mean(epoch_kls)) > _tkl:
            kl_stop_epoch = epoch
        if kl_stop_epoch >= 0:
            break
    buffer.reset()

    agg: Dict[str, Any] = {}
    if step_metrics:
        agg = {k: float(np.mean([m[k] for m in step_metrics])) for k in step_metrics[0]}
        for key in ("entropy_per_head", "clip_per_head"):
            if key in last_raw:
                agg[f"{key}_last"] = np.asarray(last_raw[key]).tolist()
    agg["kl_early_stop_epoch"] = float(kl_stop_epoch)
    return params, opt_state, rng, agg, len(step_metrics)


def ppo_update(params, opt_state, rng, *, buffer, last_obs, ppo_cfg, apply_fn, update_step_jit):
    """One PPO phase over a full buffer. Returns ``(params, opt_state, rng, metrics, n_updates)``."""
    import jax.numpy as jnp

    from rl.buffer import ppo_batch_md_to_jax

    last_value = np.asarray(apply_fn(params, jnp.asarray(last_obs), train=False).value.squeeze(-1))
    buffer.compute_returns_and_advantages(last_value=last_value, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
    return ppo_epochs(params, opt_state, rng, buffer=buffer, ppo_cfg=ppo_cfg, update_step_jit=update_step_jit,
                      to_jax=ppo_batch_md_to_jax)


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


def _bc_probe_scenario(cfg, train_scenarios):
    """(scenario, dn_return|None): the FIRST RESCUABLE DEATH when labels exist.

    A probe on an arbitrary scenario is foolable: counting non-hold actions is
    fooled by holds and by status-quo asserts. On a rescuable death the outcome
    separates: the expert's posture survives where do-nothing dies, so
    `greedy_return > dn_return + margin`
    certifies the CONDITIONAL behaviour, not just activity.
    """
    labels_path = resolve_labels_path(cfg)   # network-pinned
    by_id = {}
    for sp in train_scenarios:
        sid = sp.scenario_id if hasattr(sp, "scenario_id") else sp.get("scenario_id")
        by_id[str(sid)] = sp
    if labels_path:
        try:
            labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
            for sid, lab in labels.items():
                if lab.get("rescuable") and sid in by_id:
                    return by_id[sid], float(lab.get("dn_return", 0.0))
        except Exception as e:
            logger.warning("BC probe: labels unreadable (%s); falling back", e)
    return train_scenarios[0], None


def _bc_greedy_probe(cfg, obs_map, catalog, network, params, train_scenarios):
    """One GREEDY rollout on the probe scenario: (return, non-hold count).

    Used at the post-BC gate AND at every checkpoint (the entropy bonus can
    erase a certified clone during PPO; only a DURING-training
    measurement separates never-cloned from cloned-then-forgotten).
    """
    import jax.numpy as _jnp

    from rl.networks import eval_action_md as _eval_act
    from wds.envs.env import make_env as _mk

    env = _mk(cfg, observation_map=obs_map, catalog=catalog)
    try:
        spec, _dn = _bc_probe_scenario(cfg, train_scenarios)
        spec = spec.to_dict(include_hash=True) if hasattr(spec, "to_dict") else spec
        obs, info = env.reset(options={"scenario": spec})
        ret, nonhold = 0.0, 0
        for _ in range(int(spec.get("horizon_steps", 288))):
            out = network.apply(params, _jnp.asarray(obs[None, :]), train=False)
            a = np.asarray(_eval_act(out.logits, _jnp.asarray(info["action_mask"][None, :, :])))[0]
            nonhold += int((a != 0).sum())
            obs, r, term, trunc, info = env.step(a)
            ret += float(r)
            if term or trunc:
                break
    finally:
        env.close()
    return ret, nonhold


def main(argv=None) -> None:
    configure_logging()
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(Path(args.config)), args)
    network_name_from_config(cfg)  # network pin, before anything else runs

    # Skip if this exact RESOLVED config already trained to completion. Code
    # changes are invisible to the hash; delete runs/<name>/checkpoints/.run_hash
    # to force a rerun after env-code changes.
    # Resolve the SCENARIO STREAM before the run hash, so that changing the
    # shuffle or its seed counts as a different run rather than silently reusing
    # a cached one -- and so the run's own config.yaml / run_spec.json record how
    # its data stream was built. The seed falls back to the RUN seed, not to
    # `base_seed` alone: seeding it from base_seed makes every "seed replicate"
    # sweep an identical scenario order and understates run-to-run spread.
    _collection = cfg.setdefault("collection", {})
    _sc_seed = _collection.get("scenario_seed")
    if _sc_seed is None:
        _sc_seed = _collection.get("base_seed")
    if _sc_seed is None:
        _sc_seed = int(cfg.get("seed", 42))
    _sc_shuffle = _collection.get("scenario_shuffle")
    _collection["scenario_seed"] = int(_sc_seed)
    _collection["scenario_shuffle"] = True if _sc_shuffle is None else bool(_sc_shuffle)

    # --seed MUST reach the hashed config and the run NAME, not just the PRNG;
    # otherwise two seeds on one config either silently no-op or fork into an
    # anonymous `<name>_1`. See `scripts.common.apply_seed_override`.
    run_name, seed = apply_seed_override(cfg, args.seed, "ppo_md_run")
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
    from rl.buffer import RolloutBufferMD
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
    # The corpus AS LOADED, before the sampling block rewrites `train_scenarios`
    # into an oversampled slot list. Needed for `train_corpus_hash`.
    _raw_train_scenarios = list(train_scenarios)
    # log the RESOLVED corpus: a run scored against the wrong network's fires is
    # otherwise indistinguishable in the log from a correct one
    logger.info("Loaded %d training scenarios from %s",
                len(train_scenarios), train_path)

    # --- winnable-distribution sampling ------------------------------------
    # scenarios.sampling: {labels_path, tier_exclude: [3], oversample_weight: 3}
    # labels_path maps scenario_id -> {tier, dn_return, rescuable}; produced by
    # scripts/data/compute_scenario_baselines.py. Tier filtering DROPS the
    # physics-infeasible mass from training; rescuable do-nothing deaths (the
    # learning-rich minority) are duplicated `oversample_weight`x, which the
    # shuffled cursor then mixes uniformly.
    sampling = cfg.get("scenarios", {}).get("sampling")
    if sampling:
        _lp = resolve_labels_path(cfg)   # network-pinned
        labels = json.loads(Path(_lp).read_text(encoding="utf-8"))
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
    # the same guard the continuous trainer carries: an un-charged early
    # exit must be bootstrapped or it becomes the argmax (see that module)
    from scripts.train_ppo_cont import _assert_truncation_is_bootstrapped
    # `implements_bootstrap=False`: this trainer's rollout loop does not apply it
    _assert_truncation_is_bootstrapped(cfg, ppo_cfg, implements_bootstrap=False)
    # WHAT THE CONFIG RESOLVES TO, not what it declares (see
    # rl.model_factory.describe_network_config).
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
    # Same stamp the run_spec carries, travelling INSIDE every checkpoint so a
    # .pkl answers "what design and corpus was this trained on" on its own.
    _provenance = training_provenance(cfg, scenario_hashes)

    optimizer, max_env_steps = build_optimizer(cfg, ppo_cfg)
    opt_state = optimizer.init(params)

    # --- BC warm-start ------------------------------------------------------
    bc_cfg = cfg.get("bc_warmstart", {})
    if bc_cfg.get("enabled"):
        from rl.bc import collect_dataset, pretrain

        bc_env = make_env(cfg, observation_map=obs_map, catalog=catalog)
        try:
            bc_collect_cfg = dict(bc_cfg)
            bc_collect_cfg.setdefault("gamma", float(cfg.get("learner", {}).get("gamma", 0.997)))
            bc_obs, bc_act, bc_stats, bc_moves, bc_rets = collect_dataset(
                bc_env, train_scenarios, bc_collect_cfg, int(bc_cfg.get("episodes", 40)))
        finally:
            bc_env.close()
        params, bc_train = pretrain(
            network, params, catalog, bc_obs, bc_act,
            move_mask=bc_moves, move_weight=float(bc_cfg.get("move_weight", 20.0)),
            mc_returns=bc_rets,
            epochs=int(bc_cfg.get("epochs", 40)),
            batch_size=int(bc_cfg.get("batch_size", 512)),
            lr=float(bc_cfg.get("lr", 1e-3)), seed=seed)
        # Freeze the clone as the KL anchor's reference, and keep
        # its return stats to SEED the running-return normalizer so the
        # warmed critic and the normalizer agree on scale at hand-off.
        bc_ref_params = params
        bc_ret_stats = bc_train.get("ret_stats")
        opt_state = optimizer.init(params)  # fresh optimizer over cloned params
        bc_stats.update(bc_train)

        # HOLD-COLLAPSE GATE + CLONE-DRIFT PROBE.
        # A clone is only a clone if its GREEDY rollout earns like the expert
        # (accuracy alone is the hold base rate under imbalanced labels), and
        # a clone certified once can still be ERASED during PPO (by the entropy
        # bonus) -- so the same probe also runs at every checkpoint and logs
        # into metrics.jsonl.
        g_ret, g_nonhold = _bc_greedy_probe(cfg, obs_map, catalog, network, params, train_scenarios)
        _probe_spec, _probe_dn = _bc_probe_scenario(cfg, train_scenarios)
        bc_stats["greedy_gate_return"] = g_ret
        bc_stats["greedy_gate_nonhold_actions"] = g_nonhold
        bc_stats["probe_scenario"] = str(_probe_spec.scenario_id if hasattr(_probe_spec, "scenario_id")
                                         else _probe_spec.get("scenario_id"))
        bc_stats["probe_dn_return"] = _probe_dn
        logger.info("BC greedy gate: return %.1f (expert mean %.1f, probe dn %s), %d non-hold actions",
                    g_ret, bc_stats["expert_return_mean"], _probe_dn, g_nonhold)
        if g_nonhold == 0:
            raise RuntimeError(
                "BC hold-collapse: the cloned policy's GREEDY rollout took zero "
                "non-hold actions -- the clone is do-nothing.")
        if _probe_dn is not None and g_ret < _probe_dn + 50.0 and bool(bc_cfg.get("gate_strict", True)):
            raise RuntimeError(
                f"BC gate FAILED: greedy return {g_ret:.1f} does not "
                f"beat do-nothing ({_probe_dn:.1f}) by the +50 rescue margin on the "
                f"rescuable probe scenario -- the clone has not learned the "
                f"conditional (fire -> lift). Check state coverage (explore_eps).")
        (run_dir / "bc_warmstart.json").write_text(json.dumps(
            {**bc_stats, "expert_delta_m": bc_cfg.get("expert_delta_m", 5.0)}, indent=2))
        logger.info("BC warm-start done: %s", bc_stats)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(
        ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer,
        bc_ref_params=(bc_ref_params if bc_cfg.get("enabled") else None)))
    # The gradient path above is jitted; these jit the two other hot paths --
    # the per-step rollout forward+sample (fused into one dispatch) and the
    # once-per-rollout GAE bootstrap value. `apply_fn` itself stays UNJITTED
    # for `make_ppo_update_step`, which traces it inside the outer jit;
    # jitting it there would only nest.
    rollout_step_jit = make_rollout_step_md(apply_fn)
    apply_fn_jit = jax.jit(apply_fn, static_argnames=("train",))

    # --- environments ------------------------------------------------------
    collection = cfg.get("collection", {})
    num_envs = int(collection.get("num_envs", 8))
    buffer = RolloutBufferMD(ppo_cfg.rollout_steps, num_envs, obs_dim, catalog.n_actuators, catalog.max_levels)

    # running-return normaliser state (ppo.normalize_returns); seeded from the
    # BC episodes' MC-return stats when available (the warmed critic is
    # fitted at returns/std with THESE stats -- a cold normalizer would hand
    # PPO a different scale than the critic expects).
    _ret_acc = np.zeros(num_envs, dtype=np.float64)
    _rn = {"count": 1e-4, "mean": 0.0, "m2": 1.0}
    if bc_cfg.get("enabled"):
        _brs = bc_ret_stats if "bc_ret_stats" in dir() else None
        _brs = bc_ret_stats  # defined by the BC block whenever enabled
        if _brs:
            _rn = {"count": float(_brs["count"]), "mean": float(_brs["mean"]),
                   "m2": float(_brs["std"]) ** 2 * float(_brs["count"])}
            logger.info("return normalizer seeded from BC: n=%d mean=%.2f std=%.2f",
                        _brs["count"], _brs["mean"], _brs["std"])

    def _rn_update(x: np.ndarray) -> None:
        # parallel Welford over the batch of discounted-return accumulators
        n = x.size
        if n == 0:
            return
        bm = float(x.mean()); bv = float(x.var())
        d = bm - _rn["mean"]; tot = _rn["count"] + n
        _rn["mean"] += d * n / tot
        _rn["m2"] += bv * n + d * d * _rn["count"] * n / tot
        _rn["count"] = tot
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
    _n_clipped = 0
    _n_terminal_over = 0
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
                    _ret_acc[done if isinstance(done, np.ndarray) else np.asarray(done)] = 0.0
                else:
                    buffer_reward = reward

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
                apply_fn=apply_fn_jit, update_step_jit=update_step_jit,
            )
            update_count += n_updates
            if agg:
                if ppo_cfg.normalize_returns:
                    agg["return_norm_std"] = float(np.sqrt(max(_rn["m2"] / _rn["count"], 1e-8)))
                agg.update({"env_step": env_step, "update_count": update_count, "elapsed_s": time.time() - t0,
                            "action_space": "multi_discrete"})
                agg.update(cursor.coverage())
                if stats.finished_returns:
                    agg["episode_return_mean"] = float(np.mean(stats.finished_returns[-100:]))
                    agg["episode_length_mean"] = float(np.mean(stats.finished_lengths[-100:]))
                # WHAT THE REWARD CLIP TOUCHED (see the clip block above).
                # `reward_clip_terminal_over` must stay 0 by construction --
                # terminal rows are exempt -- and is logged so the exemption is
                # verifiable from the artifact rather than trusted.
                agg["reward_clip_live_events"] = int(_n_clipped)
                agg["reward_clip_terminal_over"] = int(_n_terminal_over)
                metrics_logger.log(agg)
                if update_count % 10 == 0:
                    logger.info(_progress_line(env_step, agg))

            if env_step - last_checkpoint_step >= checkpoint_every:
                save_checkpoint(run_dir / "checkpoints" / f"step_{env_step}.pkl",
                                params, opt_state, rng, env_step, update_count,
                                provenance=_provenance)
                last_checkpoint_step = env_step
                if bc_cfg.get("enabled"):
                    # clone-drift probe + probe-DELTA detector: a probe
                    # UNCHANGED across consecutive checkpoints means training
                    # is doing nothing to the greedy policy -- the
                    # covariate-shift signature as a time series.
                    try:
                        p_ret, p_nonhold = _bc_greedy_probe(cfg, obs_map, catalog, network, params, train_scenarios)
                        _last = getattr(main, "_last_probe", None)
                        frozen = int(getattr(main, "_probe_frozen", 0))
                        frozen = frozen + 1 if (_last is not None and abs(p_ret - _last) < 1e-6) else 0
                        main._last_probe, main._probe_frozen = p_ret, frozen
                        metrics_logger.log({"env_step": env_step, "bc_probe_greedy_return": p_ret,
                                            "bc_probe_nonhold": p_nonhold,
                                            "bc_probe_frozen_streak": frozen})
                        logger.info("clone-drift probe @%d: greedy %.1f, non-hold %d, frozen-streak %d",
                                    env_step, p_ret, p_nonhold, frozen)
                        if p_nonhold == 0:
                            logger.warning("CLONE DISSOLVED: greedy policy is all-hold at step %d", env_step)
                        if frozen >= 3:
                            logger.warning("PROBE FROZEN x%d: greedy policy unchanged since step ~%d -- "
                                           "PPO is not moving the greedy mode", frozen, env_step - frozen * checkpoint_every)
                    except Exception as e:
                        logger.warning("clone-drift probe failed: %s", e)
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
            logger.info(
                "Scenario coverage: %d/%d train scenarios seen (%.1f%%) over %.2f pass(es)%s",
                cov["scenarios_seen"], cov["scenarios_total"], 100.0 * cov["scenario_coverage"],
                cov["scenario_passes"],
                "" if cov["scenario_coverage"] >= 1.0 else
                "  -- WARNING: this run never saw the whole training corpus",
            )
        finally:
            env.close()

        # A CRASHED RUN MUST NOT LOOK COMPLETE. If an exception still wrote
        # final.pkl AND .run_hash here, should_skip() would skip the re-run
        # silently. Neither artefact is written on a crash.
        if _crashed:
            logger.error(
                "Run CRASHED at env_step %s -- NOT writing final.pkl and NOT marking done. "
                "The run dir %s is incomplete; inspect logs/metrics.jsonl.",
                f"{env_step:,}", run_dir)
        else:
            save_checkpoint(run_dir / "checkpoints" / "final.pkl", params, opt_state, rng,
                            env_step, update_count, provenance=_provenance)
            if _interrupted:
                logger.info("Interrupted at step %s: final.pkl written, run NOT marked done "
                            "(re-running will resume from scratch, not be skipped).",
                            f"{env_step:,}")
            else:
                logger.info("Training complete. Final step: %s", f"{env_step:,}")
                mark_done(run_dir / "checkpoints", train_hash)


if __name__ == "__main__":
    main()
