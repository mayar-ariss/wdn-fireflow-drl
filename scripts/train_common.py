"""The trainer's building blocks: the CLI, config and run preparation, the
scenario stream, the run artifacts, the return normaliser and truncation
bootstrap, episode bookkeeping, the PPO update and the crash-safe wrap-up.
``train_ppo.py`` holds the rollout loop for both action spaces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from scripts.common import apply_seed_override, resolve_num_workers
from scripts.runs import compute_input_hash, find_completed_run, mark_done, runs_dir_for_config
from wds.paths import (load_conveyance_labels, network_name_from_config, resolve_labels_path,
                       resolve_scenario_path)
from wds.scenarios.library import load_scenarios, load_stamped, scenario_list_hash

logger = logging.getLogger(__name__)


# =============================================================================
# Config and run preparation
# =============================================================================


def parse_args(argv=None, description: str = "Train a PPO agent.") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    # no default: a bare run would silently train whichever network it named
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-env-steps", type=int, default=None)
    parser.add_argument("--force", action="store_true",
                        help="Re-train even if the cache says up-to-date. The key covers the resolved "
                             "config and the files it names and is BLIND TO CODE, so an env/reward/trainer "
                             "correctness fix cannot invalidate it and the re-run silently no-ops. "
                             "Equivalent manual lever: delete "
                             "<run-dir>/checkpoints/.run_hash, or scripts.runs.purge_run_dir.")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def prepare_run(cfg: Dict[str, Any], args: argparse.Namespace, default_name: str):
    """Fix the scenario stream and the seed into ``cfg``, then hash it and the files it names.

    Returns ``(run_name, seed, run_output_dir, train_hash)``, or ``None`` when an
    identical run already finished and ``--force`` is not given. The hash covers
    the resolved config and the bytes of the model, scored junctions, train corpus,
    catalog and labels, not the trainer code.
    """
    from wds.envs.env import catalog_path_from_config

    # Resolved before the hash, so a different shuffle or seed is a different run.
    # Order: scenario_seed, base_seed, run seed; `--seed` then overrides it below.
    collection = cfg.setdefault("collection", {})
    sc_seed = collection.get("scenario_seed")
    if sc_seed is None:
        sc_seed = collection.get("base_seed")
    if sc_seed is None:
        sc_seed = int(cfg.get("seed", 42))
    shuffle = collection.get("scenario_shuffle")
    collection["scenario_seed"] = int(sc_seed)
    collection["scenario_shuffle"] = True if shuffle is None else bool(shuffle)

    # --seed must reach the hashed config and the run name, or a second seed on
    # one config silently reuses the first one's run.
    run_name, seed = apply_seed_override(cfg, args.seed, default_name)
    run_output_dir = Path(cfg.get("run", {}).get("output_dir", str(runs_dir_for_config(cfg))))
    files = compute_input_hash(cfg, resolve_scenario_path(cfg, "train"), catalog_path_from_config(cfg),
                               *filter(None, [resolve_labels_path(cfg)]))
    train_hash = hashlib.sha256((json.dumps(cfg, sort_keys=True, default=str) + files).encode("utf-8")).hexdigest()
    # search the numeric forks too: `mark_done` stamps the fork `resolve_run_dir` made
    done = find_completed_run(run_output_dir, run_name, train_hash)
    if done is not None and not args.force:
        print(f"  Up-to-date ({done.name}) — skipping; pass --force to re-train "
              f"(the key does not cover the trainer CODE)")
        return None
    return run_name, seed, run_output_dir, train_hash


def assert_truncation_is_bootstrapped(cfg: Dict[str, Any], ppo_cfg) -> None:
    """Raise ``ValueError`` on a config where ending the episode early is the argmax.

    ``env.solver_failure_is_truncation`` removes a solver failure's absorbing
    charge and GAE zeroes the bootstrap on done rows, so under a reward bounded
    above by 0 a crashed solve scores 0 for every remaining step and beats
    surviving. ``ppo.bootstrap_truncation`` (see :func:`truncation_bootstrap`)
    makes the flag sound.
    """
    if not bool((cfg.get("env") or {}).get("solver_failure_is_truncation", False)):
        return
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


def check_config_keys(cfg: Dict[str, Any]) -> None:
    """Raise ``ValueError`` on a key nothing reads: misspelled, retired or in the wrong
    block (``gamma`` belongs under ``learner``), it would train the default instead.
    The ``env`` block is checked by ``make_env``.
    """
    from dataclasses import fields

    from rl.model_factory import KNOWN_NETWORK_KEYS
    from rl.ppo import PPOConfig
    from wds.envs.mask import MultiDiscreteRateLimitConfig

    learner = {"lr", "lr_schedule", "lr_end", "gamma", "max_grad_norm"}
    sampling = {"labels_path", "tier_exclude", "oversample", "oversample_weight", "exclude_conveyance_limited"}
    known = {
        "": {"seed", "inp_path", "run", "env", "masking", "action_space", "scenarios", "scenario_sampling",
             "collection", "checkpoint", "ppo", "learner", "network", "evaluation"},
        "run": {"name", "output_dir"},
        "masking": {"rate_limits"},
        "masking.rate_limits": {f.name for f in fields(MultiDiscreteRateLimitConfig)},
        "action_space": {"type", "catalog_path"},
        "scenarios": {"train_path", "val_path", "eval_path", "stress_path", "sampling"},
        "scenarios.sampling": sampling,
        "scenario_sampling": sampling,
        "collection": {"num_envs", "max_env_steps", "scenario_seed", "base_seed", "scenario_shuffle"},
        "checkpoint": {"every_env_steps"},
        "ppo": {f.name for f in fields(PPOConfig)} - learner,
        "learner": learner,
        "network": KNOWN_NETWORK_KEYS,
    }
    unknown = []
    for block, keys in known.items():
        node: Any = cfg
        for part in filter(None, block.split(".")):
            node = node.get(part) or {}
        unknown += [f"{block}.{k}".lstrip(".") for k in sorted(set(node) - keys)]
    if unknown:
        raise ValueError(f"config keys nothing reads: {unknown}; templates/train.yaml lists every key and its block")


def build_ppo_config(cfg: Dict[str, Any]):
    """``PPOConfig`` from the ``ppo`` and ``learner`` blocks."""
    from rl.ppo import PPOConfig

    ppo = cfg.get("ppo", {})
    learner = cfg.get("learner", {})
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
    num_envs = int(collection.get("num_envs", 8))
    if ppo_cfg.minibatch_size > ppo_cfg.rollout_steps * num_envs:
        # zero minibatches per epoch: the run would finish without one update
        raise ValueError(f"ppo.minibatch_size ({ppo_cfg.minibatch_size}) is larger than the rollout, "
                         f"rollout_steps x num_envs = {ppo_cfg.rollout_steps} x {num_envs}")

    lr_fn: Any = lr
    if lr_schedule in ("linear", "cosine"):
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
    """Scenarios for ``train`` / ``val`` / ``eval`` / ``stress``.

    A missing train corpus raises ``FileNotFoundError`` (training on it would
    run fire-free days); any other missing split is an empty list and a
    warning. Takes the whole config: the corpus is pinned to the network of
    ``env.inp_path`` (see ``wds.paths.resolve_scenario_path``), so a missing
    ``scenarios`` block cannot fall back to another network's fires.
    """
    path = resolve_scenario_path(cfg, split)
    if path.exists() or split == "train":
        return load_scenarios(path), path
    logger.warning("Scenario file not found: %s", path)
    return [], path


def sample_train_scenarios(cfg: Dict[str, Any], scenarios: list) -> list:
    """``scenarios.sampling`` over the train corpus as loaded: the slot list.

    Labels come from ``scripts/data/compute_scenario_baselines.py`` and are
    refused when computed from another corpus. ``tier_exclude`` drops the
    physics-infeasible scenarios and ``oversample`` (default
    ``rescuable``) picks the label to boost. Without a sampling block
    the corpus comes back unchanged.
    """
    sampling = cfg.get("scenarios", {}).get("sampling")
    if not sampling:
        return scenarios
    p = resolve_labels_path(cfg)   # network-pinned
    if p is None or not Path(p).exists():
        # falling back to the full corpus would train a distribution the config does not name
        raise FileNotFoundError(f"scenarios.sampling needs labels at {p}; run "
                                "scripts/data/compute_scenario_baselines.py for this corpus first")
    labels = load_stamped(p, scenario_list_hash(scenarios))["scenarios"]
    return apply_sampling(cfg, scenarios, labels, str(sampling.get("oversample", "rescuable")))


def apply_sampling(cfg: Dict[str, Any], train_scenarios: list, labels: Dict[str, Any],
                   oversample: str) -> list:
    """``scenarios.sampling`` slot list: tier and (opt-in) conveyance filters, then hits x ``oversample_weight``."""
    sampling = cfg.get("scenarios", {}).get("sampling")
    excl = {int(t) for t in sampling.get("tier_exclude", [])}
    wt = int(sampling.get("oversample_weight", 1))
    # Conveyance-limited scenarios teach nothing. Opt-in: an unset key is absent
    # from `train_hash`, so a default that changed the corpus would stay skip-eligible.
    sev = (load_conveyance_labels(cfg, "train", scenario_list_hash(train_scenarios))
           if sampling.get("exclude_conveyance_limited") else {})
    if sampling.get("exclude_conveyance_limited") and not sev:
        logger.warning("exclude_conveyance_limited set but no scenario_severity.json found; "
                       "regenerate the corpus with scripts/data/generate_scenarios.py. NOT excluding.")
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
    # `train_scenarios_hash` covers the oversampled slot list; `*_corpus_hash` covers
    # each split as it sits on disk and is the one to compare for drift.
    scenario_hashes = {}
    for split in ("train", "val", "eval", "stress"):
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

    Each pass is a fresh permutation seeded from ``(seed, pass_index)``, so a
    same-seed run replays exactly; ``shuffle=False`` gives a deterministic
    round-robin. Shuffled because a run may not finish a pass (longer survival
    buys fewer episodes), and a round-robin would always miss the same file tail.
    """

    def __init__(self, specs: list, seed: int = 123, shuffle: bool = True):
        self._specs = [s.to_dict(include_hash=True) if hasattr(s, "to_dict") else s for s in specs]
        if not self._specs:
            raise ValueError("no training scenarios to serve")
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

    def next_options(self, count: int) -> List[Dict[str, Any]]:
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
        """How much of the training corpus this run has handed out.

        Counted at hand-out, so it over-reports by at most ``num_envs`` in-flight
        episodes; for finished episodes read ``logs/episodes.jsonl``.
        """
        n = len(self._specs)
        return {
            "scenarios_total": n,
            "scenarios_seen": len(self._served),
            "scenario_coverage": len(self._served) / n,
            "scenario_passes": self._pass + self._index / n,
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
                    *, action_space: str, provenance: Dict[str, Any] | None = None) -> None:
    """Write a checkpoint stamped with the design and corpus it was trained on.

    ``provenance`` is :func:`scripts.provenance.training_provenance`, stored in
    the pickle. Optional; readers must treat an absent stamp as unverified,
    never as matching.
    """
    with open(path, "wb") as f:
        pickle.dump(
            {
                "params": params,
                "opt_state": opt_state,
                "rng": rng,
                "env_step": env_step,
                "update_count": update_count,
                "action_space": action_space,
                "provenance": provenance,
            },
            f,
        )


def save_run_artifacts(run_dir: Path, cfg: Dict[str, Any], obs_map: Dict[str, Any], params,
                       scenario_hashes: Dict[str, Any], *, graph_spec: Dict[str, Any] | None,
                       action_files: Dict[str, Any],
                       contracts: Dict[str, Any], dims: Dict[str, Any],
                       action_space: Dict[str, Any]) -> None:
    """The contract copies evaluation rebuilds from, ``config.yaml`` and ``run_spec.json``.

    ``action_files`` maps file name to the action contract JSON;
    ``contracts``, ``dims`` and ``action_space`` add the catalog's entries.
    Read by ``scripts/eval_policy.py`` (``config``, ``water_network``,
    ``action_space.type``, ``dims``, ``contracts``).
    """
    import platform

    import jax
    import yaml

    from scripts.provenance import graph_spec_hash, training_provenance
    from wds.envs.env import observation_norm_fingerprint

    # the graph is part of a GNN model, so it travels with the run (eval rebuilds from this copy)
    files = {"observation_map.json": obs_map, **action_files}
    if graph_spec is not None:
        files["graph_spec.json"] = graph_spec
    for name, doc in files.items():
        (run_dir / name).write_text(json.dumps(doc, indent=2))
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    run_spec = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "runtime": {"jax": jax.__version__, "platform": platform.platform(),
                    "python": platform.python_version()},
        "config": cfg,
        # derived from THIS run's config, never a constant
        "water_network": network_name_from_config(cfg),
        "seeds": {"seed": int(cfg.get("seed", 42))},
        "contracts": {
            "obs_contract_hash": obs_map.get("contract_hash", ""),
            **contracts,
            "graph_spec_hash": graph_spec_hash(graph_spec),
            # observation conditioning actually applied ("none" when off);
            # an absent stamp is not matching
            "observation_norm_fingerprint": observation_norm_fingerprint(
                bool((cfg.get("env", {}).get("observation_norm") or {}).get("enabled", False)),
                obs_map),
            # design and corpus content, each on its own: `train_hash` says only that something changed
            **training_provenance(cfg, scenario_hashes),
        },
        "dims": {"obs_dim": int(obs_map["obs_dim"]), **dims},
        "network": {"type": cfg.get("network", {}).get("type", "mlp"),
                    "n_params": int(sum(x.size for x in jax.tree_util.tree_leaves(params)))},
        "action_space": action_space,
    }
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec, indent=2))


# =============================================================================
# Reward normalisation and episode bookkeeping (logs/episodes.jsonl)
# =============================================================================


class ReturnNormalizer:
    """``ppo.normalize_returns``: divide each reward by a running std of the
    discounted return, then clip live rows to ``ppo.reward_clip``.

    Terminal rows are exempt so the absorbing charge still ranks an early death
    below a late one. The two counters make the exemption checkable in
    ``metrics.jsonl``.
    """

    def __init__(self, num_envs: int, ppo_cfg) -> None:
        self.cfg = ppo_cfg
        self.ret = np.zeros(num_envs, dtype=np.float64)
        self.count, self.mean, self.m2 = 1e-4, 0.0, 1.0
        self.n_clipped = 0
        self.n_terminal_over = 0

    def _update(self, x: np.ndarray) -> None:
        # parallel Welford over the batch of discounted-return accumulators
        n = x.size
        if n == 0:
            return
        bm, bv = float(x.mean()), float(x.var())
        d = bm - self.mean
        tot = self.count + n
        self.mean += d * n / tot
        self.m2 += bv * n + d * d * self.count * n / tot
        self.count = tot

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.m2 / self.count, 1e-8)))

    def __call__(self, reward, done):
        """The reward to store in the buffer for this step."""
        if not self.cfg.normalize_returns:
            return reward
        self.ret[:] = self.ret * self.cfg.gamma + reward
        self._update(self.ret)
        scaled = np.asarray(reward, dtype=np.float64) / (self.std + 1e-8)
        live = ~np.asarray(done, dtype=bool)
        out = scaled.copy()
        if self.cfg.reward_clip is not None:
            c = float(self.cfg.reward_clip)
            out[live] = np.clip(scaled[live], -c, c)
            self.n_clipped += int((np.abs(scaled[live]) > c).sum())
            self.n_terminal_over += int((np.abs(scaled[~live]) > c).sum())
        self.ret[np.asarray(done)] = 0.0
        return out

    def log_into(self, agg: Dict[str, Any]) -> None:
        agg["reward_clip_live_events"] = int(self.n_clipped)
        agg["reward_clip_terminal_over"] = int(self.n_terminal_over)
        if self.cfg.normalize_returns:
            agg["return_norm_std"] = self.std


def truncation_bootstrap(params, *, apply_fn, ppo_cfg, next_obs, terminated, truncated,
                         infos) -> np.ndarray:
    """``ppo.bootstrap_truncation``: ``gamma * V(final obs)`` on solver-failure truncations, else 0.

    GAE zeroes done rows, so an uncharged early exit would score 0 and beat
    surviving. Call it before ``reset_subset`` overwrites the final obs and add
    the result after :class:`ReturnNormalizer`: the critic predicts normalised
    returns. Masked on the env's own flag: the 288-step horizon is also
    ``truncated``, but the day really ends and the clock is observed, so it is
    never bootstrapped.
    """
    import jax.numpy as jnp

    boot = np.zeros(len(infos), dtype=np.float64)
    solver = np.array([bool((info or {}).get("solver_failure_truncated", False)) for info in infos])
    idx = np.flatnonzero(solver & truncated & ~terminated)
    if ppo_cfg.bootstrap_truncation and idx.size:
        v = apply_fn(params, jnp.asarray(next_obs[idx]), train=False).value.squeeze(-1)
        boot[idx] = ppo_cfg.gamma * np.asarray(v)
    return boot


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


def ppo_epochs(params, opt_state, rng, *, buffer, ppo_cfg, update_step_jit):
    """The epoch x minibatch loop over a GAE-filled buffer (then reset)."""
    import jax
    import jax.numpy as jnp

    from rl.buffer import ppo_batch_md_to_jax

    step_metrics: List[Dict[str, float]] = []
    last_raw: Dict[str, Any] = {}
    # target_kl: stop after an epoch whose mean approx_kl exceeds it, or
    # mid-epoch on a 4x runaway.
    _tkl = getattr(ppo_cfg, "target_kl", None)
    kl_stop_epoch = -1
    for epoch in range(ppo_cfg.n_epochs):
        rng_np = np.random.default_rng(int(rng[0]) + epoch)
        epoch_kls: List[float] = []
        for indices in buffer.get_minibatch_indices(rng_np, ppo_cfg.minibatch_size):
            jax_batch = ppo_batch_md_to_jax(buffer.get_batch(indices))
            rng, update_rng = jax.random.split(rng)
            # Ones, but a RUNTIME input: folding a constant 1.0 into the loss
            # moves the last bits of every update (see rl.ppo.ppo_loss_md).
            params, opt_state, rng, metrics = update_step_jit(
                params, opt_state, jax_batch, update_rng, jnp.ones(1, dtype=jnp.float32))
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
        if "entropy_per_head" in last_raw:
            agg["entropy_per_head_last"] = np.asarray(last_raw["entropy_per_head"]).tolist()
    agg["kl_early_stop_epoch"] = float(kl_stop_epoch)
    return params, opt_state, rng, agg, len(step_metrics)


def ppo_update(params, opt_state, rng, *, buffer, last_obs, ppo_cfg, apply_fn, update_step_jit):
    """One PPO phase over a full buffer. Returns ``(params, opt_state, rng, metrics, n_updates)``."""
    import jax.numpy as jnp

    last_value = np.asarray(apply_fn(params, jnp.asarray(last_obs), train=False).value.squeeze(-1))
    buffer.compute_returns_and_advantages(last_value=last_value, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
    return ppo_epochs(params, opt_state, rng, buffer=buffer, ppo_cfg=ppo_cfg, update_step_jit=update_step_jit)


# =============================================================================
# Wrap-up
# =============================================================================


def finish_run(run_dir: Path, train_hash: str, *, env, cursor, crashed: bool,
               interrupted: bool, checkpoint: Dict[str, Any]) -> None:
    """Close the envs on every path; write final.pkl and mark done only on a clean exit.

    A crashed run writes neither, since final.pkl plus ``.run_hash`` would make
    the re-run skip it as complete. An interrupted run keeps final.pkl but is not
    marked done. ``checkpoint`` is :func:`save_checkpoint`'s arguments after the path.
    """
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
        env.close()   # removes this run's TEMP/wdsrl_epanet_ctl_* workdir

    env_step = checkpoint["env_step"]
    if crashed:
        logger.error(
            "Run CRASHED at env_step %s -- NOT writing final.pkl and NOT marking done. "
            "The run dir %s is incomplete; inspect logs/metrics.jsonl.",
            f"{env_step:,}", run_dir)
        return
    save_checkpoint(run_dir / "checkpoints" / "final.pkl", **checkpoint)
    if interrupted:
        logger.info("Interrupted at step %s: final.pkl written, run NOT marked done "
                    "(re-running will resume from scratch, not be skipped).", f"{env_step:,}")
    else:
        logger.info("Training complete. Final step: %s", f"{env_step:,}")
        mark_done(run_dir / "checkpoints", train_hash)
