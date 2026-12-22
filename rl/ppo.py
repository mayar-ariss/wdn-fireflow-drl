"""PPO for multi-discrete (factored) action spaces: config, loss, update step,
reward scaling, the solver-failure bootstrap and the epoch loop.

The policy loss uses the JOINT ratio ``exp(sum_k (new_logp_k - old_logp_k))``
and the standard clipped surrogate on that scalar per sample
(:func:`_ppo_core_loss`). Per-head ratio clipping, value clipping, mean-over-
heads entropy and a per-head entropy-floor hinge are not supported (per-head
clipping removes the joint trust region), and
``scripts.train_common.check_config_keys`` refuses a config that names one.

Diagnostics: ``entropy_per_head`` (K,), its min/max/mean, ``entropy_joint``,
and per-head ratio statistics. ``ratio_*`` and ``clip_fraction`` are the joint
ratio's.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from rl.buffer import ppo_batch_md_to_jax
from rl.networks import recompute_log_prob_and_entropy_md

EPS_STABILITY = 1e-6  # denominator epsilon for advantage normalisation / explained variance


@struct.dataclass
class PPOConfig:
    """PPO hyperparameters (see ``build_ppo_config`` in ``scripts/train_common.py``
    for how they are read from a YAML config)."""

    clip_epsilon: float = 0.2
    vf_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 0.99  # used by GAE (rl.buffer), not by the loss
    gae_lambda: float = 0.95  # used by GAE (rl.buffer), not by the loss

    normalize_advantage: bool = True
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    minibatch_size: int = 256
    rollout_steps: int = 256

    # Early-stop the epoch loop when approx_kl exceeds this (None = off); guards
    # against destructive updates under a constant lr.
    target_kl: float | None = None

    # VecNormalize-style running-return reward scaling: returns are bimodal
    # (deaths vs survivals), so a cross-batch std is steadier than the batch's.
    # Buffer rewards only; logged episode returns stay raw.
    normalize_returns: bool = False

    # Add gamma * V(final_obs) to a solver-failure truncation instead of treating
    # it as terminal. Opt-in because it changes returns; see
    # scripts.train_common.assert_truncation_is_bootstrapped for when it is required.
    bootstrap_truncation: bool = False

    # Clip on the return-normalised reward, live rows only (None = off); see
    # ReturnNormalizer for why terminal rows are exempt.
    reward_clip: float | None = 10.0


def _ppo_core_loss(
    new_log_probs: jnp.ndarray,
    entropy: jnp.ndarray,
    values: jnp.ndarray,
    old_log_probs: jnp.ndarray,
    advantages: jnp.ndarray,
    returns: jnp.ndarray,
    cfg: PPOConfig,
    entropy_scale: jnp.ndarray | float = 1.0,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Clipped surrogate + value loss + entropy bonus on a scalar (joint) ratio."""
    if cfg.normalize_advantage:
        advantages = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + EPS_STABILITY)

    ratio = jnp.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * advantages
    policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))

    value_loss = 0.5 * jnp.mean((values - returns) ** 2)

    entropy_mean = jnp.mean(entropy)
    entropy_loss = -entropy_mean
    loss = policy_loss + cfg.vf_coef * value_loss + cfg.entropy_coef * entropy_scale * entropy_loss

    var_returns = jnp.var(returns)
    metrics = {
        "loss": loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
        "clip_fraction": jnp.mean(jnp.abs(ratio - 1.0) > cfg.clip_epsilon),
        "approx_kl": jnp.mean(old_log_probs - new_log_probs),
        "explained_variance": 1.0 - jnp.var(returns - values) / (var_returns + EPS_STABILITY),
        "ratio_mean": jnp.mean(ratio),
        "ratio_std": jnp.std(ratio),
        "ratio_min": jnp.min(ratio),
        "ratio_max": jnp.max(ratio),
        "advantage_mean": jnp.mean(advantages),
        "advantage_std": jnp.std(advantages),
        "value_mean": jnp.mean(values),
        "value_std": jnp.std(values),
        "return_mean": jnp.mean(returns),
    }
    return loss, metrics


def ppo_loss_md(
    params: Any,
    batch: Dict[str, jnp.ndarray],
    cfg: PPOConfig,
    *,
    apply_fn: Callable[[Any, jnp.ndarray, bool], Any],
    coef_scales: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """PPO loss on a batch of multi-discrete transitions.

    ``coef_scales`` (1,) = [entropy_scale], always ones from the trainers. It is
    a runtime input because a compile-time 1.0 lets XLA fold it and moves the
    last bits of every update. ``None`` = that folded 1.0.

    ``batch`` keys: ``obs`` (B, D); ``action`` (B, K) int32; ``old_log_prob`` (B,);
    ``advantage`` (B,); ``returns`` (B,); ``mask`` (B, K, L) bool;
    ``old_per_head_log_prob`` (B, K), read only by the per-head ratio diagnostic.
    The buffer also supplies ``value``, which the loss does not read.
    """
    ent_scale = coef_scales[0] if coef_scales is not None else 1.0
    obs = batch["obs"]
    actions = batch["action"]
    old_log_probs = batch["old_log_prob"]
    advantages = batch["advantage"]
    returns = batch["returns"]
    mask = batch["mask"]

    output = apply_fn(params, obs, train=True)
    logits = output.logits  # (B, K, L)
    values = output.value.squeeze(-1)  # (B,)

    new_log_probs, entropy_joint, new_per_head_log_probs, per_head_entropy = (
        recompute_log_prob_and_entropy_md(logits, mask, actions)
    )
    loss, metrics = _ppo_core_loss(
        new_log_probs, entropy_joint, values, old_log_probs, advantages, returns, cfg,
        entropy_scale=ent_scale,
    )
    per_head_ratio = jnp.exp(new_per_head_log_probs - batch["old_per_head_log_prob"])
    metrics["per_head_ratio_mean"] = jnp.mean(per_head_ratio)
    metrics["per_head_ratio_std"] = jnp.std(per_head_ratio)
    metrics["per_head_ratio_max"] = jnp.max(per_head_ratio)

    entropy_per_head_vec = jnp.mean(per_head_entropy, axis=0)  # (K,)
    metrics["entropy_per_head"] = entropy_per_head_vec
    metrics["entropy_per_head_min"] = jnp.min(entropy_per_head_vec)
    metrics["entropy_per_head_max"] = jnp.max(entropy_per_head_vec)
    metrics["entropy_per_head_mean"] = jnp.mean(entropy_per_head_vec)
    metrics["entropy_joint"] = jnp.mean(entropy_joint)
    return loss, metrics


def make_ppo_update_step(
    *,
    ppo_cfg: PPOConfig,
    apply_fn: Callable[[Any, jnp.ndarray, bool], Any],
    optimizer: optax.GradientTransformation,
) -> Callable:
    """Build ``update_step(params, opt_state, batch, rng) -> (params, opt_state, rng, metrics)``.

    Wrap the result in ``jax.jit``. Gradients are clipped by global norm before
    the optimizer (in addition to any clipping the optimizer chain performs).
    """

    def update_step(params, opt_state, batch, rng_key, coef_scales=None):
        def compute_loss(p):
            return ppo_loss_md(p, batch, ppo_cfg, apply_fn=apply_fn, coef_scales=coef_scales)

        (loss, loss_metrics), grads = jax.value_and_grad(compute_loss, has_aux=True)(params)
        grad_norm = optax.tree.norm(grads)
        if ppo_cfg.max_grad_norm is not None and ppo_cfg.max_grad_norm > 0:
            clip_coef = jnp.minimum(1.0, ppo_cfg.max_grad_norm / (grad_norm + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)
            grad_norm_clipped = optax.tree.norm(grads)
        else:
            grad_norm_clipped = grad_norm

        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        rng_key, _ = jax.random.split(rng_key)

        metrics = dict(loss_metrics)
        metrics["grad_norm"] = grad_norm
        metrics["grad_norm_clipped"] = grad_norm_clipped
        return new_params, new_opt_state, rng_key, metrics

    return update_step


# =============================================================================
# What the buffer is given: reward scaling and the solver-failure bootstrap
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
    boot = np.zeros(len(infos), dtype=np.float64)
    solver = np.array([bool((info or {}).get("solver_failure_truncated", False)) for info in infos])
    idx = np.flatnonzero(solver & truncated & ~terminated)
    if ppo_cfg.bootstrap_truncation and idx.size:
        v = apply_fn(params, jnp.asarray(next_obs[idx]), train=False).value.squeeze(-1)
        boot[idx] = ppo_cfg.gamma * np.asarray(v)
    return boot


# =============================================================================
# One PPO phase: GAE -> epochs x minibatches -> aggregated metrics
# =============================================================================


def ppo_epochs(params, opt_state, rng, *, buffer, ppo_cfg, update_step_jit):
    """The epoch x minibatch loop over a GAE-filled buffer (then reset)."""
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
    last_value = np.asarray(apply_fn(params, jnp.asarray(last_obs), train=False).value.squeeze(-1))
    buffer.compute_returns_and_advantages(last_value=last_value, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
    return ppo_epochs(params, opt_state, rng, buffer=buffer, ppo_cfg=ppo_cfg, update_step_jit=update_step_jit)
