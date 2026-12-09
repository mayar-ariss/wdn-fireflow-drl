"""PPO for multi-discrete (factored) action spaces: config, loss, update step.

The policy loss uses the JOINT ratio ``exp(sum_k (new_logp_k - old_logp_k))``
and the standard clipped surrogate on that scalar per sample
(:func:`_ppo_core_loss`). Per-head ratio clipping, value clipping, mean-over-
heads entropy and a per-head entropy-floor hinge are not supported (per-head
clipping removes the joint trust region), and
``scripts.train_common.build_ppo_config`` refuses a config that selects one.

Diagnostics: ``entropy_per_head`` (K,), its min/max/mean, ``entropy_joint``,
``clip_per_head`` (K,) and its mean/max, and per-head ratio statistics.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp
import optax
from flax import struct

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
    # scripts.train_common.ReturnNormalizer for why terminal rows are exempt.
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
        "entropy_loss": entropy_loss,
        "clip_fraction": jnp.mean(jnp.abs(ratio - 1.0) > cfg.clip_epsilon),
        "approx_kl": jnp.mean(old_log_probs - new_log_probs),
        "explained_variance": 1.0 - jnp.var(returns - values) / (var_returns + EPS_STABILITY),
        "ratio_mean": jnp.mean(ratio),
        "ratio_std": jnp.std(ratio),
        # `ratio` IS the joint ratio, so these are aliases; joint_* names the
        # joint quantity unambiguously for cross-run comparison.
        "joint_ratio_mean": jnp.mean(ratio),
        "joint_ratio_std": jnp.std(ratio),
        "joint_clip_fraction": jnp.mean(
            (jnp.abs(ratio - 1.0) > cfg.clip_epsilon).astype(jnp.float32)),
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
    ``advantage`` (B,); ``returns`` (B,); ``mask`` (B, K, L) bool. The buffer
    also supplies ``value`` and ``old_per_head_log_prob``; the loss reads neither.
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
    K = new_per_head_log_probs.shape[-1]

    loss, metrics = _ppo_core_loss(
        new_log_probs, entropy_joint, values, old_log_probs, advantages, returns, cfg,
        entropy_scale=ent_scale,
    )
    metrics["loss"] = loss
    # Joint mode: the same sample is clipped on every head, so the per-head
    # clip fraction is the joint one replicated K times (diagnostic parity).
    joint_ratio = jnp.exp(new_log_probs - old_log_probs)
    joint_clipped = jnp.abs(joint_ratio - 1.0) > cfg.clip_epsilon
    clip_per_head = jnp.broadcast_to(jnp.mean(joint_clipped.astype(jnp.float32))[None], (K,))
    per_head_ratio = jnp.exp(new_per_head_log_probs - (old_log_probs[:, None] / K))
    metrics["per_head_ratio_mean"] = jnp.mean(per_head_ratio)
    metrics["per_head_ratio_std"] = jnp.std(per_head_ratio)
    metrics["per_head_ratio_max"] = jnp.max(per_head_ratio)

    entropy_per_head_vec = jnp.mean(per_head_entropy, axis=0)  # (K,)
    metrics["entropy_per_head"] = entropy_per_head_vec
    metrics["entropy_per_head_min"] = jnp.min(entropy_per_head_vec)
    metrics["entropy_per_head_max"] = jnp.max(entropy_per_head_vec)
    metrics["entropy_per_head_mean"] = jnp.mean(entropy_per_head_vec)
    metrics["entropy_joint"] = jnp.mean(entropy_joint)
    metrics["clip_per_head"] = clip_per_head
    metrics["clip_per_head_mean"] = jnp.mean(clip_per_head)
    metrics["clip_per_head_max"] = jnp.max(clip_per_head)
    metrics["n_actuators"] = jnp.float32(K)
    return loss, metrics


def make_ppo_update_step(
    *,
    ppo_cfg: PPOConfig,
    apply_fn: Callable[[Any, jnp.ndarray, bool], Any],
    optimizer: optax.GradientTransformation,
    loss_fn: Callable = ppo_loss_md,
) -> Callable:
    """Build ``update_step(params, opt_state, batch, rng) -> (params, opt_state, rng, metrics)``.

    Wrap the result in ``jax.jit``. Gradients are clipped by global norm before
    the optimizer (in addition to any clipping the optimizer chain performs).
    """

    def update_step(params, opt_state, batch, rng_key, coef_scales=None):
        def compute_loss(p):
            return loss_fn(p, batch, ppo_cfg, apply_fn=apply_fn, coef_scales=coef_scales)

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
