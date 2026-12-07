"""PPO for multi-discrete (factored) action spaces: config, loss, update step.

The policy loss uses the JOINT ratio ``exp(sum_k (new_logp_k - old_logp_k))``
and the standard clipped surrogate on that scalar per sample
(:func:`_ppo_core_loss`). Per-head ratio clipping, value clipping, mean-over-
heads entropy and a per-head entropy-floor hinge are not supported (per-head
clipping removes the joint trust region), and
``scripts.train_ppo.build_ppo_config`` refuses a config that selects one.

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
    """PPO hyperparameters (see ``build_ppo_config`` in ``scripts/train_ppo.py``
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

    # Early-stop the epoch loop when the update's approx_kl exceeds this
    # (None = off). Guardrail against destructive updates: under a constant lr
    # with no guard a run can diverge with approx_kl and clip fraction near 1.
    target_kl: float | None = None

    # VecNormalize-style running-return reward scaling. Returns are bimodal
    # (deaths vs survivals), so the batch mean return swings between updates
    # with the death draw alone, and PER-BATCH advantage normalisation rescales
    # against that moving target. A running (cross-batch) return std decouples
    # the scale from the current batch's mix. Applied to BUFFER rewards only;
    # logged episode returns stay raw.
    normalize_returns: bool = False

    #: KL(pi_ref || pi_new) anchor to the behaviour-cloned reference during
    #: fine-tuning; 0.0 = off. Stay near the expert unless the reward says otherwise.
    bc_kl_coef: float = 0.0

    # Add gamma * V(final_obs) to the reward of a TRUNCATED transition, so a
    # truncation is bootstrapped instead of being treated as terminal
    # (rl.buffer.compute_gae zeroes the bootstrap on every `done` row and the
    # trainers fold truncated into done).
    #
    # WHY IT IS A CONFIG KEY AND NOT THE DEFAULT: with an unbootstrapped
    # truncation the remaining steps score exactly 0. Under a reward bounded
    # ABOVE by 0 -- the demand-weighted hinge -- that weakly dominates every
    # surviving continuation, so a policy that can end the episode early (a
    # solver failure declared a truncation) is rewarded for doing so. Under the
    # income-shaped rewards the same omission is the ordinary time-limit bias
    # and turning it on changes their returns, so it stays off unless a config
    # asks for it.
    bootstrap_truncation: bool = False

    # Bound applied to the RETURN-NORMALISED reward before it enters the buffer
    # (the VecNormalize idiom), on LIVE transitions only -- see the trainers.
    # None disables it. Terminal rows are never clipped: the absorbing charge is
    # a one-shot lump, not a per-step reward, and clipping it destroys the
    # dying-never-beats-surviving ordering the env asserts.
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
    bc_ref_params: Any = None,
    coef_scales: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """PPO loss on a batch of multi-discrete transitions.

    ``coef_scales`` (2,) = [entropy_scale, bc_kl_scale], which the trainers
    always pass as ones. It is a RUNTIME input because a compile-time 1.0 lets
    XLA fold the coefficients and moves the last bits of every update.
    ``None`` = that folded Python 1.0.

    ``batch`` keys: ``obs`` (B, D); ``action`` (B, K) int32; ``old_log_prob`` (B,);
    ``advantage`` (B,); ``returns`` (B,); ``mask`` (B, K, L) bool. The buffer
    also supplies ``value`` and ``old_per_head_log_prob``; the loss reads neither.
    """
    ent_scale = coef_scales[0] if coef_scales is not None else 1.0
    kl_scale = coef_scales[1] if coef_scales is not None else 1.0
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
    bc_kl = jnp.zeros(())
    if bc_ref_params is not None and cfg.bc_kl_coef > 0.0:
        # BC anchor: KL(pi_ref || pi_new) per head over VALID
        # levels (mode-covering). Frozen ref, no gradient into it.
        ref_logits = jax.lax.stop_gradient(apply_fn(bc_ref_params, obs, train=False).logits)
        neg = jnp.finfo(logits.dtype).min
        ref_lp = jax.nn.log_softmax(jnp.where(mask, ref_logits, neg), axis=-1)
        new_lp = jax.nn.log_softmax(jnp.where(mask, logits, neg), axis=-1)
        bc_kl = jnp.mean(jnp.sum(jnp.where(mask, jnp.exp(ref_lp) * (ref_lp - new_lp), 0.0), axis=-1))
        loss = loss + cfg.bc_kl_coef * kl_scale * bc_kl
    metrics["bc_kl"] = bc_kl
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
    bc_ref_params: Any = None,
) -> Callable:
    """Build ``update_step(params, opt_state, batch, rng) -> (params, opt_state, rng, metrics)``.

    Wrap the result in ``jax.jit``. Gradients are clipped by global norm before
    the optimizer (in addition to any clipping the optimizer chain performs).
    """

    def update_step(params, opt_state, batch, rng_key, coef_scales=None):
        def compute_loss(p):
            return loss_fn(p, batch, ppo_cfg, apply_fn=apply_fn, bc_ref_params=bc_ref_params,
                           coef_scales=coef_scales)

        (loss, loss_metrics), grads = jax.value_and_grad(compute_loss, has_aux=True)(params)
        grad_norm = optax.global_norm(grads)
        if ppo_cfg.max_grad_norm is not None and ppo_cfg.max_grad_norm > 0:
            clip_coef = jnp.minimum(1.0, ppo_cfg.max_grad_norm / (grad_norm + 1e-6))
            grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)
            grad_norm_clipped = optax.global_norm(grads)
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
