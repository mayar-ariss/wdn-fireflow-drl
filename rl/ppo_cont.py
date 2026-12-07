"""PPO loss for the continuous (Box) action track.

Reuses :class:`rl.ppo.PPOConfig` and :func:`rl.ppo._ppo_core_loss` verbatim, so
the clipped surrogate, the value loss, the advantage normalisation and every
metric key are IDENTICAL to the multi-discrete loss.
Only the distribution changes: a diagonal Gaussian in place of K categoricals.

Two notes:

* **The ratio is the JOINT one, always.** Per-head clipping removes the joint
  trust region (clipping each head bounds nothing about their product). The
  continuous track therefore has ONE ratio — ``exp(sum_k (new - old))`` — and
  ``build_ppo_config`` refuses ``per_head_clipping`` on both tracks.
* **Joint-ratio dispersion still grows with K**, for the same reason (a sum of
  K log-ratios). The lever that works on a Gaussian and has no categorical
  analogue is the policy's own scale: ``log_std`` is a learned parameter, so a
  too-large initial std inflates the ratio spread directly. ``ratio_std`` and
  ``joint_ratio_std`` are logged in the same keys as the MD track so
  ``scripts/analysis/run_health.py`` reads both tracks unchanged.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp

from rl.networks_cont import recompute_log_prob_and_entropy_cont
from rl.ppo import EPS_STABILITY, PPOConfig, _ppo_core_loss


def ppo_loss_cont(
    params: Any,
    batch: Dict[str, jnp.ndarray],
    cfg: PPOConfig,
    *,
    apply_fn: Callable[[Any, jnp.ndarray, bool], Any],
    bc_ref_params: Any = None,
    coef_scales: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """PPO loss on a batch of continuous transitions.

    ``batch`` keys: ``obs`` (B, D); ``action`` (B, K) float32; ``old_log_prob``
    (B,); ``advantage`` (B,); ``returns`` (B,). The buffer also supplies
    ``value`` (B,), which the loss does not read.
    ``coef_scales`` (2,) = ``[entropy_scale, bc_kl_scale]``, always ones, kept
    as a runtime input for the reason given in :func:`rl.ppo.ppo_loss_md`.
    """
    ent_scale = coef_scales[0] if coef_scales is not None else 1.0
    kl_scale = coef_scales[1] if coef_scales is not None else 1.0

    obs = batch["obs"]
    actions = batch["action"]
    old_log_probs = batch["old_log_prob"]

    out = apply_fn(params, obs, train=True)
    mean, log_std = out.mean, out.log_std
    values = out.value.squeeze(-1)

    new_log_probs, entropy_joint, per_dim_lp, per_dim_entropy = (
        recompute_log_prob_and_entropy_cont(mean, log_std, actions))
    K = mean.shape[-1]

    loss, metrics = _ppo_core_loss(
        new_log_probs, entropy_joint, values, old_log_probs,
        batch["advantage"], batch["returns"], cfg, entropy_scale=ent_scale)

    # Gaussian analogue of the MD anchor: KL(pi_ref || pi_new) between two
    # diagonal Gaussians, closed form, frozen reference, no gradient into it.
    bc_kl = jnp.zeros(())
    if bc_ref_params is not None and cfg.bc_kl_coef > 0.0:
        ref = jax.lax.stop_gradient(apply_fn(bc_ref_params, obs, train=False))
        r_mu, r_ls = ref.mean, ref.log_std
        bc_kl = jnp.mean(jnp.sum(
            log_std - r_ls
            + (jnp.exp(2.0 * r_ls) + (r_mu - mean) ** 2) / (2.0 * jnp.exp(2.0 * log_std))
            - 0.5, axis=-1))
        loss = loss + cfg.bc_kl_coef * kl_scale * bc_kl

    std = jnp.exp(log_std)
    metrics["loss"] = loss
    metrics["bc_kl"] = bc_kl
    # Same key names as the MD track so run_health.py and the metrics readers
    # need no branch. In the continuous track "per head" == "per action dim".
    per_dim_ratio = jnp.exp(per_dim_lp - (old_log_probs[:, None] / K))
    metrics["per_head_ratio_mean"] = jnp.mean(per_dim_ratio)
    metrics["per_head_ratio_std"] = jnp.std(per_dim_ratio)
    metrics["per_head_ratio_max"] = jnp.max(per_dim_ratio)
    metrics["entropy_per_head"] = jnp.mean(per_dim_entropy, axis=0)
    metrics["entropy_per_head_min"] = jnp.min(per_dim_entropy)
    metrics["entropy_per_head_max"] = jnp.max(per_dim_entropy)
    metrics["entropy_per_head_mean"] = jnp.mean(per_dim_entropy)
    metrics["entropy_joint"] = jnp.mean(entropy_joint)
    joint_clipped = (jnp.abs(jnp.exp(new_log_probs - old_log_probs) - 1.0)
                     > cfg.clip_epsilon).astype(jnp.float32)
    metrics["clip_per_head"] = jnp.broadcast_to(jnp.mean(joint_clipped)[None], (K,))
    metrics["clip_per_head_mean"] = jnp.mean(joint_clipped)
    metrics["clip_per_head_max"] = jnp.mean(joint_clipped)
    metrics["n_actuators"] = jnp.float32(K)
    # continuous-only diagnostics: the exploration scale and how hard the
    # policy is pushing against the rate limit
    metrics["policy_std_mean"] = jnp.mean(std)
    metrics["policy_std_min"] = jnp.min(std)
    metrics["policy_std_max"] = jnp.max(std)
    metrics["action_abs_mean"] = jnp.mean(jnp.abs(actions))
    metrics["action_saturation"] = jnp.mean((jnp.abs(actions) >= 1.0).astype(jnp.float32))
    metrics["mean_abs_mean"] = jnp.mean(jnp.abs(mean))
    return loss, metrics
