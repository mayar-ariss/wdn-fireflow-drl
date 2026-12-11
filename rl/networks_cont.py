"""Gaussian actor-critic for the continuous (Box) action track.

Same trunk, critic head and parameter-tree conventions as :mod:`rl.networks`;
only the actor differs::

    obs -> trunk -> embedding -> LayerNorm -> actor hidden -> mean = tanh(Dense(K))
                                          \\-> critic head  -> value (B, 1)
    log_std: a state-independent parameter vector (K,), clipped to
             [LOG_STD_MIN, LOG_STD_MAX]

* ``tanh`` on the mean, not the sample, keeps the Gaussian log-density exact
  (no log-det-Jacobian). The env clips samples to ``[-1, 1]``; the log-prob is
  taken on the unclipped sample.
* Small-variance init on the mean layer, so the untrained policy is the
  verified design posture plus exploration noise.
* With a GNN trunk the mean is per actuator: one shared layer reads each
  actuator's own features next to the context (see :func:`rl.networks.actor_features`).
* State-independent ``log_std``: a state-dependent std learns to stop acting
  on the quiet majority of steps.

Tensor shapes: ``obs (B, D)``, ``mean (B, K)``, ``log_std (K,)``,
``action (B, K)`` float32, ``value (B, 1)``.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn

from rl.networks import actor_features, critic_head

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0
_LOG_2PI = 1.8378770664093453


class ActorCriticOutputCont(NamedTuple):
    mean: jnp.ndarray      # (batch, K) in [-1, 1]
    log_std: jnp.ndarray   # (K,)
    value: jnp.ndarray     # (batch, 1)


class ActorCriticCont(nn.Module):
    """Gaussian actor + value critic over a ``(K,)`` Box action space."""

    encoder_fn: nn.Module
    n_actions: int
    actor_hidden: Sequence[int] = ()
    critic_hidden: Sequence[int] = ()
    critic_obs_compress_dim: int = 64
    use_embedding_norm: bool = True
    use_critic_skip: bool = True
    init_log_std: float = -1.2          # std ~ 0.30 of one rate-limit step
    #: Init variance of the mean layer: 0.001 keeps the untrained greedy policy
    #: within ~0.03 action units of the design.
    mean_init_scale: float = 0.001
    #: Floor on log_std (~15 % of a rate-limit step of noise): without it the std
    #: can collapse and the policy freezes on hold.
    min_log_std: float = -1.9
    local_hidden: int = 64  # width of the per-actuator layer (GNN trunks)

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False) -> ActorCriticOutputCont:
        embedding, local = self.encoder_fn(obs, train=train)
        if self.use_embedding_norm:
            embedding = nn.LayerNorm(name="embedding_norm")(embedding)

        actor, z = actor_features(embedding, local, self.actor_hidden, self.local_hidden)
        mean = nn.Dense(
            self.n_actions if z is None else 1,
            kernel_init=nn.initializers.variance_scaling(
                self.mean_init_scale, "fan_in", "truncated_normal"),
            bias_init=nn.initializers.zeros,
            name="policy_mean",
        )(actor if z is None else z)
        mean = jnp.tanh(mean if z is None else mean[..., 0])

        log_std = self.param(
            "policy_log_std",
            lambda key, shape: jnp.full(shape, self.init_log_std, dtype=jnp.float32),
            (self.n_actions,),
        )
        log_std = jnp.clip(log_std, max(LOG_STD_MIN, self.min_log_std), LOG_STD_MAX)

        value = critic_head(
            embedding, obs,
            critic_hidden=self.critic_hidden,
            critic_obs_compress_dim=self.critic_obs_compress_dim,
            use_critic_skip=self.use_critic_skip,
        )
        return ActorCriticOutputCont(mean=mean, log_std=log_std, value=value)


# =============================================================================
# Distribution helpers (diagonal Gaussian)
# =============================================================================

def gaussian_log_prob(actions: jnp.ndarray, mean: jnp.ndarray,
                      log_std: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``(joint log-prob (B,), per-dim log-prob (B, K))`` of ``actions``."""
    std = jnp.exp(log_std)
    z = (actions - mean) / std
    per_dim = -0.5 * (z ** 2 + 2.0 * log_std + _LOG_2PI)
    return jnp.sum(per_dim, axis=-1), per_dim


def collect_action_cont(rng: jnp.ndarray, mean: jnp.ndarray, log_std: jnp.ndarray
                        ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample one action per env for rollout collection.

    Returns ``(action (B, K) float32, joint log-prob (B,), per-dim log-prob (B, K))``.
    The action is not clipped here: the stored action must be the one the
    log-prob was evaluated at; the environment clips to ``[-1, 1]`` itself.
    """
    std = jnp.exp(log_std)
    noise = jax.random.normal(rng, mean.shape)
    actions = mean + std * noise
    joint, per_dim = gaussian_log_prob(actions, mean, log_std)
    return actions.astype(jnp.float32), joint, per_dim


def make_rollout_step_cont(apply_fn) -> Any:
    """Return a jitted fused rollout step: RNG split + forward + sampling.

    Continuous twin of :func:`rl.networks.make_rollout_step_md`. Takes
    ``(params, obs, rng)``, returns ``(action, log_prob, per_dim_log_prob,
    value, next_rng)``; the action is unclipped (see :func:`collect_action_cont`).
    Unlike the discrete track it is not bit-identical to the eager path: the jit
    fuses ``mean + exp(log_std) * noise`` into one rounding (~1 ULP).
    """
    @jax.jit
    def rollout_step_cont(params, obs, rng):
        rng, action_rng = jax.random.split(rng)
        output = apply_fn(params, obs, train=False)
        action, log_prob, per_dim = collect_action_cont(action_rng, output.mean, output.log_std)
        return action, log_prob, per_dim, output.value.squeeze(-1), rng

    return rollout_step_cont


def eval_action_cont(mean: jnp.ndarray) -> jnp.ndarray:
    """Greedy action: the distribution's mode (already inside ``[-1, 1]``)."""
    return mean.astype(jnp.float32)


def recompute_log_prob_and_entropy_cont(
    mean: jnp.ndarray, log_std: jnp.ndarray, actions: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(joint log-prob (B,), joint entropy (B,), per-dim log-prob (B, K),
    per-dim entropy (B, K))`` of stored actions under the current policy."""
    joint, per_dim = gaussian_log_prob(actions, mean, log_std)
    per_dim_entropy = jnp.broadcast_to(log_std + 0.5 * (_LOG_2PI + 1.0), mean.shape)
    joint_entropy = jnp.sum(per_dim_entropy, axis=-1)
    return joint, joint_entropy, per_dim, per_dim_entropy
