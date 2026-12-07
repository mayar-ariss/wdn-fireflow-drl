"""Gaussian actor-critic for the continuous (Box) action track.

Same trunk, same critic head, same parameter-tree conventions as
:mod:`rl.networks`; only the actor differs::

    obs -> trunk -> embedding -> LayerNorm -> actor hidden -> mean = tanh(Dense(K))
                                          \\-> critic head  -> value (B, 1)
    log_std: a state-INDEPENDENT parameter vector (K,), clipped to
             [LOG_STD_MIN, LOG_STD_MAX]

Three deliberate choices, each measured or reasoned against this benchmark:

* **``tanh`` on the mean, not on the sample.** The action is a slew-rate-limited
  POSITION in ``[-1, 1]`` referenced to the design (``wds.envs.continuous``);
  squashing the mean keeps the commanded position inside that range while
  leaving the Gaussian log-density exact (a tanh-squashed *sample*
  would need the log-det-Jacobian correction and makes the entropy term
  state-dependent for no benefit here). Samples are clipped to ``[-1, 1]`` by
  the environment; the log-prob is computed on the UNCLIPPED sample, which is
  the standard PPO-continuous convention.
* **Small-variance init on the mean layer** so an untrained policy commands
  ~zero offset from the design: the initial policy is the verified design
  posture plus exploration noise, not a random point in the action space. It
  starts from the known-good policy and needs no behaviour cloning to get there.
* **State-independent ``log_std``.** Standard for PPO continuous control and,
  more importantly here, it keeps exploration from collapsing scenario-wise:
  the failure mode to guard against is a policy that stops acting, and a
  state-dependent std learns to do exactly that on the quiet majority of steps.

Tensor shapes: ``obs (B, D)``, ``mean (B, K)``, ``log_std (K,)``,
``action (B, K)`` float32, ``value (B, 1)``.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn

from rl.networks import critic_head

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
    #: Variance scale of the mean layer's init. 0.001 puts the initial commanded
    #: position within ~0.03 of the design in action units, i.e. the untrained
    #: greedy policy IS the verified design rather than a small constant offset
    #: from it.
    mean_init_scale: float = 0.001
    #: FLOOR on the exploration scale. The most common PPO failure here is a
    #: policy that converges to HOLD and stops acting. With no entropy bonus a
    #: Gaussian can drive log_std to -inf and freeze; this clamp keeps at least
    #: ~15 % of a rate-limit step of noise per actuator, so the policy keeps
    #: sampling the neighbourhood of whatever it has settled on.
    min_log_std: float = -1.9
    #: Per-action constant added to the mean BEFORE the tanh-equivalent clip, in
    #: action units. This is the continuous track's warm start and it needs no
    #: behaviour-cloning pipeline: reference postures are constants in exactly
    #: these coordinates, so "initialise at the known-good policy" is one
    #: vector. ``None`` = zeros = initialise at the verified DESIGN, the right
    #: default when no static posture beats do-nothing.
    mean_init_bias: Tuple[float, ...] | None = None

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False) -> ActorCriticOutputCont:
        embedding = self.encoder_fn(obs, train=train)
        if self.use_embedding_norm:
            embedding = nn.LayerNorm(name="embedding_norm")(embedding)

        actor = embedding
        for i, size in enumerate(self.actor_hidden):
            actor = nn.Dense(size, name=f"actor_hidden_{i}")(actor)
            actor = nn.relu(actor)

        mean = nn.Dense(
            self.n_actions,
            kernel_init=nn.initializers.variance_scaling(
                self.mean_init_scale, "fan_in", "truncated_normal"),
            bias_init=nn.initializers.zeros,
            name="policy_mean",
        )(actor)
        if self.mean_init_bias is not None:
            bias = jnp.asarray(self.mean_init_bias, dtype=mean.dtype)
            # arctanh so that the POST-tanh mean starts at the requested value
            b = jnp.clip(bias, -0.999, 0.999)
            mean = mean + jnp.arctanh(b)
        mean = jnp.tanh(mean)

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


def gaussian_entropy(log_std: jnp.ndarray) -> jnp.ndarray:
    """Joint differential entropy of the diagonal Gaussian, a scalar."""
    return jnp.sum(log_std + 0.5 * (_LOG_2PI + 1.0))


def collect_action_cont(rng: jnp.ndarray, mean: jnp.ndarray, log_std: jnp.ndarray
                        ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample one action per env for rollout collection.

    Returns ``(action (B, K) float32, joint log-prob (B,), per-dim log-prob (B, K))``.
    The action is NOT clipped here — the stored action must be the one the
    log-prob was evaluated at; the environment clips to ``[-1, 1]`` itself.
    """
    std = jnp.exp(log_std)
    noise = jax.random.normal(rng, mean.shape)
    actions = mean + std * noise
    joint, per_dim = gaussian_log_prob(actions, mean, log_std)
    return actions.astype(jnp.float32), joint, per_dim


def make_rollout_step_cont(apply_fn) -> Any:
    """Return a **jitted** fused rollout step: RNG split + forward + sampling.

    The continuous twin of :func:`rl.networks.make_rollout_step_md`. Calling
    ``apply_fn`` and :func:`collect_action_cont` eagerly would dispatch the
    trunk's matmuls, the ``exp(log_std)`` and the Gaussian reparameterisation
    one primitive at a time per environment step.

    Takes ``(params, obs, rng)``, returns
    ``(action, log_prob, per_dim_log_prob, value, next_rng)``. The RNG is split
    inside the jit in the caller's order, so the key stream matches the eager
    path. As on the discrete track the action is NOT clipped here -- the
    stored action must be the one its log-prob was evaluated at, and the
    environment clips to ``[-1, 1]`` itself.

    REPRODUCIBILITY: this track, unlike the discrete one, does NOT bit-reproduce
    the eager path. The forward pass is bit-identical; the reparameterisation
    ``mean + exp(log_std) * noise`` is not -- eager rounds the product and the
    sum separately, the jit contracts them into one rounding, and the sampled
    action typically lands 1 ULP away. Accepted deliberately for the
    throughput, so a jitted run cannot be replayed step-for-step against an
    eager one.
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
