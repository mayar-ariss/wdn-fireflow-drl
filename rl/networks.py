"""Actor-critic network for multi-discrete PPO.

Architecture::

    obs -> encoder trunk (MLPTrunk or rl.gnn.HEAGNNTrunk) -> embedding -> LayerNorm
              |                                                  |
              |                              +-------------------+-------------------+
              |                              |                                       |
              |                       actor head                               critic head
              |               logits (batch, K, L) per actuator                      |
              +-------------> obs_compress (64) ------------------------> concat -> value

Tensor shapes:
    obs:    (batch, obs_dim)
    logits: (batch, n_actuators, max_levels)   -- K factored categoricals padded to L
    value:  (batch, 1)
    action: (batch, n_actuators) int32
    mask:   (batch, n_actuators, max_levels) bool, True = level may be chosen

With a GNN trunk the actor head is per actuator: one shared layer reads each
actuator's own features (its end junctions, its setting and status) next to
the context, so an actuator's logits come from where it sits in the network.

Masked levels are forced to ``finfo.min`` before every softmax, so a masked
level has exactly zero probability both when sampling (:func:`collect_action_md`)
and when the PPO loss recomputes log-probs (:func:`recompute_log_prob_and_entropy_md`).
"""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn


class MLPTrunk(nn.Module):
    """MLP encoder: flat observation -> ``(embedding of size hidden_sizes[-1], None)``.

    The ``None`` is the per-actuator output a GNN trunk gives (see :mod:`rl.gnn`).
    """

    hidden_sizes: Sequence[int]

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False) -> Tuple[jnp.ndarray, None]:
        x = obs
        for size in self.hidden_sizes:
            x = nn.Dense(size)(x)
            x = nn.relu(x)
        return x, None


def actor_features(embedding, local, actor_hidden: Sequence[int], local_hidden: int):
    """The actor head's input. Called inside ``nn.compact`` like :func:`critic_head`.

    ``(context (B, H), None)`` without per-actuator features; with them
    ``(context, z (B, K, local_hidden))``, where one Dense shared by every
    actuator mixes the actuator's own features with the context.
    """
    actor = embedding
    for i, size in enumerate(actor_hidden):
        actor = nn.Dense(size, name=f"actor_hidden_{i}")(actor)
        actor = nn.relu(actor)
    if local is None:
        return actor, None
    ctx = jnp.broadcast_to(actor[:, None, :], (*local.shape[:2], actor.shape[-1]))
    z = nn.Dense(local_hidden, name="actuator_hidden")(jnp.concatenate([local, ctx], axis=-1))
    return actor, nn.relu(z)


def critic_head(
    embedding: jnp.ndarray,
    obs: jnp.ndarray,
    *,
    critic_hidden: Sequence[int] = (),
    critic_obs_compress_dim: int = 64,
    use_critic_skip: bool = True,
) -> jnp.ndarray:
    """Value head. Called inside ``nn.compact`` so its layers (``obs_compress``,
    ``value``) register in the caller's parameter tree -- this keeps existing
    checkpoints loadable."""
    if use_critic_skip:
        obs_summary = nn.Dense(critic_obs_compress_dim, name="obs_compress")(obs)
        obs_summary = nn.relu(obs_summary)
        critic_input = jnp.concatenate([embedding, obs_summary], axis=-1)
    else:
        critic_input = embedding

    critic = critic_input
    for i, size in enumerate(critic_hidden):
        critic = nn.Dense(size, name=f"critic_hidden_{i}")(critic)
        critic = nn.relu(critic)

    return nn.Dense(
        1,
        kernel_init=nn.initializers.variance_scaling(1.0, "fan_in", "truncated_normal"),
        bias_init=nn.initializers.zeros,
        name="value",
    )(critic)


class ActorCriticOutputMD(NamedTuple):
    logits: jnp.ndarray  # (batch, n_actuators, max_levels)
    value: jnp.ndarray  # (batch, 1)


class ActorCriticMD(nn.Module):
    """Actor-critic with one categorical head per actuator.

    When ``action_nvec`` is given, actuators are grouped by their level count
    and each group gets its own Dense layer (``policy_logits_nv<n>``), padded
    to ``max_levels`` with ``finfo.min``; with ``action_nvec=None`` a single
    ``Dense(K*L)`` (``policy_logits``) is used -- the flat parameter layout.
    """

    encoder_fn: nn.Module
    n_actuators: int
    max_levels: int
    action_nvec: Tuple[int, ...] | None = None
    actor_hidden: Sequence[int] = ()
    critic_hidden: Sequence[int] = ()
    critic_obs_compress_dim: int = 64
    use_embedding_norm: bool = True
    use_critic_skip: bool = True
    local_hidden: int = 64  # width of the per-actuator layer (GNN trunks)

    @nn.compact
    def __call__(self, obs: jnp.ndarray, *, train: bool = False) -> ActorCriticOutputMD:
        embedding, local = self.encoder_fn(obs, train=train)
        if self.use_embedding_norm:
            embedding = nn.LayerNorm(name="embedding_norm")(embedding)

        actor, z = actor_features(embedding, local, self.actor_hidden, self.local_hidden)

        # Small-variance init keeps the initial policy near-uniform while
        # leaving a healthy logit range for gradients (~[-0.9, 0.9]).
        logit_init = nn.initializers.variance_scaling(0.09, "fan_in", "truncated_normal")

        if self.action_nvec is not None:
            logit_slices = [None] * self.n_actuators
            groups: dict[int, list[int]] = {}
            for k, nv in enumerate(self.action_nvec):
                groups.setdefault(nv, []).append(k)
            for nv, indices in groups.items():
                if z is None:
                    raw = nn.Dense(len(indices) * nv, kernel_init=logit_init, bias_init=nn.initializers.zeros,
                                   name=f"policy_logits_nv{nv}")(actor)
                    raw = raw.reshape(raw.shape[0], len(indices), nv)
                else:  # shared by the actuators with this level count
                    raw = nn.Dense(nv, kernel_init=logit_init, bias_init=nn.initializers.zeros,
                                   name=f"policy_logits_nv{nv}")(z[:, jnp.asarray(indices)])
                if nv < self.max_levels:
                    raw = jnp.pad(
                        raw,
                        ((0, 0), (0, 0), (0, self.max_levels - nv)),
                        constant_values=jnp.finfo(raw.dtype).min,
                    )
                for local_idx, global_idx in enumerate(indices):
                    logit_slices[global_idx] = raw[:, local_idx, :]
            logits = jnp.stack(logit_slices, axis=1)
        elif z is not None:
            logits = nn.Dense(self.max_levels, kernel_init=logit_init, bias_init=nn.initializers.zeros,
                              name="policy_logits")(z)
        else:
            logits_flat = nn.Dense(
                self.n_actuators * self.max_levels,
                kernel_init=logit_init,
                bias_init=nn.initializers.zeros,
                name="policy_logits",
            )(actor)
            logits = logits_flat.reshape(logits_flat.shape[0], self.n_actuators, self.max_levels)

        value = critic_head(
            embedding,
            obs,
            critic_hidden=self.critic_hidden,
            critic_obs_compress_dim=self.critic_obs_compress_dim,
            use_critic_skip=self.use_critic_skip,
        )
        return ActorCriticOutputMD(logits=logits, value=value)


# =============================================================================
# Action selection
# =============================================================================


def collect_action_md(
    rng: jnp.ndarray, logits: jnp.ndarray, mask: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample one level per actuator for rollout collection.

    Returns ``(action (B, K) int32, joint log-prob (B,), per-head log-prob (B, K))``.
    """
    _, n_actuators, _ = logits.shape
    masked_logits = jnp.where(mask, logits, jnp.finfo(logits.dtype).min)
    log_probs_all = jax.nn.log_softmax(masked_logits, axis=-1)

    rngs = jax.random.split(rng, n_actuators)
    actions = jax.vmap(jax.random.categorical, in_axes=(0, 1), out_axes=0)(rngs, masked_logits).T

    per_head_log_probs = jnp.take_along_axis(log_probs_all, actions[:, :, None], axis=2).squeeze(2)
    return actions.astype(jnp.int32), jnp.sum(per_head_log_probs, axis=-1), per_head_log_probs


def make_rollout_step_md(apply_fn) -> Any:
    """Return a jitted fused rollout step: RNG split + forward + sampling.

    One XLA dispatch per env step instead of one per primitive. Takes
    ``(params, obs, mask, rng)``, returns ``(action, log_prob, per_head_log_prob,
    value, logits, next_rng)``. The RNG is split inside the jit as
    ``next_rng, action_rng = split(rng)``, so keys and sampled actions are
    bit-identical to the eager path (the continuous track is not; see
    :func:`rl.networks_cont.make_rollout_step_cont`).
    """
    @jax.jit
    def rollout_step_md(params, obs, mask, rng):
        rng, action_rng = jax.random.split(rng)
        output = apply_fn(params, obs, train=False)
        action, log_prob, per_head_log_prob = collect_action_md(action_rng, output.logits, mask)
        return action, log_prob, per_head_log_prob, output.value.squeeze(-1), output.logits, rng

    return rollout_step_md


def eval_action_md(logits: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """Greedy level per actuator (argmax over valid levels), ``(B, K)`` int32."""
    masked_logits = jnp.where(mask, logits, jnp.finfo(logits.dtype).min)
    return jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)


def recompute_log_prob_and_entropy_md(
    logits: jnp.ndarray, mask: jnp.ndarray, actions: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Log-probs and entropies of stored actions under the current policy.

    Returns ``(joint log-prob (B,), joint entropy (B,), per-head log-prob (B, K),
    per-head entropy (B, K))``; the joint quantities are sums over heads.
    """
    masked_logits = jnp.where(mask, logits, jnp.finfo(logits.dtype).min)
    probs = jax.nn.softmax(masked_logits, axis=-1)
    log_probs_all = jax.nn.log_softmax(masked_logits, axis=-1)

    per_head_log_probs = jnp.take_along_axis(log_probs_all, actions[:, :, None], axis=2).squeeze(2)
    per_head_entropy = -jnp.sum(probs * log_probs_all, axis=-1)
    return (
        jnp.sum(per_head_log_probs, axis=-1),
        jnp.sum(per_head_entropy, axis=-1),
        per_head_log_probs,
        per_head_entropy,
    )
