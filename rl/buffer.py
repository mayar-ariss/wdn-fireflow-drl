"""On-policy rollout storage and Generalized Advantage Estimation for PPO.

Shapes (T = rollout_steps, N = n_envs, K = n_actuators, L = max_levels)::

    obs                (T, N, obs_dim) float32
    actions            (T, N, K)       int32
    rewards / dones    (T, N)          float32
    values / log_probs (T, N)          float32   -- log_probs is the JOINT log-prob
    per_head_log_probs (T, N, K)       float32   -- not read by the loss; kept for a
                                                    true per-head ratio diagnostic
    masks              (T, N, K, L)    bool
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """GAE (Schulman et al. 2016) over a ``(T, N)`` rollout.

    ``done[t] = 1`` means the transition at step ``t`` ended an episode: the
    bootstrap value for that step is zero and the advantage trace resets.
    ``last_value`` (N,) is the critic's estimate for the state AFTER the last
    step (one extra forward pass). Returns ``(advantages, returns)`` with
    ``returns = advantages + values`` (TD(lambda) returns).
    """
    T, n_envs = rewards.shape
    advantages = np.zeros((T, n_envs), dtype=np.float32)
    last_gae_lam = np.zeros(n_envs, dtype=np.float32)
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
        advantages[t] = last_gae_lam
    return advantages, advantages + values


@dataclass
class PPOBatchMD:
    """A flattened minibatch (batch dimension first)."""

    obs: np.ndarray  # (batch, obs_dim)
    action: np.ndarray  # (batch, K) int32
    old_log_prob: np.ndarray  # (batch,) joint log prob
    advantage: np.ndarray  # (batch,)
    returns: np.ndarray  # (batch,)
    value: np.ndarray  # (batch,)
    mask: np.ndarray  # (batch, K, L) bool
    old_per_head_log_prob: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))

    def __len__(self) -> int:
        return self.obs.shape[0]


def ppo_batch_md_to_jax(batch: PPOBatchMD) -> Dict[str, Any]:
    """Batch -> dict of JAX arrays (``action`` int32, ``mask`` bool, rest float32)."""
    import jax.numpy as jnp

    out: Dict[str, Any] = {}
    for name, value in vars(batch).items():
        if name == "mask":
            out[name] = jnp.asarray(value, dtype=bool)
        elif name == "action":
            out[name] = jnp.asarray(value, dtype=jnp.int32)
        else:
            out[name] = jnp.asarray(value, dtype=jnp.float32)
    return out


class RolloutBufferMD:
    """Fixed-size trajectory storage for one PPO rollout (``rollout_steps`` x ``n_envs``)."""

    def __init__(self, rollout_steps: int, n_envs: int, obs_dim: int, n_actuators: int, max_levels: int):
        self.rollout_steps = rollout_steps
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.n_actuators = n_actuators
        self.max_levels = max_levels

        self.obs = np.zeros((rollout_steps, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((rollout_steps, n_envs, n_actuators), dtype=np.int32)
        self.rewards = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.per_head_log_probs = np.zeros((rollout_steps, n_envs, n_actuators), dtype=np.float32)
        self.masks = np.zeros((rollout_steps, n_envs, n_actuators, max_levels), dtype=bool)

        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None
        self.ptr = 0
        self._full = False

    # ------------------------------------------------------------ lifecycle
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
        mask: np.ndarray,
        per_head_log_prob: np.ndarray | None = None,
    ) -> None:
        """Store one transition per env (all arguments have leading dim ``n_envs``)."""
        if self._full:
            raise RuntimeError("Rollout buffer is full. Call reset() before adding.")
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.masks[self.ptr] = mask
        if per_head_log_prob is not None:
            self.per_head_log_probs[self.ptr] = per_head_log_prob
        self.ptr += 1
        if self.ptr >= self.rollout_steps:
            self._full = True

    def is_full(self) -> bool:
        return self._full

    def compute_returns_and_advantages(self, last_value: np.ndarray, gamma: float, gae_lambda: float) -> None:
        if not self._full:
            raise RuntimeError(
                f"Buffer not full ({self.ptr}/{self.rollout_steps}). Cannot compute GAE until rollout is complete."
            )
        self.advantages, self.returns = compute_gae(
            rewards=self.rewards, values=self.values, dones=self.dones,
            last_value=last_value, gamma=gamma, gae_lambda=gae_lambda,
        )

    def reset(self) -> None:
        """Rewind for the next rollout (arrays are overwritten, not zeroed)."""
        self.ptr = 0
        self._full = False
        self.advantages = None
        self.returns = None

    # ------------------------------------------------------------ sampling
    def get_minibatch_indices(self, rng: np.random.Generator, minibatch_size: int) -> np.ndarray:
        """Shuffled indices into the flattened buffer, ``(num_minibatches, minibatch_size)``."""
        batch_size = self.rollout_steps * self.n_envs
        indices = rng.permutation(batch_size)
        num_minibatches = batch_size // minibatch_size
        return indices[: num_minibatches * minibatch_size].reshape(num_minibatches, minibatch_size)

    def get_batch(self, indices: np.ndarray) -> PPOBatchMD:
        """Flatten ``(T, N, ...) -> (T*N, ...)`` and gather ``indices``."""
        if self.advantages is None or self.returns is None:
            raise RuntimeError("Must call compute_returns_and_advantages() before get_batch().")
        return PPOBatchMD(
            obs=self.obs.reshape(-1, self.obs_dim)[indices],
            action=self.actions.reshape(-1, self.n_actuators)[indices],
            old_log_prob=self.log_probs.reshape(-1)[indices],
            advantage=self.advantages.reshape(-1)[indices],
            returns=self.returns.reshape(-1)[indices],
            value=self.values.reshape(-1)[indices],
            mask=self.masks.reshape(-1, self.n_actuators, self.max_levels)[indices],
            old_per_head_log_prob=self.per_head_log_probs.reshape(-1, self.n_actuators)[indices],
        )

    def get_all_data_flat(self) -> PPOBatchMD:
        return self.get_batch(np.arange(self.rollout_steps * self.n_envs))

    def __len__(self) -> int:
        return self.ptr * self.n_envs


# =============================================================================
# Continuous (Box) track
# =============================================================================


@dataclass
class PPOBatchCont:
    """A flattened continuous minibatch (batch dimension first)."""

    obs: np.ndarray  # (batch, obs_dim)
    action: np.ndarray  # (batch, K) float32
    old_log_prob: np.ndarray  # (batch,) joint log prob
    advantage: np.ndarray  # (batch,)
    returns: np.ndarray  # (batch,)
    value: np.ndarray  # (batch,)

    def __len__(self) -> int:
        return self.obs.shape[0]


def ppo_batch_cont_to_jax(batch: PPOBatchCont) -> Dict[str, Any]:
    """Batch -> dict of float32 JAX arrays (continuous actions carry no mask)."""
    import jax.numpy as jnp

    return {name: jnp.asarray(value, dtype=jnp.float32) for name, value in vars(batch).items()}


class RolloutBufferCont(RolloutBufferMD):
    """Fixed-size trajectory storage for one continuous PPO rollout.

    Inherits the bookkeeping of :class:`RolloutBufferMD` — same
    :func:`compute_gae`, same minibatch indexing — with ``actions`` float32 and
    no action mask (the rate limit is applied by the environment, so there is
    nothing to mask).
    """

    def __init__(self, rollout_steps: int, n_envs: int, obs_dim: int, n_actions: int):
        # no super().__init__(): it would allocate the MD-only masks and per-head arrays
        self.rollout_steps = rollout_steps
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.obs = np.zeros((rollout_steps, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((rollout_steps, n_envs, n_actions), dtype=np.float32)
        self.rewards = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((rollout_steps, n_envs), dtype=np.float32)

        self.advantages: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None
        self.ptr = 0
        self._full = False

    def add(self, obs, action, reward, done, value, log_prob) -> None:
        if self._full:
            raise RuntimeError("Rollout buffer is full. Call reset() before adding.")
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.ptr += 1
        if self.ptr >= self.rollout_steps:
            self._full = True

    def get_batch(self, indices: np.ndarray) -> PPOBatchCont:
        if self.advantages is None or self.returns is None:
            raise RuntimeError("Must call compute_returns_and_advantages() before get_batch().")
        return PPOBatchCont(
            obs=self.obs.reshape(-1, self.obs_dim)[indices],
            action=self.actions.reshape(-1, self.n_actions)[indices],
            old_log_prob=self.log_probs.reshape(-1)[indices],
            advantage=self.advantages.reshape(-1)[indices],
            returns=self.returns.reshape(-1)[indices],
            value=self.values.reshape(-1)[indices],
        )

    @property
    def total_transitions(self) -> int:
        return self.rollout_steps * self.n_envs
