"""Tests for multi-discrete rollout buffer."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from rl.buffer import (
    PPOBatchMD,
    RolloutBufferMD,
    ppo_batch_md_to_jax,
)

T = 4  # rollout_steps
N = 2  # n_envs
OBS_DIM = 10
K = 4  # n_actuators
L = 6  # max_levels


def _fill_buffer(buf: RolloutBufferMD) -> None:
    """Fill buffer with synthetic data."""
    rng = np.random.default_rng(42)
    for t in range(buf.rollout_steps):
        buf.add(
            obs=rng.standard_normal((N, OBS_DIM)).astype(np.float32),
            action=rng.integers(0, L, size=(N, K)).astype(np.int32),
            reward=rng.standard_normal(N).astype(np.float32),
            done=np.zeros(N, dtype=np.float32),
            value=rng.standard_normal(N).astype(np.float32),
            log_prob=rng.standard_normal(N).astype(np.float32),
            mask=rng.choice([True, False], size=(N, K, L)),
            per_head_log_prob=rng.standard_normal((N, K)).astype(np.float32),
        )


def test_fill_flatten_minibatch_and_jax_conversion():
    buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
    _fill_buffer(buf)
    assert buf.is_full()
    buf.compute_returns_and_advantages(np.zeros(N, dtype=np.float32), gamma=0.99, gae_lambda=0.95)

    batch = buf.get_all_data_flat()
    assert isinstance(batch, PPOBatchMD)
    assert len(batch) == T * N
    assert batch.action.shape == (T * N, K) and batch.action.dtype == np.int32
    assert batch.mask.shape == (T * N, K, L)
    assert batch.old_log_prob.shape == batch.advantage.shape == (T * N,)  # joint, not per head
    assert batch.old_per_head_log_prob.shape == (T * N, K)

    mb_size = 2
    for indices in buf.get_minibatch_indices(np.random.default_rng(0), mb_size):
        mb = buf.get_batch(indices)
        assert mb.action.shape == (mb_size, K)
        assert mb.mask.shape == (mb_size, K, L)
        assert mb.old_log_prob.shape == (mb_size,)

    # the conversion's only job: integer actions, boolean masks, float32 for the rest
    jax_batch = ppo_batch_md_to_jax(batch)
    assert jax_batch["action"].dtype == jnp.int32
    assert jax_batch["mask"].dtype == jnp.bool_
    for name in ("obs", "old_log_prob", "old_per_head_log_prob", "advantage", "returns", "value"):
        assert jax_batch[name].dtype == jnp.float32, name


class TestBufferLifecycle:
    def test_reset_clears_state(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        assert buf.is_full()

        buf.reset()
        assert not buf.is_full()
        assert buf.ptr == 0
        assert buf.advantages is None

    def test_overflow_raises(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        with pytest.raises(RuntimeError, match="full"):
            buf.add(
                obs=np.zeros((N, OBS_DIM)),
                action=np.zeros((N, K), dtype=np.int32),
                reward=np.zeros(N),
                done=np.zeros(N),
                value=np.zeros(N),
                log_prob=np.zeros(N),
                mask=np.ones((N, K, L), dtype=bool),
                per_head_log_prob=np.zeros((N, K), dtype=np.float32),
            )


def test_ppo_epochs_compile_the_update_once():
    """Every minibatch has one shape and dtype set, so the jitted update compiles
    once per run. A ragged last minibatch would recompile it, and a run takes
    thousands of updates."""
    import jax
    import optax

    from rl.networks import ActorCriticMD, MLPTrunk
    from rl.ppo import PPOConfig, make_ppo_update_step
    from scripts.train_common import ppo_epochs

    net = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[16]), n_actuators=K, max_levels=L, action_nvec=(L,) * K)
    params = jax.jit(net.init)(jax.random.PRNGKey(0), jnp.zeros((1, OBS_DIM)))  # eager init: 2.5 s
    cfg = PPOConfig(n_epochs=2, minibatch_size=3)  # 8 rows: 2 minibatches of 3, 2 rows left over
    opt = optax.adam(1e-3)
    step = jax.jit(make_ppo_update_step(
        ppo_cfg=cfg, apply_fn=lambda p, o, train: net.apply(p, o, train=train), optimizer=opt))
    buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
    _fill_buffer(buf)
    buf.masks[:] = True
    buf.compute_returns_and_advantages(np.zeros(N, dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    *_, n_updates = ppo_epochs(params, jax.jit(opt.init)(params), jax.random.PRNGKey(1), buffer=buf, ppo_cfg=cfg,
                               update_step_jit=step)
    assert step._cache_size() == 1
    assert n_updates == 4


def test_a_minibatch_larger_than_the_rollout_is_refused():
    """It would leave zero minibatches: a finished run with untrained weights."""
    from rl.ppo import PPOConfig
    from scripts.train_common import build_optimizer

    cfg = {"collection": {"num_envs": 2}}
    build_optimizer(cfg, PPOConfig(rollout_steps=4, minibatch_size=8))
    with pytest.raises(ValueError, match="minibatch_size"):
        build_optimizer(cfg, PPOConfig(rollout_steps=4, minibatch_size=9))
