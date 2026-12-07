"""Tests for multi-discrete rollout buffer."""
from __future__ import annotations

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


def _fill_buffer(buf: RolloutBufferMD, with_per_head: bool = True) -> None:
    """Fill buffer with synthetic data."""
    rng = np.random.default_rng(42)
    for t in range(buf.rollout_steps):
        kwargs = dict(
            obs=rng.standard_normal((N, OBS_DIM)).astype(np.float32),
            action=rng.integers(0, L, size=(N, K)).astype(np.int32),
            reward=rng.standard_normal(N).astype(np.float32),
            done=np.zeros(N, dtype=np.float32),
            value=rng.standard_normal(N).astype(np.float32),
            log_prob=rng.standard_normal(N).astype(np.float32),
            mask=rng.choice([True, False], size=(N, K, L)),
        )
        if with_per_head:
            kwargs["per_head_log_prob"] = rng.standard_normal((N, K)).astype(
                np.float32
            )
        buf.add(**kwargs)


class TestStoreAndRetrieve:
    def test_fill_and_get_batch(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        assert buf.is_full()

        last_value = np.zeros(N, dtype=np.float32)
        buf.compute_returns_and_advantages(last_value, gamma=0.99, gae_lambda=0.95)

        batch = buf.get_all_data_flat()
        assert isinstance(batch, PPOBatchMD)
        assert len(batch) == T * N

    def test_action_shape(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        # (T*N, K)
        assert batch.action.shape == (T * N, K)
        assert batch.action.dtype == np.int32

    def test_mask_shape(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        # (T*N, K, L)
        assert batch.mask.shape == (T * N, K, L)

    def test_log_prob_shape(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        # (T*N,) - still scalar joint log prob
        assert batch.old_log_prob.shape == (T * N,)

    def test_advantage_shape(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        # (T*N,) - scalar rewards -> scalar advantages
        assert batch.advantage.shape == (T * N,)


class TestMinibatchSampling:
    def test_minibatch_preserves_actuator_dim(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)

        rng = np.random.default_rng(0)
        mb_size = 2
        mb_indices = buf.get_minibatch_indices(rng, mb_size)

        for indices in mb_indices:
            batch = buf.get_batch(indices)
            assert batch.action.shape == (mb_size, K)
            assert batch.mask.shape == (mb_size, K, L)
            assert batch.old_log_prob.shape == (mb_size,)


class TestJAXConversion:
    def test_ppo_batch_md_to_jax(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        jax_batch = ppo_batch_md_to_jax(batch)

        assert jax_batch["action"].shape == (T * N, K)
        assert jax_batch["mask"].shape == (T * N, K, L)
        assert jax_batch["old_log_prob"].shape == (T * N,)
        assert jax_batch["old_per_head_log_prob"].shape == (T * N, K)


class TestPerHeadLogProb:
    def test_per_head_storage_shape(self):
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf, with_per_head=True)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        assert batch.old_per_head_log_prob.shape == (T * N, K)
        assert batch.old_per_head_log_prob.dtype == np.float32

    def test_per_head_optional_default_zero(self):
        """When per_head_log_prob is omitted, storage stays zeros."""
        buf = RolloutBufferMD(T, N, OBS_DIM, K, L)
        _fill_buffer(buf, with_per_head=False)
        buf.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
        batch = buf.get_all_data_flat()
        assert batch.old_per_head_log_prob.shape == (T * N, K)
        assert np.all(batch.old_per_head_log_prob == 0.0)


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
