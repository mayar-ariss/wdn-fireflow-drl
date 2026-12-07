"""Tests for multi-discrete actor-critic network."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rl.networks import MLPTrunk
from rl.networks import (
    ActorCriticMD,
    collect_action_md,
    eval_action_md,
    recompute_log_prob_and_entropy_md,
)

# Small test dimensions for fast tests
SMALL_OBS_DIM = 20
SMALL_K = 4  # n_actuators
SMALL_L = 6  # max_levels
BATCH = 8

# Larger dimensions
REAL_OBS_DIM = 846
REAL_K = 16
REAL_L = 16


def _make_network(n_actuators: int = SMALL_K, max_levels: int = SMALL_L):
    trunk = MLPTrunk(hidden_sizes=[32, 32])
    return ActorCriticMD(
        encoder_fn=trunk,
        n_actuators=n_actuators,
        max_levels=max_levels,
    )


def _make_mask(batch: int, n_actuators: int, max_levels: int, nvec=None):
    """Create a valid mask. If nvec given, mask padding."""
    mask = np.ones((batch, n_actuators, max_levels), dtype=bool)
    if nvec is not None:
        for k in range(n_actuators):
            mask[:, k, nvec[k] :] = False
    return mask


class TestOutputShapes:
    def test_real_dimensions(self):
        """Test at larger dimensions (16 actuators, 16 levels)."""
        net = _make_network(n_actuators=REAL_K, max_levels=REAL_L)
        rng = jax.random.PRNGKey(0)
        obs = jnp.zeros((BATCH, REAL_OBS_DIM))
        params = net.init(rng, obs)
        output = net.apply(params, obs)
        assert output.logits.shape == (BATCH, REAL_K, REAL_L)
        assert output.value.shape == (BATCH, 1)


class TestCollectAction:
    def test_shapes(self):
        net = _make_network()
        rng = jax.random.PRNGKey(0)
        obs = jnp.zeros((BATCH, SMALL_OBS_DIM))
        params = net.init(rng, obs)
        output = net.apply(params, obs)
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)

        action, log_prob, per_head_log_prob = collect_action_md(
            jax.random.PRNGKey(1), output.logits, mask
        )
        assert action.shape == (BATCH, SMALL_K)
        assert action.dtype == jnp.int32
        assert log_prob.shape == (BATCH,)
        assert log_prob.dtype == jnp.float32
        assert per_head_log_prob.shape == (BATCH, SMALL_K)
        assert per_head_log_prob.dtype == jnp.float32

    def test_log_prob_decomposition(self):
        """Joint log_prob should equal sum of per-head log_probs."""
        net = _make_network()
        rng = jax.random.PRNGKey(0)
        obs = jnp.zeros((BATCH, SMALL_OBS_DIM))
        params = net.init(rng, obs)
        output = net.apply(params, obs)
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)

        action, joint_log_prob, per_head_log_prob = collect_action_md(
            jax.random.PRNGKey(1), output.logits, mask
        )

        # Manually compute per-head log probs
        log_probs_all = jax.nn.log_softmax(output.logits, axis=-1)
        per_head = jnp.take_along_axis(
            log_probs_all, action[:, :, None], axis=2
        ).squeeze(2)
        manual_joint = jnp.sum(per_head, axis=-1)

        np.testing.assert_allclose(
            np.asarray(joint_log_prob), np.asarray(manual_joint), atol=1e-5
        )
        # Per-head log probs returned by collect_action_md should match the
        # manual recomputation slot-for-slot (within float32 tolerance).
        np.testing.assert_allclose(
            np.asarray(per_head_log_prob), np.asarray(per_head), atol=1e-5
        )


class TestEvalAction:
    def test_shapes(self):
        logits = jnp.ones((BATCH, SMALL_K, SMALL_L))
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)
        action = eval_action_md(logits, mask)
        assert action.shape == (BATCH, SMALL_K)
        assert action.dtype == jnp.int32

    def test_determinism(self):
        """Same logits + mask -> same actions."""
        logits = jax.random.normal(jax.random.PRNGKey(0), (BATCH, SMALL_K, SMALL_L))
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)
        a1 = eval_action_md(logits, mask)
        a2 = eval_action_md(logits, mask)
        np.testing.assert_array_equal(np.asarray(a1), np.asarray(a2))


class TestEntropy:
    def test_non_negative(self):
        logits = jax.random.normal(jax.random.PRNGKey(0), (BATCH, SMALL_K, SMALL_L))
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)
        actions = jnp.zeros((BATCH, SMALL_K), dtype=jnp.int32)
        _, entropy, _, _ = recompute_log_prob_and_entropy_md(logits, mask, actions)
        assert jnp.all(entropy >= 0)

    def test_entropy_upper_bound(self):
        """Entropy should not exceed sum of log(n_valid_k)."""
        logits = jax.random.normal(jax.random.PRNGKey(0), (BATCH, SMALL_K, SMALL_L))
        nvec = [3, 4, 2, 6]
        mask = jnp.array(_make_mask(BATCH, SMALL_K, SMALL_L, nvec))
        actions = jnp.zeros((BATCH, SMALL_K), dtype=jnp.int32)

        _, entropy, _, _ = recompute_log_prob_and_entropy_md(logits, mask, actions)

        max_h = sum(np.log(n) for n in nvec)
        assert jnp.all(entropy <= max_h + 1e-4)


class TestJIT:
    def test_jit_forward(self):
        net = _make_network()
        rng = jax.random.PRNGKey(0)
        obs = jnp.zeros((BATCH, SMALL_OBS_DIM))
        params = net.init(rng, obs)

        jit_apply = jax.jit(lambda p, o: net.apply(p, o))
        output = jit_apply(params, obs)
        assert output.logits.shape == (BATCH, SMALL_K, SMALL_L)
        assert output.value.shape == (BATCH, 1)

    def test_jit_collect_action(self):
        logits = jnp.ones((BATCH, SMALL_K, SMALL_L))
        mask = jnp.ones((BATCH, SMALL_K, SMALL_L), dtype=bool)
        jit_collect = jax.jit(collect_action_md)
        action, log_prob, per_head_log_prob = jit_collect(
            jax.random.PRNGKey(0), logits, mask
        )
        assert action.shape == (BATCH, SMALL_K)
        assert log_prob.shape == (BATCH,)
        assert per_head_log_prob.shape == (BATCH, SMALL_K)

