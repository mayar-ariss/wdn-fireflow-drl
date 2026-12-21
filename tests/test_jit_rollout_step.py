"""The fused, jitted rollout step.

``make_rollout_step_md`` fuses the rollout loop's per-step forward+sample into a
single ``jax.jit``. These tests pin the three properties the trainer relies on:

* the RNG stream matches the eager one -- the split inside the jit keeps the
  caller's ``rng, action_rng = split(rng)`` order, and threefry is integer
  arithmetic, so the key is bit-identical;
* the function compiles ONCE for a whole run -- shapes are static and only
  param VALUES change, so a per-step recompile (which would be catastrophic)
  cannot happen;
* the outputs carry the shapes/dtypes the rollout buffer expects.

Deliberately NOT asserted: bitwise equality of the float outputs against the
eager path. XLA may contract the multiply-add in an actor/critic HEAD Dense
layer, moving an output by ~1 ULP -- an accepted reproducibility break.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rl.networks import ActorCriticMD, MLPTrunk, make_rollout_step_md

OBS_DIM = 20
K = 4          # n_actuators / action dims
L = 6          # max_levels
B = 8          # num_envs
OBS = jax.random.normal(jax.random.PRNGKey(7), (B, OBS_DIM))


def _md():
    net = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[32, 32]), n_actuators=K, max_levels=L,
                        action_nvec=(L,) * K)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, OBS_DIM)))

    def apply_fn(p, obs, train):
        return net.apply(p, obs, train=train)

    return net, params, apply_fn


class TestRolloutStepMD:
    def test_shapes_and_dtypes(self):
        _net, params, apply_fn = _md()
        step = make_rollout_step_md(apply_fn)
        mask = jnp.ones((B, K, L), dtype=bool)

        action, log_prob, per_head, value, logits, rng2 = step(params, OBS, mask, jax.random.PRNGKey(3))

        assert action.shape == (B, K) and action.dtype == jnp.int32
        assert log_prob.shape == (B,)
        assert per_head.shape == (B, K)
        assert value.shape == (B,)          # squeeze(-1) applied inside the jit
        assert logits.shape == (B, K, L)
        assert rng2.shape == jax.random.PRNGKey(0).shape

    def test_rng_stream_is_unchanged(self):
        """The threaded-out key must equal the eager ``split(rng)[0]`` exactly."""
        _net, params, apply_fn = _md()
        step = make_rollout_step_md(apply_fn)
        mask = jnp.ones((B, K, L), dtype=bool)

        rng = jax.random.PRNGKey(11)
        for _ in range(8):  # a stream, not a single draw
            expected, _action_rng = jax.random.split(rng)
            *_unused, rng = step(params, OBS, mask, rng)
            assert np.array_equal(
                np.asarray(jax.random.key_data(rng)),
                np.asarray(jax.random.key_data(expected)),
            )

    def test_actions_respect_the_mask(self):
        """A level masked off must never be sampled."""
        _net, params, apply_fn = _md()
        step = make_rollout_step_md(apply_fn)
        mask = np.zeros((B, K, L), dtype=bool)
        mask[:, :, :2] = True  # only levels 0 and 1 are legal

        rng = jax.random.PRNGKey(5)
        for _ in range(20):
            action, _lp, _ph, _v, _lg, rng = step(params, OBS, jnp.asarray(mask), rng)
            assert np.asarray(action).max() <= 1

    def test_compiles_once_across_a_run(self):
        """Param VALUES change every PPO update; the pytree structure does not."""
        _net, params, apply_fn = _md()
        step = make_rollout_step_md(apply_fn)
        mask = jnp.ones((B, K, L), dtype=bool)

        rng = jax.random.PRNGKey(1)
        for i in range(25):
            p = jax.tree_util.tree_map(lambda x: x * (1.0 + 1e-6 * i), params)
            *_unused, rng = step(p, OBS, mask, rng)
        assert step._cache_size() == 1
