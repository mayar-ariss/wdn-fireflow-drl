"""Action masking in the multi-discrete actor-critic.

1. Masked levels have exactly 0.0 probability.
2. Valid-level probabilities sum to 1.0 per head.
3. Per-head entropy equals log(n_valid) under a uniform policy; the joint
   entropy never exceeds sum_k log(n_valid_k).
4. Sampled and greedy actions are always valid; log-probs are finite and <= 0.
"""
import jax
import jax.numpy as jnp

from rl.networks import (
    ActorCriticMD,
    ActorCriticOutputMD,
    MLPTrunk,
    collect_action_md,
    eval_action_md,
    recompute_log_prob_and_entropy_md,
)


def _mask(batch, K, L, valid_per_head):
    mask = jnp.zeros((batch, K, L), dtype=bool)
    for k, n_valid in enumerate(valid_per_head):
        mask = mask.at[:, k, :n_valid].set(True)
    return mask


class TestMaskingBasic:
    def test_masked_levels_have_zero_probability(self):
        logits = jnp.ones((4, 3, 10)) * 0.5
        mask = _mask(4, 3, 10, [3, 3, 3])
        probs = jax.nn.softmax(jnp.where(mask, logits, jnp.finfo(logits.dtype).min), axis=-1)
        assert jnp.allclose(probs[:, :, 3:], 0.0, atol=1e-10)
        assert jnp.all(probs[:, :, :3] > 0)
        assert jnp.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)


class TestEntropy:
    def test_uniform_entropy_is_log_n_valid(self):
        K = 4
        valid = [2, 5, 10, 16]
        logits = jnp.zeros((2, K, 16))
        mask = _mask(2, K, 16, valid)
        actions = jnp.zeros((2, K), dtype=jnp.int32)
        _, joint_entropy, _, per_head_entropy = recompute_log_prob_and_entropy_md(logits, mask, actions)
        expected = jnp.array([jnp.log(n) for n in valid])
        assert jnp.allclose(per_head_entropy, expected[None, :], atol=1e-5)
        assert jnp.allclose(joint_entropy, expected.sum(), atol=1e-5)

    def test_deterministic_policy_has_zero_entropy(self):
        logits = jnp.zeros((2, 3, 10)).at[:, :, 0].set(100.0)
        mask = jnp.ones((2, 3, 10), dtype=bool)
        _, entropy, _, _ = recompute_log_prob_and_entropy_md(logits, mask, jnp.zeros((2, 3), dtype=jnp.int32))
        assert jnp.all(entropy < 0.01)

    def test_single_valid_level_has_zero_entropy(self):
        logits = jax.random.normal(jax.random.PRNGKey(0), (3, 2, 8))
        mask = _mask(3, 2, 8, [1, 1])
        _, entropy, _, _ = recompute_log_prob_and_entropy_md(logits, mask, jnp.zeros((3, 2), dtype=jnp.int32))
        assert jnp.allclose(entropy, 0.0, atol=1e-5)

    def test_entropy_upper_bound(self):
        nvec = [3, 4, 2, 6]
        logits = jax.random.normal(jax.random.PRNGKey(0), (8, 4, 6))
        _, entropy, _, _ = recompute_log_prob_and_entropy_md(
            logits, _mask(8, 4, 6, nvec), jnp.zeros((8, 4), dtype=jnp.int32))
        assert jnp.all(entropy <= jnp.log(jnp.array(nvec)).sum() + 1e-4)


class TestCollectAction:
    def test_sampled_actions_are_valid(self):
        K, L = 5, 16
        valid = [2, 3, 6, 10, 16]
        mask = _mask(100, K, L, valid)
        logits = jax.random.normal(jax.random.PRNGKey(0), (100, K, L))
        action, log_prob, per_head = collect_action_md(jax.random.PRNGKey(42), logits, mask)
        assert action.shape == (100, K) and action.dtype == jnp.int32
        for k, n_valid in enumerate(valid):
            assert jnp.all(action[:, k] < n_valid)
        assert jnp.all(jnp.isfinite(log_prob)) and jnp.all(log_prob <= 0)
        assert jnp.allclose(per_head.sum(-1), log_prob, atol=1e-5)

    def test_collect_matches_recompute(self):
        logits = jax.random.normal(jax.random.PRNGKey(1), (8, 3, 6))
        mask = _mask(8, 3, 6, [6, 4, 2])
        action, log_prob, per_head = collect_action_md(jax.random.PRNGKey(2), logits, mask)
        lp, _, php, _ = recompute_log_prob_and_entropy_md(logits, mask, action)
        assert jnp.allclose(lp, log_prob, atol=1e-5)
        assert jnp.allclose(php, per_head, atol=1e-5)


class TestEvalAction:
    def test_greedy_ignores_masked_high_logit(self):
        logits = jnp.zeros((4, 2, 10)).at[:, :, 0].set(1000.0).at[:, :, 5].set(1.0)
        mask = jnp.zeros((4, 2, 10), dtype=bool).at[:, :, 5].set(True)
        action = eval_action_md(logits, mask)
        assert action.shape == (4, 2) and action.dtype == jnp.int32
        assert jnp.all(action == 5)


class TestActorCriticMD:
    def test_output_shapes_and_type(self):
        K, L = 4, 7
        ac = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[64, 64]), n_actuators=K, max_levels=L)
        obs = jnp.zeros((8, 20))
        params = ac.init(jax.random.PRNGKey(0), obs)
        out = ac.apply(params, obs)
        assert isinstance(out, ActorCriticOutputMD)
        assert out.logits.shape == (8, K, L)
        assert out.value.shape == (8, 1)

    def test_per_type_heads_pad_to_max_levels(self):
        nvec = (6, 6, 16, 16)
        ac = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[32]), n_actuators=4, max_levels=16, action_nvec=nvec,
                           actor_hidden=[32], critic_hidden=[32, 16])
        obs = jnp.zeros((2, 20))
        params = ac.init(jax.random.PRNGKey(0), obs)
        out = ac.apply(params, obs)
        assert out.logits.shape == (2, 4, 16)
        # padded slots of the 6-level heads carry finfo.min, never sampled
        assert jnp.all(out.logits[:, :2, 6:] == jnp.finfo(out.logits.dtype).min)
        assert "policy_logits_nv6" in params["params"] and "policy_logits_nv16" in params["params"]
