"""Action masking in the multi-discrete actor-critic.

1. Per-head entropy equals log(n_valid) under a uniform policy, so masked levels
   carry exactly zero probability mass.
2. Sampled and greedy actions are always valid; log-probs are finite and <= 0,
   and the sampled log-probs match the ones the PPO loss recomputes.
3. The per-type policy heads pad their unused levels with finfo.min.

Every helper call uses one array shape and is jitted: eagerly, each new shape
recompiles every primitive (~3 s a shape).
"""
import jax
import jax.numpy as jnp

from rl.networks import (
    ActorCriticMD,
    MLPTrunk,
    collect_action_md,
    eval_action_md,
    recompute_log_prob_and_entropy_md,
)

B, L = 64, 16
VALID = jnp.array([2, 5, 10, 16])  # valid levels per head; the last head has no padding
K = len(VALID)
MASK = jnp.broadcast_to(jnp.arange(L) < VALID[:, None], (B, K, L))

collect = jax.jit(collect_action_md)
recompute = jax.jit(recompute_log_prob_and_entropy_md)
greedy = jax.jit(eval_action_md)


def test_uniform_entropy_is_log_n_valid():
    _, joint_entropy, _, per_head_entropy = recompute(jnp.zeros((B, K, L)), MASK, jnp.zeros((B, K), jnp.int32))
    assert jnp.allclose(per_head_entropy, jnp.log(VALID)[None, :], atol=1e-5)
    assert jnp.allclose(joint_entropy, jnp.log(VALID).sum(), atol=1e-5)


def test_sampled_actions_are_valid():
    logits = jax.random.normal(jax.random.PRNGKey(0), (B, K, L))
    action, log_prob, per_head = collect(jax.random.PRNGKey(42), logits, MASK)
    assert action.shape == (B, K) and action.dtype == jnp.int32
    assert jnp.all(action < VALID[None, :])
    assert jnp.all(jnp.isfinite(log_prob)) and jnp.all(log_prob <= 0)
    assert jnp.allclose(per_head.sum(-1), log_prob, atol=1e-5)


def test_collect_matches_recompute():
    logits = jax.random.normal(jax.random.PRNGKey(1), (B, K, L))
    action, log_prob, per_head = collect(jax.random.PRNGKey(2), logits, MASK)
    lp, _, php, _ = recompute(logits, MASK, action)
    assert jnp.allclose(lp, log_prob, atol=1e-5)
    assert jnp.allclose(php, per_head, atol=1e-5)


def test_greedy_ignores_masked_high_logit():
    # 1.0 on each head's last valid level, 1000 on the last slot (masked unless the head has no padding)
    peak = jnp.where(jnp.arange(L) == VALID[:, None] - 1, 1.0, 0.0).at[:, -1].set(1000.0)
    action = greedy(jnp.broadcast_to(peak, (B, K, L)), MASK)
    assert action.shape == (B, K) and action.dtype == jnp.int32
    assert jnp.all(action == VALID[None, :] - 1)


def test_per_type_heads_pad_to_max_levels():
    nvec = (6, 6, 16, 16)
    ac = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[32]), n_actuators=4, max_levels=16, action_nvec=nvec,
                       actor_hidden=[32], critic_hidden=[32, 16])
    obs = jnp.zeros((2, 20))
    params = jax.jit(ac.init)(jax.random.PRNGKey(0), obs)
    out = jax.jit(ac.apply)(params, obs)
    assert out.logits.shape == (2, 4, 16)
    # padded slots of the 6-level heads carry finfo.min, never sampled
    assert jnp.all(out.logits[:, :2, 6:] == jnp.finfo(out.logits.dtype).min)
    assert "policy_logits_nv6" in params["params"] and "policy_logits_nv16" in params["params"]
