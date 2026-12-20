"""Invariants of the CONTINUOUS action track.

The properties that make the track worth having, each pinned so a refactor
cannot quietly undo it:

* ``a = 0`` is exactly hold, so an untrained policy sits on the verified design;
* the rate limit is a HARD bound on the action (no mask, nothing unreachable);
* the whole operating range is reachable, unlike the MD grid;
* the Gaussian log-prob / entropy algebra is correct.
"""
from __future__ import annotations

import numpy as np

# =============================================================================
# The Gaussian policy
# =============================================================================

def test_gaussian_log_prob_and_entropy_match_the_closed_form():
    import jax.numpy as jnp

    from rl.networks_cont import gaussian_log_prob, recompute_log_prob_and_entropy_cont

    rng = np.random.default_rng(0)
    mean = rng.normal(size=(4, 6)).astype(np.float32)
    log_std = rng.normal(size=(6,)).astype(np.float32) * 0.3 - 1.0
    a = rng.normal(size=(4, 6)).astype(np.float32)

    joint, per_dim = gaussian_log_prob(jnp.asarray(a), jnp.asarray(mean), jnp.asarray(log_std))
    std = np.exp(log_std)
    ref = -0.5 * (((a - mean) / std) ** 2) - np.log(std) - 0.5 * np.log(2 * np.pi)
    assert np.allclose(np.asarray(per_dim), ref, atol=1e-5)
    assert np.allclose(np.asarray(joint), ref.sum(-1), atol=1e-4)
    ref_ent = float(np.sum(log_std + 0.5 * (np.log(2 * np.pi) + 1.0)))
    _, ent, _, _ = recompute_log_prob_and_entropy_cont(
        jnp.asarray(mean), jnp.asarray(log_std), jnp.asarray(a))
    assert np.allclose(np.asarray(ent), ref_ent, atol=1e-5)


def test_untrained_policy_commands_approximately_hold():
    """The whole point of the position parameterisation: an untrained policy IS the
    verified design posture, with no behaviour cloning.

    The property that matters is not that the mean is tiny in absolute terms but
    that it is SMALL AGAINST THE EXPLORATION SCALE -- i.e. the initial policy is
    "hold, plus noise" rather than "a systematic command, plus noise". A biased
    mean would walk every actuator away from the design over a 288-step episode;
    a mean well inside one exploration sigma does not.
    """
    import jax
    import jax.numpy as jnp

    from rl.model_factory import build_actor_critic_cont

    net = build_actor_critic_cont({"type": "mlp", "trunk_hidden": [64, 64]}, n_actions=9)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 32)))
    out = net.apply(params, jnp.asarray(np.random.default_rng(1).normal(size=(256, 32)),
                                        dtype=jnp.float32), train=False)
    mean = np.asarray(out.mean)
    std = float(np.exp(np.asarray(out.log_std)[0]))
    assert float(np.abs(mean).mean()) < 0.5 * std, "the initial command must be small against the exploration scale"
    assert np.allclose(np.asarray(out.log_std), -1.2, atol=1e-5)


def test_log_std_floor_is_enforced():
    """Protection against the policy collapsing to hold."""
    import jax
    import jax.numpy as jnp

    from rl.model_factory import build_actor_critic_cont

    net = build_actor_critic_cont({"type": "mlp", "trunk_hidden": [32]}, n_actions=4,
                                  init_log_std=-9.0, min_log_std=-1.9)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 8)))
    out = net.apply(params, jnp.zeros((1, 8)), train=False)
    assert np.allclose(np.asarray(out.log_std), -1.9, atol=1e-6)


def test_ppo_loss_cont_runs_and_is_finite():
    import jax
    import jax.numpy as jnp

    from rl.model_factory import build_actor_critic_cont
    from rl.ppo import PPOConfig
    from rl.ppo_cont import ppo_loss_cont

    K, D, B = 5, 16, 32
    net = build_actor_critic_cont({"type": "mlp", "trunk_hidden": [32]}, n_actions=K)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, D)))
    rng = np.random.default_rng(3)
    batch = {
        "obs": jnp.asarray(rng.normal(size=(B, D)), dtype=jnp.float32),
        "action": jnp.asarray(rng.normal(size=(B, K)) * 0.3, dtype=jnp.float32),
        "old_log_prob": jnp.asarray(rng.normal(size=(B,)), dtype=jnp.float32),
        "advantage": jnp.asarray(rng.normal(size=(B,)), dtype=jnp.float32),
        "returns": jnp.asarray(rng.normal(size=(B,)), dtype=jnp.float32),
        "value": jnp.asarray(rng.normal(size=(B,)), dtype=jnp.float32),
    }
    # jitted, as the trainer's update step runs it (and ~10x faster than eager)
    loss, m = jax.jit(lambda p, b: ppo_loss_cont(
        p, b, PPOConfig(), apply_fn=lambda p, o, train: net.apply(p, o, train=train)))(params, batch)
    assert np.isfinite(float(loss))
    # the keys run_health.py and the metrics readers expect from BOTH tracks
    for key in ("clip_fraction", "approx_kl", "explained_variance", "entropy",
                "ratio_mean", "ratio_std",
                "policy_std_mean", "action_saturation"):
        assert key in m, key
        assert np.isfinite(float(m[key])), key


# =============================================================================
# The rollout buffer and the environment
# =============================================================================

def test_buffer_roundtrip_shapes():
    from rl.buffer import RolloutBufferCont

    T, N, D, K = 4, 3, 7, 5
    b = RolloutBufferCont(T, N, D, K)
    rng = np.random.default_rng(0)
    for _ in range(T):
        b.add(obs=rng.normal(size=(N, D)), action=rng.normal(size=(N, K)),
              reward=rng.normal(size=(N,)), done=np.zeros(N),
              value=rng.normal(size=(N,)), log_prob=rng.normal(size=(N,)))
    assert b.is_full()
    b.compute_returns_and_advantages(np.zeros(N), 0.99, 0.95)
    batch = b.get_all_data_flat()
    assert batch.obs.shape == (T * N, D)
    assert batch.action.shape == (T * N, K) and batch.action.dtype == np.float32
