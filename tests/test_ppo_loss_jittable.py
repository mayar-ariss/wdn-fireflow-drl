"""PPO loss: JIT compilation, gradient health and metric sanity (multi-discrete)."""
import jax
import jax.numpy as jnp

from rl.networks import ActorCriticMD, MLPTrunk
from rl.ppo import PPOConfig, _ppo_core_loss, ppo_loss_md

K, L = 4, 6


def make_test_network():
    return ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[32, 32]), n_actuators=K, max_levels=L)


def make_test_batch(batch_size: int, obs_dim: int, rng):
    keys = jax.random.split(rng, 7)
    action = jax.random.randint(keys[1], (batch_size, K), 0, L)
    per_head = -jax.random.uniform(keys[2], (batch_size, K), minval=0.1, maxval=1.0)
    return {
        "obs": jax.random.normal(keys[0], (batch_size, obs_dim)),
        "action": action,
        "old_log_prob": per_head.sum(-1),
        "old_per_head_log_prob": per_head,
        "advantage": jax.random.normal(keys[3], (batch_size,)),
        "returns": jax.random.uniform(keys[4], (batch_size,), minval=-10, maxval=100),
        "value": jax.random.uniform(keys[5], (batch_size,), minval=-10, maxval=100),
        # every level valid so random actions are always legal
        "mask": jnp.ones((batch_size, K, L), dtype=bool),
    }


def _setup(batch_size=16, obs_dim=20, seed=42):
    rng = jax.random.PRNGKey(seed)
    network = make_test_network()
    params = network.init(rng, jnp.zeros((1, obs_dim)))
    batch = make_test_batch(batch_size, obs_dim, rng)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    return params, batch, apply_fn


class TestPPOLossJIT:
    def test_jit_compiles_without_error(self):
        params, batch, apply_fn = _setup()
        cfg = PPOConfig()

        @jax.jit
        def loss_fn(params, batch):
            return ppo_loss_md(params, batch, cfg, apply_fn=apply_fn)

        loss, metrics = loss_fn(params, batch)
        assert jnp.isfinite(loss)
        for key in ("policy_loss", "value_loss", "entropy", "entropy_per_head", "clip_fraction"):
            assert key in metrics

    def test_repeated_calls_same_shapes(self):
        params, _, apply_fn = _setup()
        cfg = PPOConfig()
        loss_fn = jax.jit(lambda p, b: ppo_loss_md(p, b, cfg, apply_fn=apply_fn))
        for seed in (1, 2):
            loss, _ = loss_fn(params, make_test_batch(16, 20, jax.random.PRNGKey(seed)))
            assert jnp.isfinite(loss)


class TestPPOGradients:
    def test_gradients_finite_and_nonzero(self):
        params, batch, apply_fn = _setup(batch_size=32)
        cfg = PPOConfig()
        (loss, _), grads = jax.value_and_grad(lambda p: ppo_loss_md(p, batch, cfg, apply_fn=apply_fn), has_aux=True)(params)
        assert jnp.isfinite(loss)
        assert jax.tree_util.tree_all(jax.tree_util.tree_map(lambda x: jnp.all(jnp.isfinite(x)), grads))
        grad_norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(grads)))
        assert grad_norm > 1e-8


class TestPPOLossValues:
    def test_metric_ranges(self):
        params, batch, apply_fn = _setup(batch_size=32)
        _, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert metrics["value_loss"] >= 0
        assert metrics["entropy"] >= 0
        assert 0 <= metrics["clip_fraction"] <= 1
        assert metrics["explained_variance"] <= 1.0 + 1e-5 and jnp.isfinite(metrics["explained_variance"])
        assert metrics["entropy_per_head"].shape == (K,)

    def test_config_variants_are_finite(self):
        params, batch, apply_fn = _setup(batch_size=32)
        for cfg in (PPOConfig(clip_epsilon=0.1), PPOConfig(clip_epsilon=0.3), PPOConfig(normalize_advantage=False)):
            loss, _ = ppo_loss_md(params, batch, cfg, apply_fn=apply_fn)
            assert jnp.isfinite(loss)

    def test_policy_loss_sign_and_clipping(self):
        """Ratio e^0.5 with A=+1 clips at 1.2, e^-0.5 with A=-1 at 0.8:
        policy_loss = -mean(1.2 * 1, 0.8 * -1) = -0.2."""
        z = jnp.zeros(2)
        _, m = _ppo_core_loss(jnp.array([0.5, -0.5]), z, z, z, jnp.array([1.0, -1.0]), z,
                              PPOConfig(clip_epsilon=0.2, normalize_advantage=False))
        assert jnp.isclose(m["policy_loss"], -0.2)
        assert m["clip_fraction"] == 1.0


class TestPPOWithMasking:
    def test_single_valid_level_per_head(self):
        params, batch, apply_fn = _setup(batch_size=8)
        batch = dict(batch)
        batch["action"] = jnp.zeros((8, K), dtype=jnp.int32)
        batch["old_log_prob"] = jnp.zeros(8)
        batch["old_per_head_log_prob"] = jnp.zeros((8, K))
        batch["mask"] = jnp.zeros((8, K, L), dtype=bool).at[:, :, 0].set(True)
        loss, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert jnp.isfinite(loss)
        assert jnp.isclose(metrics["entropy"], 0.0, atol=1e-5)
