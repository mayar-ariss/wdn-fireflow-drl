"""Multi-discrete PPO loss: JIT, gradients, the clipped surrogate, masking, metrics."""
from __future__ import annotations

import re

import jax
import jax.numpy as jnp
import optax
import pytest

from rl.networks import ActorCriticMD, MLPTrunk, collect_action_md
from rl.ppo import PPOConfig, _ppo_core_loss, ppo_loss_md

OBS_DIM = 20
K = 4  # n_actuators
L = 6  # max_levels
BATCH = 32
NET = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[32, 32]), n_actuators=K, max_levels=L, action_nvec=(L,) * K)


def apply_fn(p, obs, train):
    return NET.apply(p, obs, train=train)


# Jitted (one compile per PPOConfig): eagerly every primitive compiles on its own,
# which made the gradient test take ~18 s instead of ~1 s.
loss_fn = jax.jit(ppo_loss_md, static_argnames=("cfg", "apply_fn"))


@pytest.fixture(scope="module")
def setup():
    """Params and a batch sampled from them, so every ratio starts at 1."""
    params = jax.jit(NET.init)(jax.random.PRNGKey(0), jnp.zeros((1, OBS_DIM)))
    obs_rng, action_rng, adv_rng, ret_rng = jax.random.split(jax.random.PRNGKey(1), 4)
    obs = jax.random.normal(obs_rng, (BATCH, OBS_DIM))
    mask = jnp.ones((BATCH, K, L), dtype=bool)
    output = jax.jit(NET.apply)(params, obs)
    actions, log_probs, per_head_log_probs = jax.jit(collect_action_md)(action_rng, output.logits, mask)
    batch = {
        "obs": obs,
        "action": actions,
        "old_log_prob": log_probs,
        "old_per_head_log_prob": per_head_log_probs,
        "advantage": jax.random.normal(adv_rng, (BATCH,)),
        "returns": jax.random.normal(ret_rng, (BATCH,)),
        "mask": mask,
        "value": output.value.squeeze(-1),
    }
    return params, batch


class TestLossBasics:
    def test_jit_loss_and_metrics(self, setup):
        params, batch = setup
        loss, metrics = loss_fn(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert loss.shape == () and jnp.isfinite(loss)
        required_keys = {
            "loss", "policy_loss", "value_loss", "entropy",
            "clip_fraction", "approx_kl", "explained_variance",
            # Per-head diagnostics (the loss itself uses the joint ratio):
            "entropy_per_head", "entropy_per_head_min", "entropy_per_head_max",
            "entropy_per_head_mean", "entropy_joint",
            "ratio_mean", "ratio_std", "ratio_max",
            "value_mean", "value_std",
            "advantage_mean", "advantage_std",
            "per_head_ratio_mean", "per_head_ratio_std", "per_head_ratio_max",
        }
        assert required_keys.issubset(metrics), f"Missing keys: {required_keys - set(metrics)}"
        assert metrics["entropy_per_head"].shape == (K,)
        assert jnp.all(metrics["entropy_per_head"] >= 0)

    def test_per_head_ratio_is_one_before_an_update(self, setup):
        """At the params that sampled the batch every head's ratio is 1, however
        unequal the heads' log-probs (the joint log-prob over K was not)."""
        params, batch = setup
        _, metrics = loss_fn(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert jnp.allclose(metrics["per_head_ratio_max"], 1.0, atol=1e-5)
        assert metrics["per_head_ratio_std"] < 1e-5

    def test_gradients_finite_and_nonzero(self, setup):
        """A NaN or inf in any leaf makes the global norm non-finite."""
        params, batch = setup
        grad_norm = jax.jit(lambda p: optax.tree.norm(
            jax.grad(lambda q: ppo_loss_md(q, batch, PPOConfig(), apply_fn=apply_fn)[0])(p)))(params)
        assert jnp.isfinite(grad_norm) and grad_norm > 1e-8


class TestPPOProperties:
    def test_policy_loss_sign_and_clipping(self):
        """Ratio e^0.5 with A=+1 clips at 1.2, e^-0.5 with A=-1 at 0.8:
        policy_loss = -mean(1.2 * 1, 0.8 * -1) = -0.2."""
        z = jnp.zeros(2)
        _, m = jax.jit(_ppo_core_loss, static_argnames="cfg")(
            jnp.array([0.5, -0.5]), z, z, z, jnp.array([1.0, -1.0]), z,
            cfg=PPOConfig(clip_epsilon=0.2, normalize_advantage=False))
        assert jnp.isclose(m["policy_loss"], -0.2)
        assert m["clip_fraction"] == 1.0

    def test_zero_advantage_near_zero_policy_loss(self, setup):
        params, batch = setup
        _, metrics = loss_fn(params, {**batch, "advantage": jnp.zeros(BATCH)},
                             PPOConfig(normalize_advantage=False), apply_fn=apply_fn)
        # Policy loss should be ~0 when advantages are all zero
        assert abs(float(metrics["policy_loss"])) < 1e-5

    def test_higher_entropy_coef_lower_loss(self, setup):
        """Higher entropy_coef should reduce total loss (entropy bonus)."""
        params, batch = setup
        loss_low, _ = loss_fn(params, batch, PPOConfig(entropy_coef=0.001), apply_fn=apply_fn)
        loss_high, _ = loss_fn(params, batch, PPOConfig(entropy_coef=1.0), apply_fn=apply_fn)
        # Higher entropy coef subtracts more entropy bonus -> lower loss
        assert float(loss_high) < float(loss_low)

    def test_single_valid_level_per_head(self, setup):
        """Every other level masked: zero entropy and a finite loss (a -inf mask would
        give 0 * -inf = NaN in the entropy)."""
        params, batch = setup
        batch = {**batch,
                 "action": jnp.zeros((BATCH, K), dtype=jnp.int32),
                 "old_log_prob": jnp.zeros(BATCH),
                 "old_per_head_log_prob": jnp.zeros((BATCH, K)),
                 "mask": jnp.zeros((BATCH, K, L), dtype=bool).at[:, :, 0].set(True)}
        loss, metrics = loss_fn(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert jnp.isfinite(loss)
        assert jnp.isclose(metrics["entropy"], 0.0, atol=1e-5)


class TestUnknownKeysRefused:
    """A key nothing reads would silently train the default."""

    @pytest.mark.parametrize("cfg, name", [
        ({"ppo": {"gamma": 0.999}}, "ppo.gamma"),                       # lives under learner
        ({"learner": {"clip_epsilon": 0.1}}, "learner.clip_epsilon"),   # lives under ppo
        ({"ppo": {"entropy_coeff": 0.0}}, "ppo.entropy_coeff"),         # misspelled
        ({"ppo": {"clip_value": True}}, "ppo.clip_value"),              # retired
        ({"bc_warmstart": {"enabled": True}}, "bc_warmstart"),
        ({"masking": {"rate_limits": {"valve_max": 2.6}}}, "masking.rate_limits.valve_max"),
        ({"scenarios": {"sampling": {"oversampling": 2}}}, "scenarios.sampling.oversampling"),
        ({"network": {"n_heads": 4}}, "network.n_heads"),
        ({"evaluation": {"env": {"reward_scale": 1.0}}}, "evaluation"),   # it replaced the training env too
    ])
    def test_a_key_nothing_reads_is_refused(self, cfg, name):
        from scripts.train_common import check_config

        with pytest.raises(ValueError, match=re.escape(f"'{name}'")):
            check_config(cfg)

    def test_every_env_refuses_a_second_env_block(self):
        from wds.envs.env import make_env

        with pytest.raises(ValueError, match="evaluation.env"):
            make_env({"env": {}, "evaluation": {"env": {"reward_scale": 1.0}}})

    def test_the_template_names_only_known_keys(self):
        from scripts import ROOT
        from scripts.common import load_config
        from scripts.train_common import check_config

        check_config(load_config(ROOT / "templates" / "train.yaml"))

    @pytest.mark.parametrize("cfg, name", [
        ({"learner": {"lr_schedule": "cosin"}}, "lr_schedule"),                         # would train at a constant rate
        ({"scenarios": {"sampling": {"oversample": "deaths"}}}, "oversample"),
        ({"ppo": {"normalize_advantage": "false"}}, "ppo.normalize_advantage"),         # bool("false") is True
    ])
    def test_a_value_that_means_something_else_is_refused(self, cfg, name):
        from scripts.train_common import check_config

        with pytest.raises(ValueError, match=re.escape(name)):
            check_config(cfg)

    def test_a_block_written_twice_is_refused(self, tmp_path):
        from scripts.common import load_config

        (tmp_path / "c.yaml").write_text("ppo:\n  gamma: 1\nenv: {}\nppo:\n  n_epochs: 2\n")
        with pytest.raises(ValueError, match="'ppo'.*written twice"):
            load_config(tmp_path / "c.yaml")
