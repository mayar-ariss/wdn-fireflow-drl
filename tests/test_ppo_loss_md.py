"""Tests for multi-discrete PPO loss."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from rl.ppo import PPOConfig
from rl.ppo import ppo_loss_md
from rl.networks import MLPTrunk
from rl.networks import (
    ActorCriticMD,
    collect_action_md,
)

OBS_DIM = 20
K = 4  # n_actuators
L = 6  # max_levels
BATCH = 32


def _make_network():
    trunk = MLPTrunk(hidden_sizes=[32, 32])
    return ActorCriticMD(
        encoder_fn=trunk,
        n_actuators=K,
        max_levels=L,
    )


def _make_batch(params, network, rng):
    """Create a synthetic PPO batch."""
    obs = jax.random.normal(rng, (BATCH, OBS_DIM))
    mask = jnp.ones((BATCH, K, L), dtype=bool)

    output = network.apply(params, obs)
    rng, action_rng = jax.random.split(rng)
    actions, log_probs, per_head_log_probs = collect_action_md(
        action_rng, output.logits, mask
    )

    value = output.value.squeeze(-1)

    return {
        "obs": obs,
        "action": actions,
        "old_log_prob": log_probs,
        "old_per_head_log_prob": per_head_log_probs,
        "advantage": jax.random.normal(rng, (BATCH,)),
        "returns": jax.random.normal(rng, (BATCH,)),
        "mask": mask,
        "value": value,
    }


def _setup():
    net = _make_network()
    rng = jax.random.PRNGKey(0)
    params = net.init(rng, jnp.zeros((1, OBS_DIM)))
    batch = _make_batch(params, net, jax.random.PRNGKey(1))
    apply_fn = lambda p, o, train: net.apply(p, o, train=train)
    return net, params, batch, apply_fn


class TestLossBasics:
    def test_loss_is_scalar(self):
        _, params, batch, apply_fn = _setup()
        loss, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert loss.shape == ()
        assert jnp.isfinite(loss)

    def test_metrics_keys(self):
        _, params, batch, apply_fn = _setup()
        _, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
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
        assert required_keys.issubset(set(metrics.keys())), (
            f"Missing keys: {required_keys - set(metrics.keys())}"
        )

    def test_entropy_per_head_shape(self):
        _, params, batch, apply_fn = _setup()
        _, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert metrics["entropy_per_head"].shape == (K,)
        assert jnp.all(metrics["entropy_per_head"] >= 0)


    def test_per_head_ratio_is_one_before_an_update(self):
        """At the params that sampled the batch every head's ratio is 1, however
        unequal the heads' log-probs (the joint log-prob over K was not)."""
        _, params, batch, apply_fn = _setup()
        _, metrics = ppo_loss_md(params, batch, PPOConfig(), apply_fn=apply_fn)
        assert jnp.allclose(metrics["per_head_ratio_max"], 1.0, atol=1e-5)
        assert metrics["per_head_ratio_std"] < 1e-5


class TestGradients:
    def test_gradient_flows(self):
        _, params, batch, apply_fn = _setup()
        cfg = PPOConfig()

        def loss_fn(p):
            l, _ = ppo_loss_md(p, batch, cfg, apply_fn=apply_fn)
            return l

        grads = jax.grad(loss_fn)(params)
        leaves = jax.tree_util.tree_leaves(grads)
        assert all(jnp.all(jnp.isfinite(g)) for g in leaves), "Non-finite gradients"


class TestPPOProperties:
    def test_zero_advantage_near_zero_policy_loss(self):
        _, params, batch, apply_fn = _setup()
        batch["advantage"] = jnp.zeros(BATCH)
        _, metrics = ppo_loss_md(params, batch, PPOConfig(normalize_advantage=False), apply_fn=apply_fn)
        # Policy loss should be ~0 when advantages are all zero
        assert abs(float(metrics["policy_loss"])) < 1e-5

    def test_higher_entropy_coef_lower_loss(self):
        """Higher entropy_coef should reduce total loss (entropy bonus)."""
        _, params, batch, apply_fn = _setup()

        loss_low, _ = ppo_loss_md(params, batch, PPOConfig(entropy_coef=0.001), apply_fn=apply_fn)
        loss_high, _ = ppo_loss_md(params, batch, PPOConfig(entropy_coef=1.0), apply_fn=apply_fn)
        # Higher entropy coef subtracts more entropy bonus -> lower loss
        assert float(loss_high) < float(loss_low)


class TestRetiredOptionsRefused:
    """Per-head clipping, value clipping, mean-over-heads entropy, the entropy floor,
    the coefficient schedules, the advantage control variate and behaviour cloning
    are unsupported.
    Both trainers build through ``build_ppo_config``, which must refuse a config
    that selects one rather than silently train the default loss."""

    @pytest.mark.parametrize("cfg", [
        {"ppo": {"per_head_clipping": True}},
        {"ppo": {"clip_value": True}},
        {"ppo": {"per_head_entropy": True}},
        {"ppo": {"entropy_floor": 0.5}},
        {"ppo": {"entropy_rampup": {"start_step": 150000, "end_step": 500000, "multiplier": 20.0}}},
        {"bc_warmstart": {"enabled": True}},
        {"ppo": {"warm_start": {"prv_delta_m": -5.0}}},
        {"action_space": {"deviation_cost": 0.7}},
        {"env": {"scenario_baseline": {"path": "x.json"}}},
        {"ppo": {"advantage_control_variate": {"enabled": True}}},
    ])
    def test_selected_option_is_refused(self, cfg):
        from scripts.train_common import build_ppo_config

        with pytest.raises(ValueError, match="retired"):
            build_ppo_config(cfg)

    def test_off_values_still_build(self):
        """A config that sets these options to their off values must build."""
        from scripts.train_common import build_ppo_config

        build_ppo_config({"ppo": {"per_head_clipping": False, "clip_value": False,
                                  "per_head_entropy": False, "entropy_floor": 0.0,
                                  "advantage_control_variate": {"enabled": False}}})
