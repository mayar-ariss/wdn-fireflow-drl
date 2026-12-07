"""End-to-end smoke test of the PPO pipeline on the shipped morganfield model.

catalog -> WDSEnv -> network -> buffer -> GAE -> PPO update, two rollouts.
Uses real EPANET simulation and may take ~30 s.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import ROOT

CFG_PATH = ROOT / "data" / "networks" / "morganfield" / "configs" / "1_mlp_ppo_small_md.yaml"
MD_CAT_PATH = ROOT / "data" / "networks" / "morganfield" / "specs" / "multi_discrete" / "action_catalog_md.json"

pytestmark = pytest.mark.skipif(
    not CFG_PATH.exists() or not MD_CAT_PATH.exists(),
    reason="morganfield not onboarded (config or multi-discrete catalog missing)",
)


@pytest.mark.slow
def test_two_rollout_updates():
    import optax

    from rl.buffer import RolloutBufferMD, ppo_batch_md_to_jax
    from rl.networks import ActorCriticMD, MLPTrunk, collect_action_md
    from rl.ppo import PPOConfig, make_ppo_update_step
    from scripts.common import load_config
    from wds.envs.env import make_env

    env = make_env(load_config(CFG_PATH))
    catalog = env.catalog
    n_actuators, max_levels = catalog.n_actuators, catalog.max_levels
    obs_dim = env.observation_space.shape[0]

    network = ActorCriticMD(encoder_fn=MLPTrunk(hidden_sizes=[64, 64]), n_actuators=n_actuators, max_levels=max_levels)
    rng = jax.random.PRNGKey(42)
    params = network.init(rng, jnp.zeros((1, obs_dim)))

    ppo_cfg = PPOConfig(entropy_coef=0.000625, n_epochs=2, minibatch_size=4, rollout_steps=4)
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))
    opt_state = optimizer.init(params)

    def apply_fn(p, obs, train):
        return network.apply(p, obs, train=train)

    update_step_jit = jax.jit(make_ppo_update_step(ppo_cfg=ppo_cfg, apply_fn=apply_fn, optimizer=optimizer))
    buffer = RolloutBufferMD(ppo_cfg.rollout_steps, 1, obs_dim, n_actuators, max_levels)
    valid_mask = catalog.static_valid_mask()

    for rollout_idx in range(2):
        obs, info = env.reset(seed=rollout_idx)
        obs, mask = obs[None, :], info["action_mask"][None, :, :]
        for _ in range(ppo_cfg.rollout_steps):
            rng, action_rng = jax.random.split(rng)
            output = apply_fn(params, jnp.asarray(obs), train=False)
            action, log_prob, per_head_log_prob = collect_action_md(action_rng, output.logits, jnp.asarray(mask))
            action_np = np.asarray(action)
            assert all(valid_mask[k, int(action_np[0, k])] for k in range(n_actuators))
            assert env.action_space.contains(action_np[0])

            next_obs, reward, terminated, truncated, info = env.step(action_np[0])
            done = terminated or truncated
            buffer.add(obs=obs, action=action_np, reward=np.array([reward]), done=np.array([float(done)]),
                       value=np.asarray(output.value.squeeze(-1)), log_prob=np.asarray(log_prob),
                       mask=np.asarray(mask), per_head_log_prob=np.asarray(per_head_log_prob))
            if done:
                next_obs, info = env.reset()
            obs, mask = next_obs[None, :], info["action_mask"][None, :, :]

        last_value = np.asarray(apply_fn(params, jnp.asarray(obs), train=False).value.squeeze(-1))
        buffer.compute_returns_and_advantages(last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        for epoch in range(ppo_cfg.n_epochs):
            for indices in buffer.get_minibatch_indices(np.random.default_rng(epoch), ppo_cfg.minibatch_size):
                rng, update_rng = jax.random.split(rng)
                params, opt_state, rng, metrics = update_step_jit(
                    params, opt_state, ppo_batch_md_to_jax(buffer.get_batch(indices)), update_rng)
                assert jnp.isfinite(metrics["loss"]), f"NaN loss at rollout {rollout_idx}"
                assert metrics["entropy_per_head"].shape == (n_actuators,)
                assert jnp.all(metrics["entropy_per_head"] >= 0)
        buffer.reset()

    env.close()
    for leaf in jax.tree_util.tree_leaves(params):
        assert jnp.all(jnp.isfinite(leaf))
