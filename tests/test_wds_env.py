"""``WDSEnv`` conforms to the Gymnasium API and ``VectorEnv`` to its vector shape.

Runs on the shipped morganfield model (real EPANET).
"""
from __future__ import annotations

import functools
import json

import numpy as np
import pytest

from scripts import ROOT

CFG_PATH = ROOT / "data" / "networks" / "morganfield" / "configs" / "h1_bar.yaml"
EVAL_SCENARIOS = ROOT / "data" / "networks" / "morganfield" / "scenarios" / "eval" / "scenarios.jsonl"


@pytest.fixture(scope="module")
def cfg():
    from scripts.common import load_config

    return load_config(CFG_PATH)


@pytest.fixture(scope="module")
def env(cfg):
    from wds.envs.env import make_env

    env = make_env(cfg)
    yield env
    env.close()


def _first_scenario():
    with EVAL_SCENARIOS.open(encoding="utf-8") as f:
        return json.loads(f.readline())


class TestGymnasiumAPI:
    def test_is_a_gymnasium_env_with_spaces(self, env):
        import gymnasium as gym
        from gymnasium import spaces

        assert isinstance(env, gym.Env)
        assert isinstance(env.observation_space, spaces.Box)
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        assert env.observation_space.shape == (int(env.observation_map["obs_dim"]),)
        np.testing.assert_array_equal(env.action_space.nvec, env.catalog.action_nvec)

    def test_reset_returns_obs_and_info_with_mask(self, env):
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs.dtype == np.float32
        mask = info["action_mask"]
        assert mask.shape == (env.n_actuators, env.max_levels) and mask.dtype == bool
        assert mask[:, 0].all(), "hold must always be valid"
        assert not mask[~env.catalog.static_valid_mask()].any(), "padding must never be valid"
        assert "service_min_pressure_m" in info and "service_threshold_m" in info

    def test_step_returns_five_tuple(self, env):
        obs, info = env.reset(seed=0)
        action = np.zeros(env.n_actuators, dtype=np.int32)  # all-hold
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert info["action_mask"].shape == (env.n_actuators, env.max_levels)
        assert "reward_raw" in info and "reward_total" in info
        assert reward == pytest.approx(info["reward_total"])
        assert reward == pytest.approx(info["reward_raw"] * env.reward_scale)

    def test_sampled_actions_are_accepted(self, env):
        from wds.envs.env import sample_valid_action

        rng = np.random.default_rng(0)
        _, info = env.reset(seed=1)
        for _ in range(3):
            action = sample_valid_action(info["action_mask"], rng)
            assert env.action_space.contains(action)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    def test_scenario_reset_and_horizon_truncation(self, env):
        spec = _first_scenario()
        spec = dict(spec, horizon_steps=3)
        obs, info = env.reset(options={"scenario": spec})
        assert info.get("scenario_id") == spec["scenario_id"]
        ended = None
        for _ in range(3):
            _, _, terminated, truncated, info = env.step(np.zeros(env.n_actuators, dtype=np.int32))
            if terminated or truncated:
                ended = (terminated, truncated, info.get("termination_reason"))
                break
        assert ended is not None, "episode must end within its horizon"
        terminated, truncated, reason = ended
        if reason == "horizon":
            assert truncated and not terminated
        else:
            assert terminated and not truncated


class TestVectorEnv:
    @pytest.mark.slow
    def test_reset_step_reset_subset(self, cfg):
        from wds.envs.env import make_env, stack_action_masks
        from wds.envs.vector_env import VectorEnv

        spec = _first_scenario()
        options = [{"scenario": dict(spec, horizon_steps=2)}, None]
        with VectorEnv(functools.partial(make_env, cfg), num_envs=2) as venv:
            obs, infos = venv.reset(options=options)
            assert obs.shape[0] == 2 and len(infos) == 2
            masks = stack_action_masks(infos)
            assert masks.shape == (2, infos[0]["action_mask"].shape[0], infos[0]["action_mask"].shape[1])
            actions = np.zeros((2, masks.shape[1]), dtype=np.int32)
            for _ in range(2):
                obs, rewards, terminated, truncated, infos = venv.step(actions)
            assert obs.shape[0] == 2 and rewards.shape == (2,)
            assert terminated.dtype == np.bool_ and truncated.dtype == np.bool_
            done = terminated | truncated
            assert done[0], "env 0 ran a 2-step horizon and must be finished"
            reset_obs, reset_infos = venv.reset_subset(np.flatnonzero(done), [options[0]] * int(done.sum()))
            assert reset_obs.shape[0] == int(done.sum())
            assert all("action_mask" in i for i in reset_infos)


def test_make_env_rejects_what_the_core_cannot_provide(cfg):
    """A feature the multi-discrete env cannot fill must fail loudly, never become a silent 0.0 column."""
    from wds.envs.env import make_env

    om = json.loads((ROOT / cfg["env"]["spec_dir"] / "observation_map.json").read_text(encoding="utf-8"))
    bad_map = {**om, "features": om["features"] + [{"meta": {"segment": "fire_active"}}]}
    for kwargs, bad_cfg in (({"observation_map": bad_map}, cfg),
                            ({}, {**cfg, "action_abstraction": "macro_lift"})):
        with pytest.raises(ValueError):
            make_env(bad_cfg, **kwargs)


def test_missing_customer_file_raises(cfg):
    """A mistyped customer file must not build an env that scores a zero reward."""
    from wds.envs.env import make_env

    bad = {**cfg, "env": {**cfg["env"],
                          "customer_junctions_path": "data/networks/morganfield/specs/no_such_file.json"}}
    with pytest.raises(ValueError, match="customer_junctions_path"):
        make_env(bad)
