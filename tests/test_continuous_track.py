"""Invariants of the CONTINUOUS action track.

The properties that make the track worth having, each pinned so a refactor
cannot quietly undo it:

* ``a = 0`` is exactly hold, so an untrained policy sits on the verified design;
* the rate limit is a HARD bound on the action (no mask, nothing unreachable);
* the whole operating range is reachable, unlike the MD grid;
* the Gaussian log-prob / entropy algebra is correct;
* PRV and pump writes go through the SAME toolkit helper the MD decoder uses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NETS = ("morganfield",)


def _spec(net: str):
    from wds.envs.continuous import ContinuousActionSpec

    p = ROOT / "data" / "networks" / net / "specs" / "continuous" / "action_spec_cont.json"
    if not p.exists():
        pytest.skip(f"{p} not built (scripts/data/build_continuous_spec.py)")
    return ContinuousActionSpec.from_json(p)


# =============================================================================
# The action spec
# =============================================================================

@pytest.mark.parametrize("net", NETS)
def test_spec_is_well_formed_and_contains_the_design(net):
    from wds.envs.catalog import ACTUATOR_TYPE_PRV, ACTUATOR_TYPE_PUMP
    from wds.envs.continuous import PUMP_SPEED_MAX, PUMP_SPEED_MIN

    s = _spec(net)
    assert s.n > 0
    assert np.all(s.lo < s.hi), "every actuator needs a non-degenerate range"
    # the design setpoint must be INSIDE the range: that is what makes a = 0 a
    # legal, reachable operating point
    assert np.all(s.design >= s.lo - 1e-9) and np.all(s.design <= s.hi + 1e-9)
    assert np.all(s.step > 0)
    for k in range(s.n):
        t = int(s.actuator_types[k])
        assert t in (ACTUATOR_TYPE_PUMP, ACTUATOR_TYPE_PRV)
        if t == ACTUATOR_TYPE_PUMP:
            assert PUMP_SPEED_MIN - 1e-9 <= s.lo[k] and s.hi[k] <= PUMP_SPEED_MAX + 1e-9
        else:
            assert s.lo[k] >= 0.0, "a negative PRV setpoint is a permanent blockage"


@pytest.mark.parametrize("net", NETS)
def test_spec_excludes_isolators_and_matches_the_screened_catalog(net):
    """The continuous space is the screened catalog's PRV heads (pumps dropped),
    so it inherits the catalog's empirical exclusions."""
    from wds.envs.catalog import ACTUATOR_TYPE_PUMP, MultiDiscreteActionCatalog

    cat_p = ROOT / "data" / "networks" / net / "specs" / "multi_discrete" / "action_catalog_md.json"
    if not cat_p.exists():
        pytest.skip("multi_discrete catalog not built")
    cat = MultiDiscreteActionCatalog.from_json(str(cat_p))
    s = _spec(net)
    prv = np.asarray(cat.actuator_types) != ACTUATOR_TYPE_PUMP
    assert list(s.actuator_ids) == [a for a, k in zip(cat.actuator_ids, prv) if k]
    assert not s.is_pump.any()

    spec_yaml = ROOT / "data" / "networks" / net / "actuator_spec.yaml"
    import yaml
    roles = {a["id"]: str(a.get("role", "")) for a in
             yaml.safe_load(spec_yaml.read_text(encoding="utf-8"))["actuators"]}
    for aid in s.actuator_ids:
        assert "isolat" not in roles.get(aid, "").lower(), f"{aid} is an isolator"


@pytest.mark.parametrize("net", NETS)
def test_every_setpoint_is_reachable_within_the_rate_limit(net):
    """The range is an interval, so both ends are reachable in ceil(span/step)
    steps and nothing is walled off."""
    s = _spec(net)
    steps_needed = np.ceil(s.span / s.step)
    assert np.all(np.isfinite(steps_needed))
    # a bound the MD grid could not offer: no actuator needs more than five
    # hours of control intervals (60 steps at 5 min) to traverse its whole range
    assert np.all(steps_needed <= 60), dict(zip(s.actuator_ids, steps_needed))


@pytest.mark.parametrize("net", NETS)
def test_obs_map_declares_exactly_the_wrapper_features(net):
    d = ROOT / "data" / "networks" / net / "specs" / "continuous"
    if not (d / "observation_map.json").exists():
        pytest.skip("continuous spec not built")
    base = json.loads((ROOT / "data" / "networks" / net / "specs" / "observation_map.json")
                      .read_text(encoding="utf-8"))
    aug = json.loads((d / "observation_map.json").read_text(encoding="utf-8"))
    s = _spec(net)
    added = [sg for sg in aug["segments"] if sg["start"] >= base["obs_dim"]]
    assert [sg["name"] for sg in added] == [
        "actuator_delta", "fire_active", "tank_state", "fire_phase", "prv_regime"]
    assert aug["obs_dim"] == base["obs_dim"] + sum(sg["length"] for sg in added)
    segs = {sg["name"]: sg for sg in aug["segments"]}
    assert segs["prv_regime"]["meta"]["ids"] == list(s.actuator_ids)
    assert segs["actuator_delta"]["length"] == s.n
    assert segs["actuator_delta"]["start"] == base["obs_dim"]
    assert segs["fire_active"]["length"] == 1
    assert segs["fire_active"]["start"] == base["obs_dim"] + s.n
    assert segs["actuator_delta"]["meta"]["ids"] == list(s.actuator_ids)


# =============================================================================
# The Gaussian policy
# =============================================================================

def test_gaussian_log_prob_and_entropy_match_scipy():
    import jax.numpy as jnp

    from rl.networks_cont import gaussian_entropy, gaussian_log_prob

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
    assert np.isclose(float(gaussian_entropy(jnp.asarray(log_std))), ref_ent, atol=1e-5)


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
    assert abs(float(mean.mean())) < 0.02 * std or abs(float(mean.mean())) < 0.01,         "the initial command must be unbiased (no systematic drift off the design)"
    assert float(np.abs(mean).mean()) < 0.5 * std,         "the initial command must be small against the exploration scale"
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
    loss, m = ppo_loss_cont(params, batch, PPOConfig(), apply_fn=lambda p, o, train: net.apply(p, o, train=train))
    assert np.isfinite(float(loss))
    # the keys run_health.py and the metrics readers expect from BOTH tracks
    for key in ("clip_fraction", "approx_kl", "explained_variance", "entropy",
                "joint_ratio_mean", "joint_ratio_std", "joint_clip_fraction",
                "policy_std_mean", "action_saturation"):
        assert key in m, key
        assert np.isfinite(float(m[key])), key


def test_zero_advantage_gives_zero_policy_gradient():
    """Sanity on the surrogate: no advantage, no policy movement."""
    import jax
    import jax.numpy as jnp

    from rl.model_factory import build_actor_critic_cont
    from rl.ppo import PPOConfig
    from rl.ppo_cont import ppo_loss_cont

    K, D, B = 4, 12, 16
    net = build_actor_critic_cont({"type": "mlp", "trunk_hidden": [16]}, n_actions=K)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, D)))
    rng = np.random.default_rng(5)
    batch = {
        "obs": jnp.asarray(rng.normal(size=(B, D)), dtype=jnp.float32),
        "action": jnp.asarray(rng.normal(size=(B, K)) * 0.3, dtype=jnp.float32),
        "old_log_prob": jnp.asarray(rng.normal(size=(B,)), dtype=jnp.float32),
        "advantage": jnp.zeros((B,), dtype=jnp.float32),
        "returns": jnp.zeros((B,), dtype=jnp.float32),
        "value": jnp.zeros((B,), dtype=jnp.float32),
    }
    cfg = PPOConfig(normalize_advantage=False, vf_coef=0.0, entropy_coef=0.0)
    _l, m = ppo_loss_cont(params, batch, cfg,
                          apply_fn=lambda p, o, train: net.apply(p, o, train=train))
    assert abs(float(m["policy_loss"])) < 1e-6


# =============================================================================
# The environment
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


@pytest.mark.slow
def test_env_hold_is_a_noop_and_rate_limit_binds():
    """``a = 0`` writes nothing; ``a = 1`` moves exactly one rate-limit step and
    never leaves ``[lo, hi]``."""
    from scripts.common import load_config
    from wds.envs.continuous import make_continuous_env

    net = "morganfield"
    cfg_p = ROOT / "data" / "networks" / net / "configs" / "h1_prv_hinge.yaml"
    if not cfg_p.exists():
        pytest.skip("continuous config not built")
    cfg = load_config(cfg_p)
    cfg.setdefault("env", {})["spec_dir"] = cfg["action_space"]["spec_dir"]
    obs_map = json.loads((ROOT / cfg["action_space"]["spec_dir"] / "observation_map.json")
                         .read_text(encoding="utf-8"))
    env = make_continuous_env(cfg, observation_map=obs_map)
    try:
        obs, info = env.reset()
        assert obs.shape[0] == obs_map["obs_dim"]
        assert "action_mask" not in info, "a continuous policy has no mask"
        s0 = env.current_settings.copy()

        # a = 0 commands the DESIGN position, which is where we already are:
        # a fixed point, held indefinitely (this is what makes an untrained
        # policy the verified design rather than an integrating random walk)
        for _ in range(25):
            _o, _r, _t, _tr, info = env.step(np.zeros(env.spec.n, dtype=np.float32))
        assert np.allclose(env.current_settings, s0, atol=1e-9), (
            "a = 0 must be a FIXED POINT at the design, not a zero increment")
        assert info["n_actuators_changed"] == 0

        env.step(np.ones(env.spec.n, dtype=np.float32))
        moved = env.current_settings - s0
        expected = np.minimum(env.spec.step, env.spec.hi - s0)
        assert np.allclose(moved, expected, atol=1e-6), (
            "one step toward the target = at most one rate limit")
        assert np.all(env.current_settings <= env.spec.hi + 1e-9)

        for _ in range(80):
            env.step(-np.ones(env.spec.n, dtype=np.float32))
        assert np.all(env.current_settings >= env.spec.lo - 1e-6)
        assert np.allclose(env.current_settings, env.spec.lo, atol=1e-6), (
            "the lower end of the range must be REACHABLE")

        # ...and a constant command settles on a constant POSTURE rather than
        # ramping, as a delta parameterisation would
        env.reset()
        c = np.full(env.spec.n, 0.25, dtype=np.float32)
        for _ in range(60):
            env.step(c)
        settled = env.current_settings.copy()
        for _ in range(40):
            env.step(c)
        assert np.allclose(env.current_settings, settled, atol=1e-9), (
            "a constant action must settle, not integrate")
        want = np.clip(env.spec.design + 0.25 * env.spec.scale, env.spec.lo, env.spec.hi)
        assert np.allclose(settled, want, atol=1e-6)
    finally:
        env.close()


@pytest.mark.slow
def test_env_action_out_of_range_is_clipped_not_rejected():
    from scripts.common import load_config
    from wds.envs.continuous import make_continuous_env

    cfg_p = ROOT / "data" / "networks" / "morganfield" / "configs" / "h1_prv_hinge.yaml"
    if not cfg_p.exists():
        pytest.skip("continuous config not built")
    cfg = load_config(cfg_p)
    cfg.setdefault("env", {})["spec_dir"] = cfg["action_space"]["spec_dir"]
    obs_map = json.loads((ROOT / cfg["action_space"]["spec_dir"] / "observation_map.json")
                         .read_text(encoding="utf-8"))
    env = make_continuous_env(cfg, observation_map=obs_map)
    try:
        env.reset()
        s0 = env.current_settings.copy()
        env.step(np.full(env.spec.n, 5.0, dtype=np.float32))   # far outside [-1, 1]
        assert np.allclose(env.current_settings - s0,
                           np.minimum(env.spec.step, env.spec.hi - s0), atol=1e-6)
    finally:
        env.close()
