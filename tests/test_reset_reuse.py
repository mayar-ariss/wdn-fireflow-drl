"""Model-reuse fast path: resets must be cheap AND leak no state across episodes.

The per-episode ``.inp`` is byte-identical across episodes whenever nothing
scenario-specific is baked into it (bursts fire is injected at runtime, demand
type "none", tanks full). The fast path re-initialises the OPEN project
(``ENinitH`` + clean base-demand restore) instead of rewriting an 835 KB file
and reopening EPANET (~90-130 ms per reset, ~10x a step).

Pinned here:
  * the fast path actually engages;
  * NO STATE LEAKS: after an episode with runtime fire injection and actuator
    moves, a reused reset reproduces a fresh env's trajectory step for step;
  * a signature change (different dt) forces the full rebuild.
"""
import numpy as np

from conftest import burst_scenario as _scenario, core_env


def _make_env(**kw):
    return core_env(
        "morganfield",
        service_pressure_min_m=20.0,
        step_penalty_clip=30.0, **kw,
    )


def _trajectory(env, scenario, n_steps=4):
    env.reset_with_scenario(scenario)
    out = []
    for _ in range(n_steps):
        obs, r, done, info = env.step()
        # obs too: on morganfield a base-demand leak moves no reward or min-pressure
        # bit (the binding node is regulated) but shifts the pressure observation
        out.append((float(r),
                    float(info.get("service_min_pressure_m", float("nan"))),
                    float(info.get("fire_injected_total_lps", 0.0)),
                    bool(done),
                    np.array(obs, dtype=np.float64)))
        if done:
            break
    return out


def test_signature_change_forces_rebuild():
    env = _make_env()
    try:
        _trajectory(env, _scenario("A", 3.0), n_steps=1)
        _trajectory(env, _scenario("B", 3.0), n_steps=1)
        assert env._model_reuse, "expected reuse on identical signature"
        _trajectory(env, _scenario("C", 3.0, dt=10), n_steps=1)
        assert not env._model_reuse, "dt change must force a full rebuild"
    finally:
        env.close()


def test_actuator_writes_do_not_leak_across_reuse():
    """EN_STATUS/SETTING writes in episode N must not survive into episode N+1
    on the reuse fast path. A HOLD-only replay cannot expose such a leak,
    because hold never writes. Drive every actuator to a non-hold level for a
    full episode, then verify a reused reset reproduces a FRESH env's hold
    trajectory bit-for-bit."""
    fresh = _make_env()
    try:
        ref = _trajectory(fresh, _scenario("B", 3.0))
    finally:
        fresh.close()
    env = _make_env()
    try:
        # dirty episode: repeatedly slam every actuator via the MD decode path
        from wds.envs.catalog import MultiDiscreteActionCatalog, decode_and_apply
        cat = MultiDiscreteActionCatalog.from_json(
            "data/networks/morganfield/specs/multi_discrete/action_catalog_md.json")
        env.reset_with_scenario(_scenario("A", 6.0))
        a = np.array([int(np.flatnonzero(cat.valid_mask[k])[-1])
                      for k in range(cat.n_actuators)])
        for _ in range(4):
            decode_and_apply(a, cat, env)
            out = env.step()
            if out[2]:
                break
        got = _trajectory(env, _scenario("B", 3.0))
        assert getattr(env, "_model_reuse", False), "fast path did not engage"
        assert len(got) == len(ref), (len(got), len(ref))
        for i, (x, y) in enumerate(zip(ref, got)):
            assert abs(x[0] - y[0]) < 1e-6, f"step {i}: reward leaked ({y[0]} vs {x[0]})"
            assert abs(x[1] - y[1]) < 1e-6, f"step {i}: pressure leaked ({y[1]} vs {x[1]})"
            assert abs(x[2] - y[2]) < 1e-9, f"step {i}: fire leaked ({y[2]} vs {x[2]})"
            assert x[3] == y[3], f"step {i}: done leaked"
            np.testing.assert_allclose(y[4], x[4], rtol=0, atol=1e-6,
                                       err_msg=f"step {i}: observation leaked")
    finally:
        env.close()


def test_reused_reset_reinitializes_flows():
    """The reuse path must call ``ENinitH(10)`` (EN_INITFLOW), never ``ENinitH(0)``.

    With initflag 0 the t=0 Newton solve warm-starts from the PREVIOUS
    episode's terminal flows, and on a knife-edge scenario it settles into the
    other hydraulic equilibrium (check-valve-shut pumps, de-regulated PRV),
    with identical settings. Flows are the ONE channel
    `_ensure_initial_actuator_state` does not rewrite, so the initflag is
    load-bearing.
    """
    env = _make_env()
    try:
        env.reset_with_scenario(_scenario("flow_a", 0.0))

        calls = []
        real_ENinitH = env._tk.ENinitH

        def spy(flag):
            calls.append(int(flag))
            return real_ENinitH(flag)

        env._tk.ENinitH = spy
        env.reset_with_scenario(_scenario("flow_b", 0.0))
        assert env._model_reuse, "expected the reuse fast path to engage"
        assert calls == [10], (
            f"reused reset must re-initialize flows with ENinitH(10), saw {calls}")
    finally:
        env.close()
