"""Pins for the demand-weighted hinge reward and the contracts around it.

What these tests hold in place:

* every reward knob moves the fingerprint, and none moves its keyset;
* the demand-weighted hinge is zero iff every customer junction is in band,
  bounded in [-cap, 0], monotone in the deficit, and demand-weighted;
* the final control step is SOLVED (no phantom transition at the horizon);
* the reset clears the per-episode scoring state under model reuse;
* the paired endpoints (band deficit, band compliance, survival) are computed
  from per-episode rows, with an explicit UNAVAILABLE when the bar lacks them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.provenance import reward_fingerprint

ROOT = Path(__file__).resolve().parents[1]
H1 = ROOT / "data/networks/morganfield/configs/h1_prv_hinge.yaml"
ENV_HINGE = ROOT / "data/networks/morganfield/configs/env_hinge.yaml"


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------

#: every stamped env key -> (the default the env runs with, a value that changes the MDP)
_KNOBS = {
    "reward_scale": (1.0, 0.1), "reward_clip": (None, 10.0),
    "step_penalty_clip": (30.0, 25.0), "absorbing_charge_per_step": (None, 25.0),
    "service_pressure_min_m": (25.0, 14.0), "service_pressure_max_m": (55.0, 70.0),
    "terminate_below_m": (None, 0.0), "in_band_bonus_weight": (1.0, 2.0),
    "hinge_cap_m": (25.0, 20.0), "hinge_weight_floor_lps": (0.01, 0.1),
    # opt-in: each changes measured numbers, so none may be silently unconditional
    "solver_failure_is_truncation": (False, True), "solve_final_step": (False, True),
    "pattern_index_by_clock": (False, True),
    # PDA delivery threshold sits at the band floor; a 0.0 minimum must not stamp as 0.1
    "pda_required_pressure": (25.0, 20.0), "pda_minimum_pressure": (0.1, 0.0),
    "pda_pressure_exponent": (0.5, 0.75),
}


@pytest.mark.parametrize("key", sorted(_KNOBS))
def test_every_reward_knob_stamps_its_default_as_absent_and_moves_on_change(key):
    """An absent key stamps as the default the env runs with, so this pins the defaults too."""
    default, other = _KNOBS[key]
    base = reward_fingerprint({})
    assert reward_fingerprint({key: default}) == base != reward_fingerprint({key: other})
    # a value moves the payload, never the keyset half of the stamp
    assert reward_fingerprint({key: other}).split(":")[0] == base.split(":")[0]


def test_the_knob_table_covers_the_stamped_keys_and_deadband_is_stamped():
    from scripts.provenance import REWARD_FINGERPRINT_KEYS
    assert set(_KNOBS) == set(REWARD_FINGERPRINT_KEYS)
    base = reward_fingerprint({})
    assert reward_fingerprint({}, {}) == reward_fingerprint({}, {"deadband": 0.0}) == base
    assert reward_fingerprint({}, {"deadband": 0.05}) != base


# ---------------------------------------------------------------------------
# the hinge itself, exercised unbound on a stub
# ---------------------------------------------------------------------------

class _Stub:
    hinge_cap_m = 25.0
    service_pressure_min_m = 25.0
    service_pressure_max_m = 55.0
    hinge_weight_floor_lps = 0.01
    band_deficit_m = 0.0
    band_fraction = 0.0
    _step = 0
    _junction_ids = ["a", "b", "c"]
    _junction_index = {"a": 0, "b": 1, "c": 2}
    _junction_pattern_mults = None
    _demand_multiplier = 1.0

    def __init__(self, base_lps, fire=None, customers=(0, 1, 2)):
        self._base_demands_m3s = np.asarray(base_lps, dtype=float) / 1000.0
        self._fire = fire or {}
        self._customer_idx = np.asarray(customers, dtype=int)

    def _fire_request_by_junction(self, step):
        return dict(self._fire)


@pytest.fixture(scope="module")
def deficit_fn():
    from wds.envs.epanet_control import EpanetControlEnv
    _Stub._step_weights_lps = EpanetControlEnv._step_weights_lps
    return EpanetControlEnv._demand_weighted_deficit


def test_hinge_is_zero_iff_all_in_band(deficit_fn):
    deficit = deficit_fn
    s = _Stub([1.0, 1.0, 1.0])
    assert deficit(s, np.array([25.0, 40.0, 55.0])) == 0.0
    assert deficit(s, np.array([24.9, 40.0, 55.0])) > 0.0
    assert deficit(s, np.array([25.0, 40.0, 55.1])) > 0.0


def test_hinge_is_bounded_monotone_and_demand_weighted(deficit_fn):
    deficit = deficit_fn
    s = _Stub([1.0, 1.0, 1.0])
    # bounded at the cap even for absurd pressures
    assert deficit(s, np.array([-500.0, -500.0, -500.0])) == pytest.approx(25.0)
    # monotone in the deficit
    assert deficit(s, np.array([20.0, 40.0, 40.0])) < deficit(s, np.array([10.0, 40.0, 40.0]))
    # equal demand -> the plain mean
    assert deficit(s, np.array([10.0, 40.0, 40.0])) == pytest.approx(15.0 / 3.0)
    # a burning hydrant dominates: 99 L/s of fire at junction 0
    sf = _Stub([1.0, 1.0, 1.0], fire={"a": 99.0})
    assert deficit(sf, np.array([10.0, 40.0, 40.0])) == pytest.approx(15.0 * 100.0 / 102.0)
    # and a zero-demand junction still registers through the floor weight
    s0 = _Stub([0.0, 1.0, 1.0])
    assert deficit(s0, np.array([0.0, 40.0, 40.0])) > 0.0


# ---------------------------------------------------------------------------
# the paired endpoints
# ---------------------------------------------------------------------------

def test_paired_endpoints_and_unavailable_marker():
    from scripts.paired_stats import paired_endpoints
    pol = [{"scenario_id": f"s{i}", "band_full": 0.9, "episode_length": 288, "survived": True,
            "band_horizon": 0.9, "band_deficit_horizon": 1.0, "zero_violation_day": False}
           for i in range(10)]
    base = [{"scenario_id": f"s{i}", "band_full": 0.8, "steps": 144, "early_termination": True,
             "band_deficit_horizon": 3.0} for i in range(10)]
    ep = paired_endpoints(pol, base)
    assert ep["n_paired"] == 10
    assert ep["band_deficit_horizon"]["delta_mean"] == pytest.approx(2.0)   # baseline - policy
    assert ep["band_deficit_horizon"]["sign_test_direction"] == "for"
    assert ep["band_horizon"]["delta_mean"] == pytest.approx(0.9 - 0.4)      # base 0.8 x 144/288
    sv = ep["survival"]
    assert (sv["policy_survivors"], sv["baseline_survivors"], sv["policy_only"], sv["baseline_only"]) == (10, 0, 10, 0)
    assert sv["direction"] == "for" and sv["mcnemar_p"] < 0.01
    # a bar without deficit rows says so instead of silently skipping
    base_nodef = [{k: v for k, v in b.items() if k != "band_deficit_horizon"} for b in base]
    ep2 = paired_endpoints(pol, base_nodef)
    assert "unavailable" in ep2["band_deficit_horizon"]
    # ties are reported and a one-directional survival table with k < 6 is at its floor
    ep3 = paired_endpoints(pol[:4], base[:4])
    assert ep3["survival"]["attainable_p_floor"] == pytest.approx(2.0 / 16.0)


# ---------------------------------------------------------------------------
# the spec subset and the wrapper contract (need the shipped morganfield model)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# stamping, truncation and dominance invariants
# ---------------------------------------------------------------------------

def test_scored_customer_set_is_stamped_by_content():
    from scripts.provenance import customer_set_hash
    a = {"customer_junctions_path": "data/networks/morganfield/specs/customer_junctions.json"}
    b = {"customer_junctions_path": "data/networks/morganfield/specs/customer_junctions_all_j.json"}
    ha, hb = customer_set_hash(a), customer_set_hash(b)
    assert ha and hb and ha != hb, "249 and 259 junctions must not stamp alike"
    assert reward_fingerprint(a, None) != reward_fingerprint(b, None)


def test_trainer_refuses_an_uncharged_unbootstrapped_truncation():
    """`solver_failure_is_truncation` removes the death charge; GAE zeroes the
    bootstrap on every done row. Together, with a reward bounded above by 0,
    crashing the solver scores 0 for the rest of the episode and beats
    surviving. The trainers must refuse that pair."""
    from rl.ppo import PPOConfig
    from scripts.train_common import assert_truncation_is_bootstrapped
    cfg = {"env": {"solver_failure_is_truncation": True}}
    with pytest.raises(ValueError, match="bootstrap_truncation"):
        assert_truncation_is_bootstrapped(cfg, PPOConfig())
    assert_truncation_is_bootstrapped(cfg, PPOConfig(bootstrap_truncation=True))   # no raise
    assert_truncation_is_bootstrapped({"env": {}}, PPOConfig())                    # no raise
    # and the shipped h1 config is on the safe side of it (load_config, not
    # yaml.safe_load: the training configs use `!include`)
    from scripts.config_loader import load_config
    h1 = load_config(H1)
    assert h1["ppo"]["bootstrap_truncation"] is True
    assert h1["env"]["solver_failure_is_truncation"] is True
    assert_truncation_is_bootstrapped(h1, PPOConfig(bootstrap_truncation=True))


def test_dying_can_never_beat_surviving():
    """The dominance arithmetic, asserted rather than assumed: the charge must
    cover the worst attainable live step for every knob combination."""
    from wds.envs.epanet_control import EpanetControlEnv

    class _E:
        _assert = EpanetControlEnv._assert_absorbing_dominance

        def __init__(self, cap, w_b, charge, clip):
            self.hinge_cap_m, self.in_band_bonus_weight = cap, w_b
            self.absorbing_charge_per_step, self.step_penalty_clip = charge, clip

    _E(25.0, 1.0, 25.0, 30.0)._assert()                  # the shipped values: fine
    for bad in (_E(40.0, 1.0, 25.0, 60.0), _E(25.0, 2.0, 25.0, 60.0)):
        with pytest.raises(ValueError, match="below the worst attainable live step"):
            bad._assert()
    # the live clip caps the attainable loss, so a clipped config is fine again
    _E(40.0, 1.0, 25.0, 25.0)._assert()


def test_paired_endpoints_drop_a_broken_baseline_and_never_call_a_solver_failure_a_death():
    from scripts.paired_stats import paired_endpoints, survived
    assert survived({"termination_reason": "pda_failure", "survived": False}) is None
    assert survived({"termination_reason": "horizon"}) is True
    assert survived({"termination_reason": "terminate_below_m", "survived": True}) is False
    pol = [{"scenario_id": f"s{i}", "band_full": 0.9, "episode_length": 288, "survived": True,
            "band_horizon": 0.9, "band_deficit_horizon": 1.0, "termination_reason": "horizon"}
           for i in range(10)]
    base = [{"scenario_id": f"s{i}", "band_full": 0.9, "steps": 288, "survived": True,
             "band_horizon": 0.9, "band_deficit_horizon": 1.0, "termination_reason": "horizon"}
            for i in range(10)]
    base[0] = {**base[0], "termination_reason": "pda_failure", "survived": False,
               "band_deficit_horizon": 24.9, "band_horizon": 0.0}
    ep = paired_endpoints(pol, base)
    assert ep["n_paired"] == 9, "the broken reference must be dropped, not scored as a rescue"
    assert ep["band_deficit_horizon"]["delta_mean"] == pytest.approx(0.0)
    assert ep["survival"]["policy_only"] == 0
    # an honest reason when there are simply too few pairs
    assert "only 1 paired" in paired_endpoints(pol[:2], base[:2])["band_horizon"]["unavailable"]


def test_do_nothing_strata_follow_what_do_nothing_did():
    from scripts.paired_stats import do_nothing_strata
    pol = [{"scenario_id": f"s{i}", "termination_reason": "horizon"} for i in range(4)]
    base = [{"scenario_id": "s0", "termination_reason": "horizon", "zero_violation_day": True},
            {"scenario_id": "s1", "termination_reason": "horizon", "zero_violation_day": False},
            {"scenario_id": "s2", "termination_reason": "terminate_below_m"},
            {"scenario_id": "s3", "termination_reason": "pda_failure"}]
    st = do_nothing_strata(pol, base)
    assert {g: d["n_paired"] for g, d in st.items()} == {"clean": 1, "deficit": 1, "collapse": 1}
    assert st["collapse"]["survival"]["policy_only"] == 1, "a rescue lands in the collapse stratum"


@pytest.mark.slow
def test_env_end_to_end():
    """Live env: obs dim matches the map, a=0 scores exactly 0 on a quiet step,
    the final step is solved at t = duration, reset info is clean after a death."""
    from scripts.config_loader import load_config
    from wds.envs.continuous import make_continuous_env
    cfg = load_config(H1)
    env = make_continuous_env(cfg)
    try:
        specs = [json.loads(l) for l in
                 (ROOT / "data/networks/morganfield/scenarios/eval/scenarios.jsonl").open(encoding="utf-8")
                 if l.strip()]
        quiet = dict(specs[0]); quiet["fire"] = {"mode": "profile", "bursts": []}
        obs, info = env.reset(options={"scenario": quiet})
        assert obs.shape == (649,) and np.all(np.abs(obs) <= 1.0 + 1e-6)
        assert len(env.core._customer_ids) == 259
        rs, last = [], None
        for _ in range(300):
            obs, r, term, trunc, info = env.step(np.zeros(5))
            rs.append(r); last = info
            if term or trunc:
                break
        assert len(rs) == 288 and trunc and not term and last["t_sec"] == 86400
        assert max(abs(x) for x in rs) == 0.0, "the verified design is the argmax on a quiet day"
        # a death: pressure collapses on eval_00027 under do-nothing (tier 3, step 141)
        dead = next(s for s in specs if s["scenario_id"] == "eval_00027")
        obs, info = env.reset(options={"scenario": dead})
        for _ in range(288):
            obs, r, term, trunc, info = env.step(np.zeros(5))
            if term or trunc:
                break
        assert term and info["termination_reason"] == "terminate_below_m"
        assert info["reward_components"]["early_termination"] == pytest.approx(-25.0 * (288 - info["episode_step"]))
        obs, info = env.reset(options={"scenario": quiet})
        assert info["fire_active"] is False and info["negative_pressure_count"] == 0
        assert info["tank_min_level_frac"] == pytest.approx(1.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# the learning machinery: bootstrap, graph, stamps, clip and config reporting
# ---------------------------------------------------------------------------

def test_truncation_bootstrap_fires_only_on_a_solver_failure():
    """The mask must be the env's own flag, never ``truncated & ~terminated``.

    ``WDSEnv`` reports the natural 288-step end as ``truncated``, so that mask
    would bootstrap every SURVIVING episode's last step instead of the solver
    failures it is for. That is wrong on this MDP twice -- the day genuinely
    ends and the clock is observed -- and it injects gamma*V at a state that
    never appears as a buffer row.
    """
    from types import SimpleNamespace

    import numpy as np
    from rl.ppo import PPOConfig
    from scripts.train_common import truncation_bootstrap

    def apply_fn(params, obs, train):
        return SimpleNamespace(value=np.full((len(obs), 1), 2.0))

    # env 0: solver failure; env 1: the 288-step horizon; env 2: a death; env 3: live
    infos = [{"solver_failure_truncated": True}, {}, {}, None]
    kw = dict(apply_fn=apply_fn, next_obs=np.zeros((4, 3)), infos=infos,
              terminated=np.array([False, False, True, False]),
              truncated=np.array([True, True, False, False]))
    cfg = PPOConfig(bootstrap_truncation=True, gamma=0.9)
    assert truncation_bootstrap(None, ppo_cfg=cfg, **kw).tolist() == pytest.approx([1.8, 0, 0, 0])
    assert not truncation_bootstrap(None, ppo_cfg=PPOConfig(), **kw).any(), "opt-in only"


def test_graph_edge_index_must_address_the_node_set():
    """JAX clamps an out-of-range gather and drops an out-of-range scatter, so a
    1-based edge index -- the classic off-by-one -- would build and run with
    every node fed a shifted neighbour's messages and nothing reporting it."""
    import copy
    from rl.model_factory import _extract_graph_arrays
    gp = ROOT / "data/networks/morganfield/specs/graph_spec.json"
    g = json.loads(gp.read_text(encoding="utf-8"))
    _extract_graph_arrays(g)                       # the real graph loads
    bad = copy.deepcopy(g); bad["edges"]["senders"][0] = 10 ** 6
    with pytest.raises(ValueError, match="outside the node set"):
        _extract_graph_arrays(bad)
    one_based = copy.deepcopy(g)
    one_based["edges"]["senders"] = [x + 1 for x in g["edges"]["senders"]]
    one_based["edges"]["receivers"] = [x + 1 for x in g["edges"]["receivers"]]
    with pytest.raises(ValueError, match="outside the node set"):
        _extract_graph_arrays(one_based)


def test_graph_is_stamped():
    """The graph gates what the model IS, so it must be stamped."""
    from scripts.provenance import graph_spec_hash
    specs = ROOT / "data/networks/morganfield/specs"
    assert (graph_spec_hash(specs) or "").startswith("sha256:")
    # a track subfolder keeps no copy of the graph and uses its parent's, from a
    # repo-relative path too
    assert not (specs / "continuous" / "graph_spec.json").exists()
    assert graph_spec_hash(specs / "continuous") == graph_spec_hash(specs)
    assert graph_spec_hash("data/networks/morganfield/specs/continuous") == graph_spec_hash(specs)
    assert graph_spec_hash(ROOT / "does_not_exist") is None


def test_committed_graph_spec_is_fresh_scaled_and_repo_relative(tmp_path):
    """Raw pipe length (~2e4) once swamped the GNN messages, so every edge feature
    must sit in [-1, 1]; and absolute inputs must not bake this machine's folder
    name into the spec."""
    from scripts.data.export_graph_spec import main as export_graph_spec
    net = ROOT / "data/networks/morganfield"
    out = tmp_path / "graph_spec.json"
    export_graph_spec(["--inp", str(net / "morganfield.inp"),
                       "--obs-map", str(net / "specs/observation_map.json"), "--out", str(out)])
    fresh = json.loads(out.read_text(encoding="utf-8"))
    assert fresh["source"] == {"inp": "data/networks/morganfield/morganfield.inp",
                               "obs_map": "data/networks/morganfield/specs/observation_map.json"}
    assert max(abs(v) for row in fresh["edges"]["edge_attr"] for v in row) <= 1.0
    assert fresh == json.loads((net / "specs/graph_spec.json").read_text(encoding="utf-8"))


def test_the_reward_clip_never_touches_a_terminal_row():
    """The env RAISES to guarantee dying cannot beat surviving; clipping a
    terminal row with `np.clip(reward/std, -10, 10)` -- a non-affine transform
    the env cannot see -- would destroy that ordering and store every early
    death at the identical -10.0. Live rows are clipped; terminal rows are not.
    """
    import numpy as np
    from rl.ppo import PPOConfig
    from scripts.train_common import ReturnNormalizer

    norm = ReturnNormalizer(2, PPOConfig(normalize_returns=True, reward_clip=1.0))
    out = norm(np.array([-1e6, -1e6]), np.array([False, True]))   # env 0 live, env 1 dies
    assert out[0] == -1.0, "a live row is clipped"
    assert out[1] < -1.0, "a terminal row passes at its true magnitude"
    assert (norm.n_clipped, norm.n_terminal_over) == (1, 1)
    agg = {}
    norm.log_into(agg)
    assert agg["reward_clip_live_events"] == 1 and agg["reward_clip_terminal_over"] == 1


def test_a_config_reports_what_it_resolves_to_and_which_keys_do_nothing():
    """`type: gnn` with `n_heads: 4`: the alias resolves to the DEFAULT
    sum-aggregation GNN and `n_heads` is not a key the normaliser reads, so the
    startup log must say both."""
    from rl.model_factory import describe_network_config
    d = describe_network_config({"network": {"type": "gnn", "n_heads": 4}})
    assert "type=graph_gnn" in d and "gnn_type=sum_agg" in d
    assert "declared type='gnn'" in d
    assert "KEYS THAT DO NOTHING: ['n_heads']" in d
    # a clean config reports no such keys
    assert "DO NOTHING" not in describe_network_config(
        {"network": {"type": "mlp", "trunk_hidden": [256, 256]}})


def test_the_preflight_gate_passes_correct_configs_and_still_fails_broken_ones():
    """A preflight that fails on the good case trains people to ignore it; one
    that cannot fail is worthless. Both directions."""
    import importlib.util, tempfile, yaml, os
    spec = importlib.util.spec_from_file_location(
        "vrc", ROOT / "scripts/validation/validate_reward_config.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

    def run(env):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.safe_dump({"env": env}, f); p = f.name
        try:
            return m.validate_emergency_config(p)
        finally:
            os.unlink(p)

    good = yaml.safe_load(ENV_HINGE.read_text(encoding="utf-8"))
    errs, _ = run(good)
    assert not errs, errs
    assert run(dict(good, absorbing_charge_per_step=5.0))[0], "dying cheaper than surviving must FAIL"
    assert run(dict(good, service_pressure_max_m=20.0))[0], "cap below floor must FAIL"
    assert run(dict(good, in_band_bonus_weight=0.0))[0], "an unpriced band must FAIL"


def test_severity_strata_count_survival_through_the_horizon_aware_helper():
    """A bare ``episode_length >= 288`` would hard-code the horizon and score a
    solver failure as a survivor: here it would count a and c, not b."""
    from scripts.paired_stats import severity_strata
    eps = [{"scenario_id": "a", "termination_reason": "pda_failure", "episode_length": 288},
           {"scenario_id": "b", "termination_reason": "horizon", "episode_length": 100},
           {"scenario_id": "c", "termination_reason": "terminate_below_m", "episode_length": 288}]
    assert severity_strata(eps, {})["overload"]["within_supply"]["survived"] == 1


def test_no_run_sim_call_writes_scratch_into_the_working_directory():
    """`EpanetSimulator.run_sim()` defaults to `file_prefix='temp'`, so it writes
    temp.inp/.rpt/.bin into the CWD and two solves from the same directory read
    each other's output. It does NOT reliably crash: a solve can read a one-row
    frame from a sweep running beside it and report every link at a constant
    flow all day. Every call site must pass a private prefix.

    Walks the AST rather than grepping: a mention of run_sim in a docstring or a
    comment is not a call, and a regex over source text cannot tell them apart.
    """
    import ast as _ast
    bare = []
    for f in (f for d in ("scripts", "wds", "rl", "figures", "tests") for f in (ROOT / d).rglob("*.py")):
        try:
            tree = _ast.parse(f.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute)
                    and node.func.attr == "run_sim"):
                if not any(k.arg == "file_prefix" for k in node.keywords):
                    bare.append(f"{f.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert not bare, "run_sim() without a private file_prefix at: " + ", ".join(bare)
