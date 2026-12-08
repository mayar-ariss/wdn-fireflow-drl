"""Pins for the demand-weighted hinge reward and the contracts around it.

What these tests hold in place:

* the shipped reward is reproduced EXACTLY when nothing is configured
  (fingerprints of existing artifacts do not move);
* the demand-weighted hinge is zero iff every customer junction is in band,
  bounded in [-cap, 0], monotone in the deficit, and demand-weighted;
* the final control step is SOLVED (no phantom transition at the horizon);
* the reset clears the per-episode scoring state under model reuse;
* the paired endpoints (band deficit, band compliance, survival) are computed
  from per-episode rows, with an explicit UNAVAILABLE when the bar lacks them;
* the PRV-only spec subset and the wrapper extra features keep the
  observation contract consistent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.common import (BAND_SCORE_HINGE, REWARD_FINGERPRINT_HINGE_KEYS,
                            REWARD_FINGERPRINT_KEYS, reward_fingerprint)

ROOT = Path(__file__).resolve().parents[1]
H1 = ROOT / "data/networks/morganfield/configs/h1_prv_hinge.yaml"
ENV_HINGE = ROOT / "data/networks/morganfield/configs/env_hinge.yaml"
SPEC_V2 = ROOT / "data/networks/morganfield/specs/continuous_v2"


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------

def test_hinge_keys_stay_out_of_the_prefix_tuple():
    for k in REWARD_FINGERPRINT_HINGE_KEYS:
        assert k not in REWARD_FINGERPRINT_KEYS


def test_shipped_and_graded_stamps_do_not_move():
    import yaml
    env = yaml.safe_load((ROOT / "data/networks/morganfield/configs/env.yaml").read_text(encoding="utf-8"))
    graded = dict(env, band_score_mode="graded_quantile", band_saturation_m=40.0,
                  band_over_margin_m=25.0, band_quantile=0.05)
    a = reward_fingerprint(graded, None)
    # naming a hinge-only key on a graded config must not move the graded stamp
    b = reward_fingerprint(dict(graded, hinge_cap_m=25.0), None)
    assert a == b


def test_hinge_config_stamps_differently_but_keeps_the_keyset():
    env = {"reward_scale": 0.1, "in_band_bonus_weight": 1.0, "fire_reward_weight": 0.0}
    a = reward_fingerprint(env, None)
    b = reward_fingerprint(dict(env, band_score_mode=BAND_SCORE_HINGE, hinge_cap_m=25.0), None)
    c = reward_fingerprint(dict(env, band_score_mode=BAND_SCORE_HINGE, hinge_cap_m=20.0), None)
    d = reward_fingerprint(dict(env, solver_failure_is_truncation=True), None)
    assert len({a, b, c, d}) == 4
    assert a.split(":")[0] == b.split(":")[0] == c.split(":")[0] == d.split(":")[0]
    # a false flag stamps as absent
    assert reward_fingerprint(dict(env, solver_failure_is_truncation=False), None) == a


# ---------------------------------------------------------------------------
# the hinge itself, exercised unbound on a stub
# ---------------------------------------------------------------------------

class _Stub:
    hinge_cap_m = 25.0
    service_pressure_min_m = 25.0
    service_pressure_max_m = 55.0
    hinge_weight_floor_lps = 0.01
    band_score_mode = BAND_SCORE_HINGE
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
    return EpanetControlEnv._demand_weighted_deficit, EpanetControlEnv._band_score


def test_hinge_is_zero_iff_all_in_band(deficit_fn):
    deficit, score = deficit_fn
    s = _Stub([1.0, 1.0, 1.0])
    assert deficit(s, np.array([25.0, 40.0, 55.0])) == 0.0
    assert deficit(s, np.array([24.9, 40.0, 55.0])) > 0.0
    assert deficit(s, np.array([25.0, 40.0, 55.1])) > 0.0
    s.band_deficit_m = 0.0
    assert score(s, None) == 0.0


def test_hinge_is_bounded_monotone_and_demand_weighted(deficit_fn):
    deficit, _ = deficit_fn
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
    from scripts.eval_policy import paired_endpoints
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

def test_prv_only_spec_and_obs_map_contract():
    if not SPEC_V2.exists():
        pytest.skip("specs/continuous_v2 not built")
    from wds.envs.continuous import ContinuousActionSpec
    spec = ContinuousActionSpec.from_json(SPEC_V2 / "action_spec_cont.json")
    assert spec.n == 5 and not spec.is_pump.any()
    m = json.loads((SPEC_V2 / "observation_map.json").read_text(encoding="utf-8"))
    segs = {s["name"]: s["length"] for s in m["segments"]}
    assert segs["actuator_delta"] == 5 and segs["fire_active"] == 1
    assert segs["tank_state"] == 6 and segs["fire_phase"] == 4 and segs["prv_regime"] == 5
    assert m["obs_dim"] == 628 + 5 + 1 + 6 + 4 + 5


# ---------------------------------------------------------------------------
# stamping, truncation and dominance invariants
# ---------------------------------------------------------------------------

def test_pda_and_dda_stamp_differently():
    """The demand model IS the dynamics, so bars measured under PDA and DDA
    must not stamp alike."""
    import yaml
    a = yaml.safe_load((ROOT / "data/networks/morganfield/configs/env_hinge.yaml").read_text(encoding="utf-8"))
    b = yaml.safe_load((ROOT / "data/networks/morganfield/configs/env_hinge_dda.yaml").read_text(encoding="utf-8"))
    assert a["demand_model"] == "PDA" and b["demand_model"] == "DDA"
    fa, fb = reward_fingerprint(a, None), reward_fingerprint(b, None)
    assert fa != fb
    assert fa.split(":")[0] == fb.split(":")[0], "the keyset prefix must not move"
    # and a config that stays on the shipped PDA defaults stamps as if they were absent
    env = {"reward_scale": 0.1, "in_band_bonus_weight": 2.0}
    assert reward_fingerprint(env, None) == reward_fingerprint(
        dict(env, demand_model="PDA", pda_minimum_pressure=0.1, pda_pressure_exponent=0.5), None)


def test_scored_customer_set_is_stamped_by_content():
    from scripts.common import customer_set_hash
    a = {"customer_junctions_path": "data/networks/morganfield/specs/customer_junctions.json"}
    b = {"customer_junctions_path": "data/networks/morganfield/specs/customer_junctions_all_j.json"}
    ha, hb = customer_set_hash(a), customer_set_hash(b)
    assert ha and hb and ha != hb, "249 and 259 junctions must not stamp alike"
    hinge = {"band_score_mode": BAND_SCORE_HINGE, "hinge_cap_m": 25.0}
    assert reward_fingerprint({**hinge, **a}, None) != reward_fingerprint({**hinge, **b}, None)


def test_solve_final_step_and_clock_indexing_are_opt_in_and_stamped():
    """Both change measured numbers, so neither may be silently unconditional."""
    from wds.envs.epanet_control import EpanetControlEnv
    import inspect
    sig = inspect.signature(EpanetControlEnv.__init__).parameters
    assert sig["solve_final_step"].default is False
    assert sig["pattern_index_by_clock"].default is False
    base = {"reward_scale": 0.1}
    for k in ("solve_final_step", "pattern_index_by_clock", "solver_failure_is_truncation"):
        assert reward_fingerprint(base, None) == reward_fingerprint(dict(base, **{k: False}), None)
        assert reward_fingerprint(base, None) != reward_fingerprint(dict(base, **{k: True}), None)


def test_trainer_refuses_an_uncharged_unbootstrapped_truncation():
    """`solver_failure_is_truncation` removes the death charge; GAE zeroes the
    bootstrap on every done row. Together, with a reward bounded above by 0,
    crashing the solver scores 0 for the rest of the episode and beats
    surviving. The trainers must refuse that pair."""
    from rl.ppo import PPOConfig
    from scripts.train_ppo_cont import _assert_truncation_is_bootstrapped
    cfg = {"env": {"solver_failure_is_truncation": True}}
    with pytest.raises(ValueError, match="bootstrap_truncation"):
        _assert_truncation_is_bootstrapped(cfg, PPOConfig())
    _assert_truncation_is_bootstrapped(cfg, PPOConfig(bootstrap_truncation=True))   # no raise
    _assert_truncation_is_bootstrapped({"env": {}}, PPOConfig())                    # no raise
    # and the shipped h1 config is on the safe side of it (load_config, not
    # yaml.safe_load: the training configs use `!include`)
    if H1.exists():
        from scripts.config_loader import load_config
        h1 = load_config(H1)
        assert h1["ppo"]["bootstrap_truncation"] is True
        assert h1["env"]["solver_failure_is_truncation"] is True
        _assert_truncation_is_bootstrapped(h1, PPOConfig(bootstrap_truncation=True))


def test_dying_can_never_beat_surviving():
    """The dominance arithmetic, asserted rather than assumed: the charge must
    cover the worst attainable live step for every knob combination."""
    from wds.envs.epanet_control import EpanetControlEnv

    class _E:
        band_score_mode = BAND_SCORE_HINGE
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
    # and the check is inert outside hinge mode (income rewards are positive)
    e = _E(40.0, 2.0, 1.0, 30.0); e.band_score_mode = "indicator"; e._assert()


def test_paired_endpoints_drop_a_broken_baseline_and_never_call_a_solver_failure_a_death():
    from scripts.eval_policy import _survived, paired_endpoints
    assert _survived({"termination_reason": "pda_failure", "survived": False}) is None
    assert _survived({"termination_reason": "horizon"}) is True
    assert _survived({"termination_reason": "terminate_below_m", "survived": True}) is False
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


@pytest.mark.slow
def test_v2_env_end_to_end():
    """Live env: obs dim matches the map, a=0 scores exactly 0 on a quiet step,
    the final step is solved at t = duration, reset info is clean after a death."""
    if not (H1.exists() and SPEC_V2.exists()):
        pytest.skip("v2 config/spec not present")
    from scripts.config_loader import load_config
    from wds.envs.continuous import make_continuous_env
    cfg = load_config(H1)
    env = make_continuous_env(cfg)
    try:
        specs = [json.loads(l) for l in
                 (ROOT / "data/networks/morganfield/scenarios/eval/scenarios.jsonl").open(encoding="utf-8")
                 if l.strip()]
        quiet = dict(specs[0]); quiet["fire"] = {"mode": "bursts", "bursts": []}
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
        # a death: pressure collapses on eval_00022 under do-nothing (tier 3, step 85)
        dead = next(s for s in specs if s["scenario_id"] == "eval_00022")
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
    import re
    src = (ROOT / "scripts/train_ppo_cont.py").read_text(encoding="utf-8")
    blk = src[src.index("BOOTSTRAP A SOLVER-FAILURE TRUNCATION"):]
    blk = blk[:blk.index("buffer.add")]
    assert "solver_failure_truncated" in blk, "the mask must read the env's own flag"
    m = re.search(r"_trunc_idx = np\.flatnonzero\(([^)]*)\)", blk)
    assert m and "_solver_trunc" in m.group(1), m
    # and the env must actually emit the flag it is masked on
    envsrc = (ROOT / "wds/envs/epanet_control.py").read_text(encoding="utf-8")
    assert '"solver_failure_truncated"' in envsrc


def test_md_trainer_refuses_a_flag_it_does_not_implement():
    """Telling an operator to set a no-op flag defeats the guard: the MD rollout
    loop applies no bootstrap, so it must refuse the flag."""
    from rl.ppo import PPOConfig
    from scripts.train_ppo_cont import _assert_truncation_is_bootstrapped
    cfg = {"env": {"solver_failure_is_truncation": True}}
    with pytest.raises(ValueError, match="does not implement"):
        _assert_truncation_is_bootstrapped(cfg, PPOConfig(bootstrap_truncation=True),
                                           implements_bootstrap=False)
    md = (ROOT / "scripts/train_ppo.py").read_text(encoding="utf-8")
    assert "implements_bootstrap=False" in md
    # if the MD loop ever gains a bootstrap, this test must be revisited
    assert "bootstrap_truncation" not in md.split("def main")[-1]


def test_graph_edge_index_must_address_the_node_set():
    """JAX clamps an out-of-range gather and drops an out-of-range scatter, so a
    1-based edge index -- the classic off-by-one -- would build and run with
    every node fed a shifted neighbour's messages and nothing reporting it."""
    import copy
    from rl.model_factory import _extract_graph_arrays
    gp = ROOT / "data/networks/morganfield/specs/graph_spec.json"
    if not gp.exists():
        pytest.skip("graph_spec.json not present")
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


def test_deadband_and_graph_are_stamped():
    """Both gate what the model IS, so both must be stamped."""
    from scripts.common import graph_spec_hash
    env = {"reward_scale": 0.1}
    base = reward_fingerprint(env, {"type": "continuous"})
    assert reward_fingerprint(env, {"type": "continuous", "deadband": 0.0}) == base
    assert reward_fingerprint(env, {"type": "continuous", "deadband": 0.05}) != base
    specs = ROOT / "data/networks/morganfield/specs"
    assert (graph_spec_hash(specs) or "").startswith("sha256:")
    # a track subfolder keeps no copy of the graph and uses its parent's, from a
    # repo-relative path too
    assert not (specs / "continuous_v2" / "graph_spec.json").exists()
    assert graph_spec_hash(specs / "continuous_v2") == graph_spec_hash(specs)
    assert graph_spec_hash("data/networks/morganfield/specs/continuous_v2") == graph_spec_hash(specs)
    assert graph_spec_hash(ROOT / "does_not_exist") is None


def test_graph_spec_source_paths_are_repo_relative(tmp_path):
    """Absolute inputs must not bake this machine's folder name into the spec."""
    from scripts.data.export_graph_spec import main as export_graph_spec
    net = ROOT / "data/networks/morganfield"
    out = tmp_path / "graph_spec.json"
    export_graph_spec(["--inp", str(net / "morganfield.inp"),
                       "--obs-map", str(net / "specs/observation_map.json"), "--out", str(out)])
    src = json.loads(out.read_text(encoding="utf-8"))["source"]
    assert src == {"inp": "data/networks/morganfield/morganfield.inp",
                   "obs_map": "data/networks/morganfield/specs/observation_map.json"}


def test_the_reward_clip_never_touches_a_terminal_row():
    """The env RAISES to guarantee dying cannot beat surviving; clipping a
    terminal row with `np.clip(reward/std, -10, 10)` -- a non-affine transform
    the env cannot see -- would destroy that ordering and store every early
    death at the identical -10.0. Live rows are clipped; terminal rows are not.
    """
    import numpy as np
    from rl.ppo import PPOConfig

    assert PPOConfig().reward_clip == 10.0          # the bound is a field, not a literal
    for src in ("scripts/train_ppo_cont.py", "scripts/train_ppo.py"):
        s = (ROOT / src).read_text(encoding="utf-8")
        assert "np.clip(reward / (_rn_std + 1e-8), -10.0, 10.0)" not in s, src
        blk = s[s.index("THE VecNormalize REWARD CLIP"):]
        blk = blk[:blk.index("buffer.add") if "buffer.add" in blk else 4000]
        assert "_live = ~np.asarray" in blk and "buffer_reward[_live]" in blk, src
        assert "reward_clip_terminal_over" in s, src

    # the arithmetic the exemption protects: a death's charge must stay ordered
    # against the worst attainable live step after normalisation
    rn_std, clip = 22.6, 10.0
    charge = lambda step: -25.0 * (288 - step) * 0.1 / rn_std      # env units -> buffer units
    live_worst = -25.0 * 0.1 / rn_std
    early, late = charge(70), charge(162)
    assert early < late < live_worst                                # true ordering
    assert np.clip(early, -clip, clip) == np.clip(late, -clip, clip)  # what clipping would do
    assert early != late                                            # what the exemption preserves


def test_a_config_reports_what_it_resolves_to_and_which_keys_do_nothing():
    """`5_gnn_ppo_hea_md.yaml` declares `type: hea_gnn` and `n_heads: 4`; the
    alias resolves to the DEFAULT sum-aggregation GNN and `n_heads` is not a key
    the normaliser reads, so the startup log must say both."""
    from rl.model_factory import describe_network_config
    d = describe_network_config({"network": {"type": "hea_gnn", "n_heads": 4}})
    assert "type=graph_gnn" in d and "gnn_type=sum_agg" in d
    assert "declared type='hea_gnn'" in d
    assert "KEYS THAT DO NOTHING: ['n_heads']" in d
    # a clean config reports no such keys
    assert "DO NOTHING" not in describe_network_config(
        {"network": {"type": "mlp", "trunk_hidden": [256, 256]}})
    # and both trainers log it at startup
    for src in ("scripts/train_ppo_cont.py", "scripts/train_ppo.py"):
        assert "describe_network_config" in (ROOT / src).read_text(encoding="utf-8"), src


def test_the_probe_is_documented_as_a_tripwire_not_a_selector():
    """Its SE is far larger than the between-checkpoint spread it would be asked
    to resolve, so its checkpoint ranking can contradict the paired endpoint."""
    s = (ROOT / "scripts/train_ppo_cont.py").read_text(encoding="utf-8")
    doc = s[s.index("def _probe_scenarios"):s.index("def _greedy_probe")]
    assert "TRIPWIRE, NOT A SELECTOR" in doc
    assert "COLLAPSE TRIPWIRE" in s, "the run log must say it too"
    a = (ROOT / "scripts/analysis/summarize_cont_runs.py").read_text(encoding="utf-8")
    assert "TRIPWIRE, NOT A SELECTION ROW" in a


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

    for cfg in ("env_hinge.yaml", "env.yaml"):
        env = yaml.safe_load((ROOT / "data/networks/morganfield/configs" / cfg).read_text(encoding="utf-8"))
        errs, _ = run(env)
        assert not errs, (cfg, errs)
    good = yaml.safe_load((ROOT / "data/networks/morganfield/configs/env_hinge.yaml").read_text(encoding="utf-8"))
    assert run(dict(good, absorbing_charge_per_step=5.0))[0], "dying cheaper than surviving must FAIL"
    assert run(dict(good, service_pressure_max_m=20.0))[0], "cap below floor must FAIL"
    assert run(dict(good, band_score_mode="indicator", in_band_bonus_weight=0.0))[0], \
        "an unpriced band must FAIL"


def test_survival_counts_and_band_constants_are_coherent():
    """Survival counts must go through the horizon-aware helper, and a shared
    module's band floor must sit below its own ceiling."""
    s = (ROOT / "scripts/eval_policy.py").read_text(encoding="utf-8")
    assert 'episode_length", 0)) >= 288' not in s, "no hard-coded horizon in a survival count"
    assert s.count("_survived(e) is True") == 2
    import re
    fc = (ROOT / "figures/common.py").read_text(encoding="utf-8")
    pmin = float(re.search(r"^P_MIN\s*=\s*([\d.]+)", fc, re.M).group(1))
    ceil = float(re.search(r"^BAND_CEIL\s*=\s*([\d.]+)", fc, re.M).group(1))
    assert pmin < ceil, f"figures/common: floor {pmin} >= ceiling {ceil}"


def test_pda_defaults_match_the_documented_contract():
    """The delivery threshold must sit at the [25, 55] band floor, and a 0.0
    minimum would stamp as if it were the 0.1 default."""
    import inspect
    from wds.envs.epanet_control import EpanetControlEnv
    sig = inspect.signature(EpanetControlEnv.__init__).parameters
    assert sig["pda_required_pressure"].default == 25.0
    assert sig["pda_minimum_pressure"].default == 0.1
    assert sig["pda_pressure_exponent"].default == 0.5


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
    for f in ROOT.rglob("*.py"):
        p = f.as_posix()
        if "__pycache__" in p or "/attic" in p or ".bak" in p or "/site-packages/" in p:
            continue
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
