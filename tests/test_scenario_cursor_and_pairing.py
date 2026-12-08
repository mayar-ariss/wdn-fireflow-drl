"""The training corpus is actually swept, and the comparison is actually paired.

Two hazards, either of which produces a wrong headline:

* A run does not necessarily finish one pass over the corpus — episode cost is
  up to 288 steps, so a fixed step budget buys FEWER episodes the longer the
  policy survives. A plain round-robin with period = corpus length would then
  never serve the same contiguous file tail.
* Evaluating policies on a corpus prefix while do-nothing bars use the whole
  corpus biases the comparison, because the prefix's tier mix is not
  representative.

What these tests protect:

* the shuffled sweep is a true PERMUTATION per pass, so no scenario repeats
  before every other has been served;
* it stays REPRODUCIBLE — same seed, same stream, and a longer run replays the
  shorter run's prefix (the ops invariant that "a 2M run repeats the 1M run's
  first half");
* ``shuffle=False`` reproduces the plain round-robin exactly;
* ``coverage()`` reports what was actually served, so an incomplete pass is
  visible in ``metrics.jsonl`` instead of being silent;
* ``paired_vs_do_nothing`` joins by scenario_id, never silently returns ``{}``,
  and refuses to invent a comparison it could not make;
* ``--n-episodes`` defaults to ALL scenarios, and the eval cache key includes
  the eval parameters so changing them re-runs instead of hitting a stale result.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _specs(n: int = 500) -> list:
    return [{"scenario_id": f"s{i:05d}"} for i in range(n)]


def _drain(cursor, n_calls: int, batch: int = 28) -> list:
    out = []
    for _ in range(n_calls):
        out += [o["scenario"]["scenario_id"] for o in cursor.next_options(batch)]
    return out


@pytest.fixture(scope="module")
def cursor_cls():
    return pytest.importorskip("scripts.train_ppo").ScenarioCursor


# ---------------------------------------------------------------- the sweep

def test_a_pass_is_a_permutation(cursor_cls) -> None:
    """No scenario is served twice before every other has been served once."""
    specs = _specs(500)
    served = _drain(cursor_cls(specs, seed=7), 100, batch=5)   # exactly one pass
    assert len(served) == 500
    assert len(set(served)) == 500


def test_batches_straddling_a_pass_boundary_lose_nothing(cursor_cls) -> None:
    """The riskiest path: ``num_envs`` does not divide the corpus length, so a
    batch spans two passes. Every pass must still be a full permutation."""
    specs = _specs(7)
    cur = cursor_cls(specs, seed=11)
    served = _drain(cur, 14, batch=3)             # 42 draws = exactly 6 passes
    assert len(served) == 42
    passes = [served[k * 7:(k + 1) * 7] for k in range(6)]
    for k, chunk in enumerate(passes):
        assert len(set(chunk)) == 7, f"pass {k} is not a permutation: {chunk}"
    assert set(Counter(served).values()) == {6}   # each item exactly once per pass
    assert passes[0] != passes[1]                 # and the passes are reshuffled
    cov = cur.coverage()
    assert cov["scenario_coverage"] == 1.0
    assert cov["scenario_passes"] == pytest.approx(6.0)


def test_same_seed_replays_exactly(cursor_cls) -> None:
    specs = _specs(500)
    a = _drain(cursor_cls(specs, seed=123), 40)
    b = _drain(cursor_cls(specs, seed=123), 40)
    assert a == b
    assert a != _drain(cursor_cls(specs, seed=124), 40)


def test_a_longer_run_repeats_the_shorter_runs_prefix(cursor_cls) -> None:
    """The ops invariant: a 2M-step run replays the 1M-step run's first half."""
    specs = _specs(500)
    short = _drain(cursor_cls(specs, seed=99), 20)
    long_ = _drain(cursor_cls(specs, seed=99), 40)
    assert long_[: len(short)] == short


def test_shuffle_false_is_the_legacy_round_robin(cursor_cls) -> None:
    """The plain round-robin order must be reproducible."""
    specs = _specs(500)
    served = _drain(cursor_cls(specs, seed=123, shuffle=False), 4, batch=5)
    assert served == [f"s{i:05d}" for i in range(20)]
    # and it wraps, rather than reshuffling
    cur = cursor_cls(_specs(3), seed=1, shuffle=False)
    assert _drain(cur, 1, batch=7) == ["s00000", "s00001", "s00002",
                                       "s00000", "s00001", "s00002", "s00000"]


def test_coverage_reports_an_incomplete_pass(cursor_cls) -> None:
    """Fewer episodes than scenarios must show up as < 1.0."""
    specs = _specs(500)
    cur = cursor_cls(specs, seed=42)
    _drain(cur, 17, batch=28)                       # 476 of 500
    cov = cur.coverage()
    assert cov["scenarios_total"] == 500
    assert cov["scenarios_seen"] == 476
    assert cov["scenario_coverage"] == pytest.approx(476 / 500)
    assert cov["scenario_passes"] == pytest.approx(476 / 500)

    cur2 = cursor_cls(specs, seed=42)
    _drain(cur2, 100, batch=5)                      # exactly one pass
    assert cur2.coverage()["scenario_coverage"] == 1.0
    _drain(cur2, 50, batch=5)                       # into the second pass
    cov2 = cur2.coverage()
    assert cov2["scenario_coverage"] == 1.0
    assert cov2["scenario_passes"] == pytest.approx(1.5)


def test_empty_corpus_yields_no_options(cursor_cls) -> None:
    assert cursor_cls([], seed=1).next_options(4) == [None] * 4
    assert cursor_cls([], seed=1).coverage()["scenario_coverage"] == 0.0


def test_single_scenario_does_not_break_the_shuffle(cursor_cls) -> None:
    cur = cursor_cls(_specs(1), seed=3)
    assert _drain(cur, 1, batch=3) == ["s00000"] * 3


# ------------------------------------------------------- the paired compare

@pytest.fixture(scope="module")
def eval_mod():
    return pytest.importorskip("scripts.eval_policy")


CFG = {"env": {"inp_path": "data/networks/morganfield/morganfield.inp"}}


def _write_baseline(tmp_path: Path, returns: dict) -> Path:
    p = tmp_path / "baseline_results_md_full.json"
    p.write_text(json.dumps({
        "n_episodes": len(returns),
        "policies": {"do_nothing": {"episode_details": [
            {"scenario_id": k, "episode_return": v} for k, v in returns.items()]}},
    }), encoding="utf-8")
    return p


def test_pairing_joins_by_scenario_id_not_position(eval_mod, tmp_path) -> None:
    """The baseline's episode_details are stored in COMPLETION order, so a
    positional slice would pair the wrong episodes."""
    base = _write_baseline(tmp_path, {"e2": -10.0, "e0": -100.0, "e1": -50.0})
    episodes = [{"scenario_id": "e0", "episode_return": -90.0},
                {"scenario_id": "e1", "episode_return": -45.0},
                {"scenario_id": "e2", "episode_return": -5.0},
                {"scenario_id": "e0", "episode_return": -80.0},
                {"scenario_id": "e1", "episode_return": -40.0}]
    out = eval_mod.paired_vs_do_nothing(episodes, CFG, str(base))
    assert out["n_paired"] == 5
    # deltas are +10, +5, +5, +20, +10 -> mean 10.0, regardless of file order.
    # A positional pairing would have used the baseline order (e2, e0, e1) and
    # produced -80, +55, +45, ... instead.
    assert out["delta_mean"] == pytest.approx(10.0)
    assert out["win_rate"] == 1.0
    assert out["n_unmatched"] == 0


def test_pairing_reports_unmatched_episodes(eval_mod, tmp_path) -> None:
    base = _write_baseline(tmp_path, {f"e{i}": -100.0 for i in range(6)})
    episodes = ([{"scenario_id": f"e{i}", "episode_return": -90.0} for i in range(6)]
                + [{"scenario_id": "ghost", "episode_return": 0.0}])
    out = eval_mod.paired_vs_do_nothing(episodes, CFG, str(base))
    assert out["n_paired"] == 6
    assert out["n_policy_episodes"] == 7
    assert out["n_unmatched"] == 1


@pytest.mark.parametrize("case", ["missing_file", "no_episodes", "too_few_overlap"])
def test_pairing_never_returns_a_silent_empty_dict(eval_mod, tmp_path, case) -> None:
    """An unavailable comparison must say WHY — a bare {} reads as 'no baseline
    exists'."""
    if case == "missing_file":
        out = eval_mod.paired_vs_do_nothing(
            [{"scenario_id": "e0", "episode_return": 0.0}], CFG,
            str(tmp_path / "nope.json"))
    elif case == "no_episodes":
        out = eval_mod.paired_vs_do_nothing([], CFG, "")
    else:
        base = _write_baseline(tmp_path, {"e0": -1.0})
        out = eval_mod.paired_vs_do_nothing(
            [{"scenario_id": "e0", "episode_return": 0.0}], CFG, str(base))
    assert out != {}
    assert out.get("skipped"), out


def test_eval_defaults_to_every_scenario(eval_mod) -> None:
    """A smaller default scores a policy on a prefix while bars use every scenario."""
    src = (REPO / "scripts" / "eval_policy.py").read_text(encoding="utf-8")
    assert '"--n-episodes", type=int, default=0' in src
    # the eval PARAMETERS must be in the cache key, or a corrective re-run is a no-op
    assert "str(args.n_episodes), args.scenario_set, str(args.seed)" in src


def _write_baseline_with_failures(tmp_path: Path, rows: list) -> Path:
    """rows = [(scenario_id, return, convergence_failure)]"""
    p = tmp_path / "baseline_results_md_full.json"
    p.write_text(json.dumps({
        "n_episodes": len(rows),
        "convergence_failure_threshold": -20.0,
        "policies": {"do_nothing": {"episode_details": [
            {"scenario_id": s, "episode_return": r, "convergence_failure": f, "tier": 1}
            for s, r, f in rows]}},
    }), encoding="utf-8")
    return p


def test_baseline_convergence_failures_are_excluded_one_sidedly(eval_mod, tmp_path) -> None:
    """A baseline whose solver blew up scores -400 and hands the policy a fake
    +380. Those episodes are dropped; a POLICY collapse is not.
    """
    rows = ([(f"e{i}", -20.0, False) for i in range(10)]
            + [("bad0", -400.0, True), ("bad1", -400.0, True)])
    base = _write_baseline_with_failures(tmp_path, rows)
    episodes = ([{"scenario_id": f"e{i}", "episode_return": -25.0,
                  "min_pressure_m": 5.0} for i in range(10)]
                + [{"scenario_id": "bad0", "episode_return": -20.0, "min_pressure_m": 5.0},
                   {"scenario_id": "bad1", "episode_return": -20.0, "min_pressure_m": 5.0}])
    out = eval_mod.paired_vs_do_nothing(episodes, CFG, str(base))

    # raw mean is dragged up by the two broken references (+380 each)
    assert out["delta_mean"] == pytest.approx((10 * -5.0 + 2 * 380.0) / 12)
    # the clean set is the honest one: -5 on every comparable episode
    assert out["clean"]["n_paired"] == 10
    assert out["clean"]["delta_mean"] == pytest.approx(-5.0)
    assert out["clean"]["win_rate"] == 0.0
    assert out["convergence"]["baseline_failures_excluded"] == 2
    assert out["convergence"]["policy_failures_kept"] == 0
    # per-tier is computed on the clean set too
    assert out["per_tier"]["1"]["n"] == 10


def test_policy_convergence_failures_are_kept_and_counted(eval_mod, tmp_path) -> None:
    """Dropping the policy's own collapses would let it erase its worst episodes."""
    rows = [(f"e{i}", -20.0, False) for i in range(8)]
    base = _write_baseline_with_failures(tmp_path, rows)
    episodes = [{"scenario_id": f"e{i}", "episode_return": -500.0,
                 "min_pressure_m": -50.0} for i in range(8)]
    out = eval_mod.paired_vs_do_nothing(episodes, CFG, str(base))
    assert out["clean"]["n_paired"] == 8              # nothing dropped
    assert out["clean"]["delta_mean"] == pytest.approx(-480.0)
    assert out["convergence"]["policy_failures_kept"] == 8
    assert out["convergence"]["baseline_failures_excluded"] == 0


def test_reward_fingerprint_separates_the_v8_generation() -> None:
    """Runs scored under different reward terms (over_pressure_weight vs
    in_band_bonus_weight) must not be paired against each other's bars."""
    from scripts.common import reward_fingerprint

    pre_v8 = {"reward_scale": 0.1, "fire_penalty_normalization": 500.0,
              "over_pressure_weight": 0.070175}
    v8 = {"reward_scale": 0.1, "in_band_bonus_weight": 2.0,
          "fire_reward_weight": 10.0, "service_pressure_max_m": 55.0}
    assert reward_fingerprint(pre_v8) != reward_fingerprint(v8)
    assert reward_fingerprint(pre_v8) == reward_fingerprint(dict(pre_v8))
