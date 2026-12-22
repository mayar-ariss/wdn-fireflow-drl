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
* ``paired_vs_baseline`` joins by scenario_id, never silently returns ``{}``,
  and refuses to invent a comparison it could not make;
* ``--n-episodes`` defaults to ALL scenarios, and the eval cache key includes
  the eval parameters so changing them re-runs instead of hitting a stale result.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest


def _specs(n: int = 500) -> list:
    return [{"scenario_id": f"s{i:05d}"} for i in range(n)]


def _drain(cursor, n_calls: int, batch: int = 28) -> list:
    out = []
    for _ in range(n_calls):
        out += [o["scenario"]["scenario_id"] for o in cursor.next_options(batch)]
    return out


@pytest.fixture(scope="module")
def cursor_cls():
    from scripts.train_common import ScenarioCursor
    return ScenarioCursor


# ---------------------------------------------------------------- the sweep

def test_batches_straddling_a_pass_boundary_lose_nothing(cursor_cls) -> None:
    """No scenario is served twice before every other has been served once, on
    the riskiest path: ``num_envs`` does not divide the corpus length, so a
    batch spans two passes."""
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


def test_a_longer_run_repeats_the_shorter_runs_prefix(cursor_cls) -> None:
    """The ops invariant: a 2M-step run replays the 1M-step run's first half."""
    specs = _specs(500)
    short = _drain(cursor_cls(specs, seed=99), 20)      # 560 draws: past the first pass
    long_ = _drain(cursor_cls(specs, seed=99), 40)
    assert long_[: len(short)] == short
    assert long_ != _drain(cursor_cls(specs, seed=100), 40)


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


def test_empty_corpus_is_refused(cursor_cls) -> None:
    """An empty corpus would otherwise train on fire-free days."""
    with pytest.raises(ValueError, match="no training scenarios"):
        cursor_cls([], seed=1)


# ------------------------------------------------------- the paired compare

@pytest.fixture(scope="module")
def eval_mod():
    from scripts import eval_policy
    return eval_policy


CFG = {"env": {"inp_path": "data/networks/net_a/net_a.inp"}}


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
    out = eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)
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
    out = eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)
    assert out["n_paired"] == 6
    assert out["n_policy_episodes"] == 7
    assert out["n_unmatched"] == 1


@pytest.mark.parametrize("case", ["missing_file", "no_episodes", "too_few_overlap"])
def test_pairing_never_returns_a_silent_empty_dict(eval_mod, tmp_path, case) -> None:
    """An unavailable comparison must say WHY — a bare {} reads as 'no baseline
    exists'."""
    if case == "missing_file":
        out = eval_mod.paired_vs_baseline(
            [{"scenario_id": "e0", "episode_return": 0.0}],
            eval_mod.load_baseline(tmp_path / "nope.json", CFG["env"]), horizon=288)
    elif case == "no_episodes":
        out = eval_mod.paired_vs_baseline([], {}, horizon=288)
    else:
        base = _write_baseline(tmp_path, {"e0": -1.0})
        out = eval_mod.paired_vs_baseline(
            [{"scenario_id": "e0", "episode_return": 0.0}],
            eval_mod.load_baseline(base, CFG["env"]), horizon=288)
    assert out.get("skipped"), out


def test_a_baseline_of_another_reward_corpus_or_catalog_is_flagged(eval_mod, tmp_path) -> None:
    from scripts.provenance import code_fingerprint, reward_fingerprint

    rows = {"episode_details": [{"scenario_id": f"e{i}", "episode_return": -1.0} for i in range(5)]}
    stamps = {"reward_fingerprint": reward_fingerprint(CFG["env"]), "scenario_corpus_hash": "sha256:a",
              "code_fingerprint": code_fingerprint(*eval_mod._CODE_FILES), "action_catalog_md_hash": "sha256:c"}
    bar, episodes = tmp_path / "bar.json", rows["episode_details"]

    def warnings(policy="do_nothing", **changed):
        bar.write_text(json.dumps({**stamps, **changed, "policies": {"do_nothing": rows, "static_posture": rows}}))
        base = eval_mod.load_baseline(bar, CFG["env"], catalog_hash="sha256:c", corpus_hash="sha256:a")
        return " ".join(eval_mod.paired_vs_baseline(episodes, base, horizon=288, policy=policy)["warnings"])

    assert warnings() == ""
    assert "REWARD GENERATION MISMATCH" in warnings(
        reward_fingerprint=reward_fingerprint({**CFG["env"], "hinge_cap_m": 30.0}))
    assert "SCENARIO CORPUS MISMATCH" in warnings(scenario_corpus_hash="sha256:b")
    assert "CODE MISMATCH" in warnings(code_fingerprint="code:0")
    assert "measured with other levels" in warnings("static_posture", action_catalog_md_hash="sha256:d")
    assert "measured with other levels" not in warnings(action_catalog_md_hash="sha256:d")


def test_eval_defaults_to_every_scenario(eval_mod, tmp_path, monkeypatch) -> None:
    """A smaller default scores a policy on a prefix while bars use every scenario."""
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "final.pkl").write_bytes(b"")
    (tmp_path / "run_spec.json").write_text(json.dumps({"config": {"env": {"inp_path": "net_a.inp"}}}), encoding="utf-8")
    keys = []
    monkeypatch.setattr(eval_mod, "should_skip", lambda out, key, label="": keys.append(key) or True)
    for extra in ([], ["--n-episodes", "0"], ["--n-episodes", "5"], ["--scenario-set", "stress"],
                  ["--scenario-set", "val"]):
        eval_mod.main(["--run-dir", str(tmp_path), *extra])
    assert keys[0] == keys[1]
    # the eval PARAMETERS must be in the cache key, or a corrective re-run is a no-op
    assert len(set(keys)) == 4


def _write_baseline_with_failures(tmp_path: Path, rows: list) -> Path:
    """rows = [(scenario_id, return, convergence_failure)]"""
    p = tmp_path / "baseline_results_md_full.json"
    p.write_text(json.dumps({
        "n_episodes": len(rows),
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
    ok = {"min_pressure_m": 5.0, "termination_reason": "horizon"}
    episodes = ([{"scenario_id": f"e{i}", "episode_return": -25.0, **ok} for i in range(10)]
                + [{"scenario_id": "bad0", "episode_return": -20.0, **ok},
                   {"scenario_id": "bad1", "episode_return": -20.0, **ok}])
    out = eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)

    # raw mean is dragged up by the two broken references (+380 each)
    assert out["delta_mean"] == pytest.approx((10 * -5.0 + 2 * 380.0) / 12)
    # the clean set is the honest one: -5 on every comparable episode
    assert out["clean"]["n_paired"] == 10
    assert out["clean"]["delta_mean"] == pytest.approx(-5.0)
    assert out["clean"]["win_rate"] == 0.0
    assert out["clean"]["sign_test_direction"] == "against"   # the full paired_delta_stats block
    assert out["convergence"]["baseline_failures_excluded"] == 2
    assert out["convergence"]["policy_failures_kept"] == 0
    # per-tier is computed on the clean set too
    assert out["per_tier"]["1"]["n"] == 10


def test_a_policy_that_crashes_the_solver_is_not_called_better(eval_mod, tmp_path) -> None:
    """Uncharged, a crashed day ends early on a good return; its missing steps are at the 25 m cap."""
    from scripts.paired_stats import headline, verdict_line

    base = tmp_path / "bar.json"
    base.write_text(json.dumps({"policies": {"do_nothing": {"episode_details": [
        {"scenario_id": f"e{i}", "episode_return": -64.4, "band_deficit_horizon": 2.7,
         "termination_reason": "horizon"} for i in range(8)]}}}))
    episodes = [{"scenario_id": f"e{i}", "episode_return": -1.1, "band_deficit_horizon": 21.9,
                 "termination_reason": "pda_failure"} for i in range(8)]
    out = eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)
    assert out["clean"]["delta_mean"] > 0                       # the return alone says "better"
    assert headline(out)["delta_mean"] == pytest.approx(2.7 - 21.9)
    assert verdict_line(headline(out)).endswith("-> not crossed")
    # no band deficit: say why, never fall back to the return
    for e in episodes:
        del e["band_deficit_horizon"]
    line = verdict_line(headline(eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)))
    assert line.startswith("UNAVAILABLE") and "band_deficit_horizon" in line


def test_policy_convergence_failures_are_kept_and_counted(eval_mod, tmp_path) -> None:
    """Dropping the policy's own collapses would let it erase its worst episodes."""
    rows = [(f"e{i}", -20.0, False) for i in range(8)]
    base = _write_baseline_with_failures(tmp_path, rows)
    episodes = [{"scenario_id": f"e{i}", "episode_return": -500.0, "min_pressure_m": 5.0,
                 "termination_reason": "pda_failure"} for i in range(8)]
    out = eval_mod.paired_vs_baseline(episodes, eval_mod.load_baseline(base, CFG["env"]), horizon=288)
    assert out["clean"]["n_paired"] == 8              # nothing dropped
    assert out["clean"]["delta_mean"] == pytest.approx(-480.0)
    assert out["convergence"]["policy_failures_kept"] == 8
    assert out["convergence"]["baseline_failures_excluded"] == 0
