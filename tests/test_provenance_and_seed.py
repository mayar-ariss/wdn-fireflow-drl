"""Provenance and seed pins.

Each test guards against a run or an artifact misrepresenting what produced
it. The common shape: an input that changes the result while changing nothing
the tooling looks at.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.common import apply_seed_override
from scripts.provenance import provenance_drift, training_provenance
from wds.paths import load_conveyance_labels

ROOT = Path(__file__).resolve().parents[1]
NET = "morganfield"


# ---------------------------------------------------------------------------
# 1. --seed must produce an independent run
# ---------------------------------------------------------------------------

def _cfg_pinning_base_seed():
    return {"seed": 42, "collection": {"base_seed": 242}, "run": {"name": "arm_e12_s42"}}


def _cfg_pinning_nothing():
    return {"seed": 42, "collection": {}, "run": {"name": "arm"}}


@pytest.mark.parametrize("factory", [_cfg_pinning_base_seed, _cfg_pinning_nothing])
def test_seed_override_varies_hash_and_name(factory, tmp_path):
    """Every distinct --seed yields a distinct hashed config AND a distinct run name.

    Otherwise a config pinning ``base_seed`` gets ONE ``train_hash`` for every
    seed, so the skip check finds the first seed's run and the second
    seed silently no-ops; and a config pinning neither varies the hash but not
    the NAME, so ``resolve_run_dir`` forks to ``<name>_1``.
    """
    from argparse import Namespace

    from scripts.train_common import prepare_run

    hashes, names = set(), set()
    for seed in (42, 7, 13, 21):
        cfg = factory()
        cfg.update(env={"inp_path": f"data/networks/{NET}/{NET}.inp"})
        cfg["run"]["output_dir"] = str(tmp_path)
        name, master, _out, train_hash = prepare_run(cfg, Namespace(seed=seed, force=False), "default")
        assert master == seed
        hashes.add(train_hash)
        names.add(name)
    assert len(hashes) == 4, "seeds must not collide on train_hash"
    assert len(names) == 4, "seeds must not collide on the run directory name"


def test_seed_override_is_a_noop_without_a_seed():
    """No ``--seed`` must leave the config and the run name byte-identical.

    This keeps the no-flag ``train_hash`` stable, so a run directory built
    without ``--seed`` stays skip-eligible.
    """
    cfg = _cfg_pinning_base_seed()
    before = json.dumps(cfg, sort_keys=True)
    name, master = apply_seed_override(cfg, None, "default")
    assert name == "arm_e12_s42"
    assert master == 42
    assert json.dumps(cfg, sort_keys=True) == before


def test_seed_override_suffixes_unless_the_pinned_seed_already_matches():
    """``endswith`` alone is not enough to decide the override is a no-op.

    ``arm_e12_s42`` pins ``base_seed 242``, so ``--seed 42`` DOES change the run
    while the name claims otherwise. The suffix is skipped only when the pinned
    seed already equals the override, so applying the same seed twice does not
    double-suffix.
    """
    cfg = _cfg_pinning_base_seed()
    assert apply_seed_override(cfg, 42, "default")[0] == "arm_e12_s42_s42"
    assert apply_seed_override(cfg, 42, "default")[0] == "arm_e12_s42_s42"


# ---------------------------------------------------------------------------
# 2 + 3. design and corpus identity, stamped and compared
# ---------------------------------------------------------------------------

def _shipped_cfg():
    from scripts.common import load_config
    return load_config(ROOT / "data" / "networks" / NET / "configs" / "h1_prv_hinge.yaml")


def test_training_provenance_stamps_the_design():
    p = training_provenance(_shipped_cfg())
    assert p["design_fingerprint"].startswith("inp:")
    assert p["inp_path"].endswith(".inp")
    assert "eval_scenarios_path" in p


@pytest.mark.parametrize("key,msg", [("design_fingerprint", "DESIGN DRIFT"),
                                     ("eval_corpus_hash", "CORPUS DRIFT (eval)")])
def test_provenance_drift_detects_a_changed_input(key, msg):
    cur = dict(training_provenance(_shipped_cfg()), eval_corpus_hash="sha256:aaaa")
    recorded = dict(cur, **{key: "sha256:bbbb"})
    assert any(msg in m for m in provenance_drift(recorded, cur))


def test_provenance_drift_never_passes_silently_on_a_missing_comparand():
    """A hash recorded but not recomputed is "could not check", never "matches".

    THE TRAP THIS PINS: a caller that hashed no corpus leaves the current side
    without a hash, and an ``x and y`` guard would skip every split and report
    ZERO drift.
    """
    cur = training_provenance(_shipped_cfg())                 # no *_corpus_hash
    recorded = dict(cur, eval_corpus_hash="sha256:bbbb")
    msgs = provenance_drift(recorded, cur)
    assert any("NOT RUN" in m and "eval" in m for m in msgs)
    assert not any("CORPUS DRIFT" in m for m in msgs)


def test_provenance_drift_reports_absence_rather_than_matching():
    assert any("UNVERIFIED" in m for m in provenance_drift(None, {}))
    # a provenance block that lacks only the design stamp
    assert any("design fingerprint absent" in m for m in provenance_drift({"inp_path": "x.inp"}, {}))


def test_train_and_corpus_hashes_are_distinct_quantities():
    """``train_scenarios_hash`` is the oversampled SLOT LIST, not the corpus.

    Both keys are stamped and they must not be conflated: comparing the sample
    hash against a corpus hash reports spurious drift. Only ``*_corpus_hash``
    may drive the drift check.
    """
    rec = {"design_fingerprint": "inp:d", "train_scenarios_hash": "sha256:sampled",
           "train_corpus_hash": "sha256:corpus"}
    # eval_policy stamps a re-hashed split with the corpus hash under BOTH keys
    cur = dict(rec, train_scenarios_hash="sha256:corpus")
    assert provenance_drift(rec, cur) == [], "*_scenarios_hash must never be read as a corpus hash"


# ---------------------------------------------------------------------------
# 4 + 5. severity and the conveyance label
# ---------------------------------------------------------------------------

def test_scenario_severity_reads_the_profile_not_the_metadata_plateau():
    """Every burst is written with t_end_step = 288 and a metadata peak; the
    per-step profile is authoritative, summed over bursts step by step."""
    from wds.scenarios.severity import scenario_severity

    bursts = [{"t_end_step": 288, "per_step_requested_lps": {
                  "1": {"J-53": 3.0}, "2": {"J-53": 3.0}, "3": {"J-53": 3.0}, "4": {"J-53": 1.0}}},
              {"t_end_step": 288, "per_step_requested_lps": {"2": {"J-1": 2.0}}}]
    s = scenario_severity({"dt_minutes": 5, "fire": {
        "metadata": {"tier": 2, "peak_fire_demand_lps": 31.5}, "bursts": bursts}})
    assert (s["fire_start_step"], s["fire_end_step"], s["fire_active_steps"]) == (1, 4, 4)
    assert (s["peak_draw_lps"], s["n_fire_sites"]) == (5.0, 2)       # step 2: 3 + 2 L/s
    assert s["nominal_peak_lps"] == 31.5


def test_conveyance_label_is_a_volume_certificate_not_a_posture():
    """The label must not flag a scenario that supply provably covers.

    Opening every PRV is not maximum deliverability on this design (it can kill
    scenarios that holding survives), so a posture cannot certify
    infeasibility; the label is a volume certificate instead: storage covers a
    burst the sources cannot follow instantaneously.
    """
    from wds.scenarios.severity import conveyance_labels, supply_capacity

    inp = ROOT / "data" / "networks" / NET / f"{NET}.inp"
    cap = supply_capacity(inp)
    window_s = 12 * 300                                   # 12 five-minute steps

    def burst(sid, storage_share):
        # the sources' surplus over base demand plus `storage_share` of the usable
        # tank volume over the window: supplied by volume iff storage_share <= 1
        lps = (cap["pump_runout_lps"] - cap["base_demand_lps"]
               + storage_share * cap["tank_usable_m3"] * 1000.0 / window_s)
        return {"scenario_id": sid, "dt_minutes": 5, "fire": {"bursts": [
            {"per_step_requested_lps": {str(t): {"J-53": lps} for t in range(12)}}]}}

    lab = conveyance_labels([burst("stored", 0.5), burst("short", 2.0)], inp)["scenarios"]
    assert lab["stored"]["supply_ratio_flow"] < 1.0, "the sources alone cannot follow this burst"
    assert not lab["stored"]["conveyance_limited"]
    assert lab["short"]["conveyance_limited"]


def test_conveyance_labels_load_for_the_shipped_corpus():
    from wds.scenarios.library import load_scenarios, scenario_list_hash
    train = load_scenarios(ROOT / "data" / "networks" / NET / "scenarios" / "train")
    d = load_conveyance_labels(_shipped_cfg(), "train", scenario_list_hash(train))
    assert d, "regenerate the corpus: scripts/data/generate_scenarios.py writes scenario_severity.json"
    assert all("conveyance_limited" in v for v in d.values())


# ---------------------------------------------------------------------------
# 6. the smaller ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stamps,where,expect", [
    ({}, "notes", ("design fingerprint absent", "code fingerprint absent")),
    ({"design_fingerprint": "inp:0000000000000000", "code_fingerprint": "code:0000000000000000"},
     "warnings", ("DESIGN MISMATCH", "CODE MISMATCH"))])
def test_absent_stamps_are_notes_and_real_mismatches_are_warnings(tmp_path, stamps, where, expect):
    """"Cannot check" must not print like "checked and differs".

    An absent stamp is common, so routing absence to `warnings` would fire on
    nearly every pairing and train readers to skip the line that matters.
    """
    from scripts.eval_policy import paired_vs_do_nothing

    cfg = _shipped_cfg()
    ids = [f"e{i}" for i in range(5)]                    # the pairing needs 5 matched episodes
    bar = tmp_path / "do_nothing.json"
    bar.write_text(json.dumps({**stamps, "policies": {"do_nothing": {"episode_details": [
        {"scenario_id": i, "episode_return": -1.0} for i in ids]}}}), encoding="utf-8")
    out = paired_vs_do_nothing([{"scenario_id": i, "episode_return": 0.0} for i in ids],
                               cfg, str(bar), env_cfg=cfg["env"])
    other = out["warnings" if where == "notes" else "notes"]
    for text in expect:
        assert any(text in m for m in out[where]), (text, out[where])
        assert not any(text in m for m in other), (text, other)
