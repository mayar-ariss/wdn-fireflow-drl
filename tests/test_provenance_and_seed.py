"""Provenance and seed pins.

Each test guards against a run or an artifact misrepresenting what produced
it. The common shape: an input that changes the result while changing nothing
the tooling looks at.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.common import (apply_seed_override, load_conveyance_labels,
                            provenance_drift, training_provenance)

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
def test_seed_override_varies_hash_and_name(factory):
    """Every distinct --seed yields a distinct hashed config AND a distinct run name.

    Otherwise a config pinning ``base_seed`` gets ONE ``train_hash`` for every
    seed, so ``should_skip`` finds the first seed's checkpoints and the second
    seed silently no-ops; and a config pinning neither varies the hash but not
    the NAME, so ``resolve_run_dir`` forks to ``<name>_1``.
    """
    import hashlib

    hashes, names = set(), set()
    for seed in (42, 7, 13, 21):
        cfg = factory()
        name, master = apply_seed_override(cfg, seed, "default")
        assert master == seed
        hashes.add(hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest())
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


def test_seed_override_is_idempotent():
    """Applying the same seed twice must not double-suffix the run name."""
    cfg = _cfg_pinning_base_seed()
    a, _ = apply_seed_override(cfg, 7, "default")
    b, _ = apply_seed_override(cfg, 7, "default")
    assert a == b == "arm_e12_s42_s7"


def test_seed_override_suffixes_even_when_the_name_already_claims_that_seed():
    """``endswith`` alone is not enough to decide the override is a no-op.

    ``arm_e12_s42`` pins ``base_seed 242``, so ``--seed 42`` DOES change the run
    while the name claims otherwise. The suffix is skipped only when the pinned
    seed already equals the override.
    """
    cfg = _cfg_pinning_base_seed()
    name, _ = apply_seed_override(cfg, 42, "default")
    assert name == "arm_e12_s42_s42"

    already = {"seed": 7, "collection": {"scenario_seed": 7}, "run": {"name": "arm_s7"}}
    name2, _ = apply_seed_override(already, 7, "default")
    assert name2 == "arm_s7"


# ---------------------------------------------------------------------------
# 2 + 3. design and corpus identity, stamped and compared
# ---------------------------------------------------------------------------

def _shipped_cfg():
    from scripts.common import load_config
    return load_config(ROOT / "data" / "networks" / NET / "configs" / "c1_mlp_cont.yaml")


def test_training_provenance_stamps_the_design():
    p = training_provenance(_shipped_cfg())
    assert p["design_fingerprint"].startswith("inp:")
    assert p["inp_path"].endswith(".inp")
    assert "eval_scenarios_path" in p


def test_provenance_drift_detects_a_changed_design():
    cur = training_provenance(_shipped_cfg())
    recorded = dict(cur, design_fingerprint="inp:0000000000000000")
    msgs = provenance_drift(recorded, cur)
    assert any("DESIGN DRIFT" in m for m in msgs)


def test_provenance_drift_detects_a_changed_corpus():
    cur = dict(training_provenance(_shipped_cfg()), eval_corpus_hash="sha256:aaaa")
    recorded = dict(cur, eval_corpus_hash="sha256:bbbb")
    msgs = provenance_drift(recorded, cur)
    assert any("CORPUS DRIFT (eval)" in m for m in msgs)


def test_provenance_drift_never_passes_silently_on_a_missing_comparand():
    """A hash recorded but not recomputed is "could not check", never "matches".

    THE TRAP THIS PINS: called without ``compute_hashes``, the current side
    carries no hash, and an ``x and y`` guard would skip every split and report
    ZERO drift.
    """
    cur = training_provenance(_shipped_cfg())                 # no *_corpus_hash
    recorded = dict(cur, eval_corpus_hash="sha256:bbbb")
    msgs = provenance_drift(recorded, cur)
    assert any("NOT RUN" in m and "eval" in m for m in msgs)
    assert not any("CORPUS DRIFT" in m for m in msgs)


def test_provenance_drift_reports_absence_rather_than_matching():
    assert provenance_drift(None, {})
    assert any("UNVERIFIED" in m for m in provenance_drift({}, {}))


def test_train_and_corpus_hashes_are_distinct_quantities():
    """``train_scenarios_hash`` is the oversampled SLOT LIST, not the corpus.

    Both keys are stamped and they must not be conflated: comparing the sample
    hash against a corpus hash reports spurious drift. Only ``*_corpus_hash``
    may drive the drift check, and the backward read of ``*_scenarios_hash`` is
    allowed for eval/stress alone.
    """
    cur = {"train_corpus_hash": "sha256:same", "eval_corpus_hash": "sha256:same"}
    rec = {"train_scenarios_hash": "sha256:sampled", "eval_scenarios_hash": "sha256:same"}
    msgs = provenance_drift(rec, cur)
    assert not any("CORPUS DRIFT (eval)" in m for m in msgs), "eval backward read must apply"
    assert not any("CORPUS DRIFT (train)" in m for m in msgs), \
        "train_scenarios_hash must never be read as a corpus hash"


# ---------------------------------------------------------------------------
# 4 + 5. severity and the conveyance label
# ---------------------------------------------------------------------------

def test_scenario_severity_reads_the_profile_not_the_metadata_plateau():
    from wds.scenarios.library import load_scenarios
    from wds.scenarios.severity import scenario_severity

    specs = load_scenarios(ROOT / "data" / "networks" / NET / "scenarios" / "eval")[:25]
    for sp in specs:
        s = scenario_severity(sp)
        assert s["peak_draw_lps"] > 0
        assert s["fire_active_steps"] > 0
        # t_end_step is written as 288 on every burst; the profile is
        # authoritative and shorter.
        assert s["fire_end_step"] is None or s["fire_end_step"] <= 288


def test_conveyance_label_is_a_volume_certificate_not_a_posture():
    """The label must not flag a scenario that supply provably covers.

    Opening every PRV is not maximum deliverability on this design (it can kill
    scenarios that holding survives), so a posture cannot certify
    infeasibility; the label is a volume certificate instead.
    """
    from wds.scenarios.library import load_scenarios
    from wds.scenarios.severity import conveyance_labels

    specs = load_scenarios(ROOT / "data" / "networks" / NET / "scenarios" / "eval")
    lab = conveyance_labels(specs, ROOT / "data" / "networks" / NET / f"{NET}.inp")
    for sid, r in lab["scenarios"].items():
        if r["conveyance_limited"]:
            assert r["available_volume_m3"] < r["required_volume_m3"], sid
        else:
            assert r["available_volume_m3"] >= r["required_volume_m3"], sid


def test_conveyance_labels_load_for_the_shipped_corpus():
    d = load_conveyance_labels(_shipped_cfg(), "train")
    assert d, "run scripts/data/label_scenario_severity.py"
    assert all("conveyance_limited" in v for v in d.values())


# ---------------------------------------------------------------------------
# 6. the smaller ones
# ---------------------------------------------------------------------------

def test_absent_stamps_are_notes_and_real_mismatches_are_warnings():
    """"Cannot check" must not print like "checked and differs".

    An absent stamp is common, so routing absence to `warnings` would fire on
    nearly every pairing and train readers to skip the line that matters.
    """
    src = (ROOT / "scripts" / "eval_policy.py").read_text(encoding="utf-8")
    assert "(notes if not _got_df else warnings).append(dm)" in src
    assert "(notes if not _got_cf else warnings).append(cm)" in src
    assert 'notes.append("baseline predates reward_fingerprint' in src


def test_onboarding_hash_covers_skip_scenarios():
    src = (ROOT / "scripts" / "data" / "onboard_network.py").read_text(encoding="utf-8")
    assert "skip_scenarios={bool(skip_scenarios)}" in src
