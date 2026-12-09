"""The eval cache key is blind to code; `code_fingerprint` makes that visible.

THE BLIND SPOT, AS AN INVARIANT. `eval_hash` is built from
`compute_input_hash(config.yaml, checkpoint, baseline)` plus episode count, set
and seed. No source file is in it. So a correctness fix to the code that
PRODUCES the artifact -- the reward/design stamping, a metric definition, the
per-episode record -- cannot invalidate the cache: the re-run prints
"Up-to-date -- skipping", exits 0, and the stale artifact survives.

These tests pin BOTH halves of the intended design:

* editing the stamping code CHANGES `code_fingerprint` -- the staleness is
  detectable;
* and leaves `eval_hash` UNCHANGED -- the cache is deliberately NOT gated on it,
  because a 300-scenario eval is ~20 minutes and invalidating every cache on a
  docstring edit trains people out of re-running.

If a future change puts the code hash into the cache key, the second test fails
and that is the intended alarm, not a bug in the test.
"""
from __future__ import annotations

import hashlib

import pytest

from scripts.provenance import code_fingerprint, code_mismatch, eval_stack_files
from scripts.runs import compute_input_hash


def _eval_hash(config, ckpt, baseline=None, n_episodes=0, scenario_set="eval", seed=0):
    """Reproduces scripts/eval_policy.py's cache key exactly."""
    return hashlib.sha256("|".join([
        compute_input_hash(config, ckpt, *([baseline] if baseline else [])),
        str(n_episodes), scenario_set, str(seed),
    ]).encode()).hexdigest()[:16]


def _fixture(tmp_path):
    cfg = tmp_path / "config.yaml"; cfg.write_text("env: {}\n", encoding="utf-8")
    ckpt = tmp_path / "final.pkl"; ckpt.write_bytes(b"weights")
    src = tmp_path / "eval_policy.py"; src.write_text("def stamp():\n    return 1\n", encoding="utf-8")
    common = tmp_path / "common.py"; common.write_text("X = 1\n", encoding="utf-8")
    return cfg, ckpt, src, common


def test_editing_stamping_code_changes_code_fingerprint(tmp_path):
    cfg, ckpt, src, common = _fixture(tmp_path)
    before = code_fingerprint(src, common)
    src.write_text("def stamp():\n    return 2  # corrected\n", encoding="utf-8")
    assert code_fingerprint(src, common) != before


def test_editing_stamping_code_leaves_the_cache_key_UNCHANGED(tmp_path):
    """This is the blind spot, asserted. It must stay true: gating the cache on code
    would false-invalidate a ~20-minute eval on every unrelated edit."""
    cfg, ckpt, src, common = _fixture(tmp_path)
    before = _eval_hash(cfg, ckpt)
    src.write_text("def stamp():\n    return 2  # corrected\n", encoding="utf-8")
    common.write_text("X = 2\n", encoding="utf-8")
    assert _eval_hash(cfg, ckpt) == before, (
        "the eval cache key must NOT depend on source; if this fails, someone "
        "gated the cache on code and every docstring edit now costs a re-run"
    )


def test_a_real_input_change_does_still_invalidate(tmp_path):
    """Control: the cache is not simply inert."""
    cfg, ckpt, src, common = _fixture(tmp_path)
    before = _eval_hash(cfg, ckpt)
    ckpt.write_bytes(b"different weights")
    assert _eval_hash(cfg, ckpt) != before


def test_absent_code_fingerprint_is_unverified_not_matching(tmp_path):
    """Same convention as design_fingerprint: absent != matching."""
    cfg, ckpt, src, common = _fixture(tmp_path)
    fp = code_fingerprint(src, common)
    assert code_mismatch(fp, None) is not None
    assert "UNVERIFIED" in code_mismatch(fp, None)
    assert code_mismatch(None, None) is not None
    assert code_mismatch(fp, fp) is None


def test_code_mismatch_names_both_sides(tmp_path):
    cfg, ckpt, src, common = _fixture(tmp_path)
    a = code_fingerprint(src, common)
    src.write_text("def stamp():\n    return 3\n", encoding="utf-8")
    b = code_fingerprint(src, common)
    msg = code_mismatch(a, b)
    assert msg and "CODE MISMATCH" in msg and a in msg and b in msg
    assert "--force" in msg


# ---------------------------------------------------------------------------
# THE PRODUCTION CALL SITE. The tests above validate the FUNCTION contract and
# every one of them passes the same two paths to both sides of `code_mismatch`,
# so none of them exercises the comparison `paired_vs_do_nothing` actually
# performs -- policy stamp vs BASELINE stamp, written by two different scripts.
# If each script hashed ITSELF plus common.py the two stamps could never match
# and the warning would fire on every pairing. These tests close that gap.
# ---------------------------------------------------------------------------


def test_the_two_producers_stamp_an_IDENTICAL_surface():
    """eval_policy and eval_baselines must hash the same files, or the guard is
    a permanent false positive on its only consumer."""
    from scripts import eval_baselines, eval_policy

    assert tuple(eval_policy._CODE_FILES) == tuple(eval_baselines._CODE_FILES)
    assert code_fingerprint(*eval_policy._CODE_FILES) == code_fingerprint(*eval_baselines._CODE_FILES)


def test_a_freshly_produced_pair_raises_NO_code_warning():
    """The end-to-end property: same tree, both sides current -> silence."""
    from scripts import eval_baselines, eval_policy

    policy = code_fingerprint(*eval_policy._CODE_FILES)
    baseline = code_fingerprint(*eval_baselines._CODE_FILES)
    assert code_mismatch(policy, baseline) is None


def test_the_shared_surface_is_real_and_complete():
    files = eval_stack_files()
    names = {p.name for p in files}
    assert names == {"common.py", "provenance.py", "paired_stats.py", "eval_policy.py", "eval_baselines.py"}
    assert all(p.is_file() for p in files), "a missing file would degrade the stamp to code!"


def test_missing_paths_fail_CLOSED_not_open():
    """`compute_input_hash` silently skips missing paths, so a naive delegation
    returns the sha256 of nothing -- a constant that compares EQUAL to any other
    all-missing stamp. That is a false PASS in a guard whose promise is that
    absent is not matching."""
    missing = code_fingerprint("does_not_exist_a.py", "does_not_exist_b.py")
    assert missing.startswith("code!"), "a degraded stamp must be visibly degraded"
    assert missing != "code:" + compute_input_hash()
    # two DIFFERENT missing sets must not collide
    assert code_fingerprint("gone_x.py") != code_fingerprint("gone_y.py")


def test_empty_path_set_is_rejected():
    with pytest.raises(ValueError):
        code_fingerprint()
