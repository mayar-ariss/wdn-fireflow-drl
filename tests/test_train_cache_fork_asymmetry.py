"""The training skip check must look where `mark_done` actually stamps.

THE INVARIANT. `resolve_run_dir` forks to `<run_name>_1`, `_2` ... whenever the
base directory already exists, and `mark_done` then stamps the FORK. A check of
`should_skip(<output_dir>/<run_name>/checkpoints, train_hash)` -- the BASE name
-- matches an unforked config, because run #1 writes the base. But once the
base is occupied by a DIFFERENT-hash run, the check and the marker point at
different directories forever: every relaunch misses, re-runs, forks again,
marks the new fork. The trainers therefore search the forks with
`find_completed_run`.
"""
from __future__ import annotations

from scripts.runs import find_completed_run, mark_done, should_skip


def _run(out, name, h):
    """Simulate one completed run: resolve_run_dir's fork, then mark_done."""
    from scripts.train_common import resolve_run_dir

    d = resolve_run_dir(out, name)
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "checkpoints" / "final.pkl").write_bytes(b"w")
    mark_done(d / "checkpoints", h)
    return d


def test_base_name_check_misses_a_completed_fork(tmp_path):
    """Occupy the base with hash A, then complete hash B -- which forks -- and
    the BASE-name check can never see B again."""
    out = tmp_path / "runs"
    _run(out, "r", "AAA")                      # base dir, hash AAA
    forked = _run(out, "r", "BBB")             # forks to r_1, marks r_1
    assert forked.name == "r_1"

    # a BASE-name check misses it:
    assert should_skip(out / "r" / "checkpoints", "BBB") is False
    # the fork-aware search the trainers use finds it:
    assert find_completed_run(out, "r", "BBB") == forked


def test_unforked_config_still_matches(tmp_path):
    """Run #1 writes the BASE dir, so the common case matches on the base name
    and must keep working."""
    out = tmp_path / "runs"
    d = _run(out, "r", "AAA")
    assert d.name == "r"
    assert find_completed_run(out, "r", "AAA") == d
    assert should_skip(out / "r" / "checkpoints", "AAA") is True


def test_a_genuinely_new_config_is_not_skipped(tmp_path):
    """Control: the fork-aware search must not become a blanket 'always skip'."""
    out = tmp_path / "runs"
    _run(out, "r", "AAA")
    _run(out, "r", "BBB")
    assert find_completed_run(out, "r", "CCC") is None


def test_empty_or_unstamped_dir_does_not_count_as_complete(tmp_path):
    out = tmp_path / "runs"
    (out / "r" / "checkpoints").mkdir(parents=True)
    assert find_completed_run(out, "r", "AAA") is None          # empty
    (out / "r" / "checkpoints" / "final.pkl").write_bytes(b"w")
    assert find_completed_run(out, "r", "AAA") is None          # no .run_hash
