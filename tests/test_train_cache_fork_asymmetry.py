"""The training skip check must look where `mark_done` actually stamps.

THE INVARIANT. `resolve_run_dir` forks to `<run_name>_1`, `_2` ... whenever the
base directory already exists, and `mark_done` then stamps the FORK. A check of
`should_skip(<output_dir>/<run_name>/checkpoints, train_hash)` -- the BASE name
-- matches an unforked config, because run #1 writes the base. But once the
base is occupied by a DIFFERENT-hash run, the check and the marker point at
different directories forever: every relaunch misses, re-runs, forks again,
marks the new fork. The trainer therefore searches the forks with
`find_completed_run`.
"""
from __future__ import annotations

from scripts.runs import find_completed_run, mark_done


def _run(out, name, h):
    """Simulate one completed run: resolve_run_dir's fork, then mark_done."""
    from scripts.train_common import resolve_run_dir

    d = resolve_run_dir(out, name)
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "checkpoints" / "final.pkl").write_bytes(b"w")
    mark_done(d / "checkpoints", h)
    return d


def test_the_skip_check_finds_the_completed_fork(tmp_path):
    """Occupy the base with hash A, then complete hash B -- which forks to r_1,
    where a base-name check can never see it. The fork-aware search must find
    both, and must not become a blanket 'always skip'."""
    out = tmp_path / "runs"
    base = _run(out, "r", "AAA")                  # run #1 writes the base dir
    forked = _run(out, "r", "BBB")                # forks to r_1, marks r_1
    assert (base.name, forked.name) == ("r", "r_1")
    assert find_completed_run(out, "r", "AAA") == base
    assert find_completed_run(out, "r", "BBB") == forked
    assert find_completed_run(out, "r", "CCC") is None


def test_empty_or_unstamped_dir_does_not_count_as_complete(tmp_path):
    out = tmp_path / "runs"
    (out / "r" / "checkpoints").mkdir(parents=True)
    assert find_completed_run(out, "r", "AAA") is None          # empty
    (out / "r" / "checkpoints" / "final.pkl").write_bytes(b"w")
    assert find_completed_run(out, "r", "AAA") is None          # no .run_hash
