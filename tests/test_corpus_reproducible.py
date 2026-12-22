"""A corpus's splits hold different fires, and files derived from it are joined only to it."""
from __future__ import annotations

import json

import pytest

from wds.scenarios.library import load_stamped


def test_a_file_derived_from_another_corpus_is_refused(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"corpus_hash": "sha256:old", "scenarios": {"train_00000": {"died": True}}}))
    assert load_stamped(p, "sha256:old")["scenarios"]
    with pytest.raises(ValueError, match="rebuild it"):
        load_stamped(p, "sha256:new")
    p.write_text(json.dumps({"train_00000": {"died": True}}))      # unstamped: refused too
    with pytest.raises(ValueError):
        load_stamped(p, "sha256:new")


def test_a_split_that_would_repeat_another_splits_fires_is_refused(tmp_path, monkeypatch):
    """Train scenario 10,000 would have the seed of eval scenario 0."""
    from scripts.data import generate_scenarios as gs

    starts = sorted(gs.SPLIT_SEED_OFFSET.values())
    assert min(b - a for a, b in zip(starts, starts[1:])) == gs.MAX_SPLIT
    cfg = tmp_path / "c.yaml"
    monkeypatch.setattr("sys.argv", ["generate_scenarios.py", "--config", str(cfg)])
    for n, error in ((10_001, "repeats another split's fires"), (10_000, "INP not found")):
        cfg.write_text(json.dumps({"inp_path": "no.inp", "episode": {},
                                   "generation": {"n_train": n, "n_val": 1, "n_eval": 1, "n_stress": 0}}))
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            gs.main()


def test_a_filter_without_its_severity_file_is_refused(tmp_path):
    from scripts.train_common import apply_sampling

    cfg = {"env": {"inp_path": "data/networks/n/n.inp"},
           "scenarios": {"train_path": str(tmp_path / "scenarios.jsonl"), "sampling": {"exclude_conveyance_limited": True}}}
    with pytest.raises(FileNotFoundError, match="scenario_severity.json"):
        apply_sampling(cfg, [], {}, "rescuable")
