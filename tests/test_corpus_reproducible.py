"""Files derived from a corpus are joined only to that corpus."""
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
