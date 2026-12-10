"""The shipped scenario corpus is what its config generates, and files derived
from a corpus are joined only to that corpus."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
import yaml

from scripts import ROOT
from wds.scenarios.library import load_scenarios, load_stamped, scenario_list_hash

CONFIG = ROOT / "data/networks/morganfield/scenario_config.yaml"
SHIPPED = ROOT / "data/networks/morganfield/scenarios"


def test_a_file_derived_from_another_corpus_is_refused(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({"corpus_hash": "sha256:old", "scenarios": {"train_00000": {"died": True}}}))
    assert load_stamped(p, "sha256:old")["scenarios"]
    with pytest.raises(ValueError, match="rebuild it"):
        load_stamped(p, "sha256:new")
    p.write_text(json.dumps({"train_00000": {"died": True}}))      # unstamped: refused too
    with pytest.raises(ValueError):
        load_stamped(p, "sha256:new")


@pytest.mark.slow
def test_shipped_corpus_is_what_the_config_generates(tmp_path):
    from scripts.data.generate_scenarios import config_hash

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    stamp = json.loads((SHIPPED / "corpus.json").read_text(encoding="utf-8"))
    assert stamp["config_hash"] == config_hash(cfg), (
        "scenario_config.yaml changed since the corpus was generated: regenerate it")
    assert stamp["splits"]["train"]["corpus_hash"] == scenario_list_hash(load_scenarios(SHIPPED / "train"))

    # eval and stress run the same code as train in minutes; train's seeds are its own
    cfg["generation"]["n_train"] = 0
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    subprocess.run([sys.executable, "scripts/data/generate_scenarios.py", "--config", str(tmp_path / "cfg.yaml"),
                    "--output-dir", str(tmp_path / "out")], cwd=ROOT, check=True, capture_output=True)
    for split in ("eval", "stress"):
        for name in ("scenarios.jsonl", "fire_manifest.csv", "scenario_severity.json"):
            assert (tmp_path / "out" / split / name).read_bytes() == (SHIPPED / split / name).read_bytes(), \
                f"{split}/{name} no longer reproduces from the config"
