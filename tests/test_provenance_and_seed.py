"""Provenance and seed pins.

Each test guards against a run or an artifact misrepresenting what produced
it. The common shape: an input that changes the result while changing nothing
the tooling looks at.
"""
from __future__ import annotations

import json

import pytest

from scripts.common import apply_seed_override
from scripts.provenance import provenance_drift

NET = "net_a"


# ---------------------------------------------------------------------------
# 1. --seed must produce an independent run
# ---------------------------------------------------------------------------

def _cfg_pinning_a_seed():
    return {"seed": 42, "collection": {"scenario_seed": 242}, "run": {"name": "arm_e12_s42"}}


def _cfg_pinning_nothing():
    return {"seed": 42, "collection": {}, "run": {"name": "arm"}}


@pytest.mark.parametrize("factory", [_cfg_pinning_a_seed, _cfg_pinning_nothing])
def test_seed_override_varies_hash_and_name(factory, tmp_path):
    """Every distinct --seed yields a distinct hashed config AND a distinct run name.

    Otherwise a config pinning ``scenario_seed`` gets ONE ``train_hash`` for every
    seed, so the skip check finds the first seed's run and the second
    seed silently no-ops; and a config pinning neither varies the hash but not
    the NAME, so ``resolve_run_dir`` forks to ``<name>_1``.
    """
    from argparse import Namespace

    from scripts.train_common import prepare_run

    hashes, names = set(), set()
    for seed in (42, 7, 13, 21):
        cfg = factory()
        cfg.update(env={"inp_path": f"data/networks/{NET}/{NET}.inp", "spec_dir": f"data/networks/{NET}/specs"})
        cfg["run"]["output_dir"] = str(tmp_path)
        name, master, _out, train_hash = prepare_run(cfg, Namespace(seed=seed, force=False), "default")
        assert master == seed
        hashes.add(train_hash)
        names.add(name)
    assert len(hashes) == 4, "seeds must not collide on train_hash"
    assert len(names) == 4, "seeds must not collide on the run directory name"


def test_a_file_rebuilt_in_place_changes_every_skip_key_that_reads_it(tiny_cfg, tmp_path, monkeypatch):
    """A config names files by path, so without their contents in the key a rebuilt
    model or corpus reads as up-to-date and pairs with results of the old one."""
    import copy
    from argparse import Namespace
    from pathlib import Path

    from scripts import eval_baselines, eval_policy
    from scripts.train_common import prepare_run

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "final.pkl").write_bytes(b"")
    (tmp_path / "run_spec.json").write_text(json.dumps({"config": tiny_cfg}))
    (tmp_path / "cfg.yaml").write_text(json.dumps(tiny_cfg))       # JSON is YAML
    seen = []
    for mod in (eval_baselines, eval_policy):
        monkeypatch.setattr(mod, "should_skip", lambda out, key, label="": seen.append(key) or True)

    def keys():
        seen.clear()
        eval_baselines.main(["--config", str(tmp_path / "cfg.yaml")])
        eval_policy.main(["--run-dir", str(tmp_path)])
        return (prepare_run(copy.deepcopy(tiny_cfg), Namespace(seed=None, force=True), "x")[3], *seen)

    before = keys()
    assert keys() == before
    env, scen = tiny_cfg["env"], tiny_cfg["scenarios"]
    for path, (train, bar, policy) in {env["inp_path"]: (1, 1, 1), env["customer_junctions_path"]: (1, 1, 1),
                                       tiny_cfg["action_space"]["catalog_path"]: (1, 1, 0),   # a run keeps its own
                                       scen["train_path"]: (1, 0, 0), scen["eval_path"]: (0, 1, 1)}.items():
        old = Path(path).read_bytes()
        Path(path).write_bytes(old + b"\n")
        assert [a != b for a, b in zip(before, keys())] == [bool(train), bool(bar), bool(policy)], path
        Path(path).write_bytes(old)


def test_seed_override_is_a_noop_without_a_seed():
    """No ``--seed`` must leave the config and the run name byte-identical.

    This keeps the no-flag ``train_hash`` stable, so a run directory built
    without ``--seed`` stays skip-eligible.
    """
    cfg = _cfg_pinning_a_seed()
    before = json.dumps(cfg, sort_keys=True)
    name, master = apply_seed_override(cfg, None, "default")
    assert name == "arm_e12_s42"
    assert master == 42
    assert json.dumps(cfg, sort_keys=True) == before


def test_seed_override_suffixes_unless_the_pinned_seed_already_matches():
    """``endswith`` alone is not enough to decide the override is a no-op.

    ``arm_e12_s42`` pins ``scenario_seed 242``, so ``--seed 42`` DOES change the run
    while the name claims otherwise. The suffix is skipped only when the pinned
    seed already equals the override, so applying the same seed twice does not
    double-suffix.
    """
    cfg = _cfg_pinning_a_seed()
    assert apply_seed_override(cfg, 42, "default")[0] == "arm_e12_s42_s42"
    assert apply_seed_override(cfg, 42, "default")[0] == "arm_e12_s42_s42"


# ---------------------------------------------------------------------------
# 2 + 3. design and corpus identity, stamped and compared
# ---------------------------------------------------------------------------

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
    # an evaluation reads one split: the others are not reported as unchecked
    rec["eval_corpus_hash"] = "sha256:e"
    assert "NOT RUN" in provenance_drift(rec, cur)[0]
    assert provenance_drift({**rec, "val_corpus_hash": "sha256:v"}, {**cur, "eval_corpus_hash": "sha256:e"}, splits=("eval",)) == []
    assert "CORPUS DRIFT (eval)" in provenance_drift(rec, {**cur, "eval_corpus_hash": "sha256:f"}, splits=("eval",))[0]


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


# ---------------------------------------------------------------------------
# 6. the smaller ones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [None, 0, "auto"])
def test_the_number_of_envs_must_be_written_down(width):
    from types import SimpleNamespace

    from scripts.train_common import apply_cli_overrides

    with pytest.raises(ValueError, match="num_envs"):
        apply_cli_overrides({"collection": {"num_envs": width}}, SimpleNamespace(num_envs=None, max_env_steps=None))
    cfg = apply_cli_overrides({"collection": {"num_envs": width}}, SimpleNamespace(num_envs=3, max_env_steps=None))
    assert cfg["collection"]["num_envs"] == 3


def test_only_code_counts_as_an_uncommitted_change(tmp_path, monkeypatch):
    import subprocess

    from scripts import provenance

    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],   # noqa: E731
                                    check=True, capture_output=True)
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    (tmp_path / "rl").mkdir()
    for name in ("rl/a.py", "paper.pdf"):
        (tmp_path / name).write_text("1")
    git("init")
    git("add", "-A")
    git("commit", "-m", "x")
    (tmp_path / "paper.pdf").write_text("2")
    assert provenance.git_state()["uncommitted_changes"] is False
    (tmp_path / "rl" / "new.py").write_text("1")
    assert provenance.git_state()["uncommitted_changes"] is True
