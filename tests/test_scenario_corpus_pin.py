"""The scenario corpus must follow the config's own network.

Every scenario-resolving entry point derives the default corpus from the
config's ``env.inp_path``. A default naming a specific network would silently
substitute another network's fires whenever a config carries no
``scenarios.<split>_path``, and because the paired comparison joins by scenario
id it would subtract two different scenarios and report the corpus difference as
a treatment effect.

The guard is about AGREEMENT between the config's network and the corpus.
"""
from __future__ import annotations

import re
import pytest

from scripts import ROOT
from scripts.common import load_config
from wds.paths import resolve_scenario_path


def _cfg(net: str) -> dict:
    return {"env": {"inp_path": f"data/networks/{net}/{net}.inp"}}


@pytest.mark.parametrize("split", ("train", "val", "eval", "stress"))
def test_default_corpus_follows_the_configs_network(split):
    """With no scenarios block at all, the corpus is the config's OWN network."""
    net = "net_a"
    p = resolve_scenario_path(_cfg(net), split)
    assert p == ROOT / f"data/networks/{net}/scenarios/{split}/scenarios.jsonl"
    assert resolve_scenario_path(_cfg(net), split, filename=None) == p.parent


def test_cross_network_path_is_rejected():
    """An explicit path naming another network raises instead of substituting."""
    cfg = _cfg("net_a")
    cfg["scenarios"] = {
        "eval_path": "data/networks/net_b/scenarios/eval/scenarios.jsonl"}
    with pytest.raises(ValueError, match="points at network 'net_b'.*'net_a'"):
        resolve_scenario_path(cfg, "eval")


def test_explicit_matching_path_is_kept():
    cfg = _cfg("net_a")
    want = "data/networks/net_a/scenarios/eval/scenarios.jsonl"
    cfg["scenarios"] = {"eval_path": want}
    assert resolve_scenario_path(cfg, "eval") == ROOT / want


def test_config_without_a_network_raises():
    with pytest.raises(ValueError, match="inp_path"):
        resolve_scenario_path({}, "eval")


def _is_run_config(path) -> bool:
    """A RUN config, as opposed to an include FRAGMENT.

    A list of fragment NAMES (``env_hinge.yaml``, ...) would break
    whenever a fragment is added under a new name: the test would fail on a file
    it was never meant to check, a false alarm in the guard that exists to catch
    real corpus mismatches. A fragment is precisely a file with no ``env``
    block, because `resolve_scenario_path` derives the network from
    ``env.inp_path`` and has nothing to work with otherwise.

    Detected on the RAW TEXT rather than by parsing: a run config's ``env``
    arrives as ``env: !include env_hinge.yaml`` and ``yaml.safe_load`` rejects the
    unknown tag, so parsing would classify every real config as a fragment.
    """
    txt = path.read_text(encoding="utf-8")
    return re.search(r"^env\s*:", txt, re.M) is not None


@pytest.mark.parametrize(
    "cfg_path",
    sorted(p for p in (ROOT / "data" / "networks").glob("*/configs/**/*.yaml")
           if _is_run_config(p)))
def test_every_run_config_resolves_to_its_own_corpus(cfg_path):
    """No training/eval config under data/networks/ may point at a foreign corpus.

    The glob is RECURSIVE and the network is the component after ``networks/``:
    a config in a subfolder of ``configs/`` would make a ``parent.parent.name``
    derivation return ``"configs"``, while a non-recursive glob would stop
    checking it at all. A config pointing at another network's corpus is exactly
    what this guards, so every config under ``configs/`` stays under the guard.
    """
    cfg = load_config(str(cfg_path))
    parts = cfg_path.as_posix().split("/networks/")[-1].split("/")
    net = parts[0]
    for split in ("train", "val", "eval"):
        p = resolve_scenario_path(cfg, split)          # raises on a mismatch
        assert f"/networks/{net}/" in p.as_posix(), (cfg_path, split, p)


# =========================================================================
# design fingerprint -- the paired comparison must be on ONE physical model
# =========================================================================

def test_design_fingerprint_reports_unverifiable_rather_than_failing():
    """An absent stamp says the check could not run, which is not a match."""
    from scripts.provenance import design_fingerprint, design_mismatch

    assert design_fingerprint({}) == "missing"
    assert design_fingerprint({"inp_path": "data/inp/not_a_real_file.inp"}
                              ).startswith("absent:")
    msg = design_mismatch("inp:abc", None)
    assert msg and "UNVERIFIED" in msg


# =========================================================================
# the sign test must carry its counts, its tie fraction and its DIRECTION
# =========================================================================

def test_sign_test_reports_counts_ties_and_direction():
    """A bare two-sided binomial p cannot be read; the block must be self-describing."""
    from scripts.paired_stats import paired_delta_stats, sign_test_p

    wins, losses, ties = 126, 65, 109
    stats = paired_delta_stats([1.0] * wins + [-1.0] * losses + [0.0] * ties)
    assert (stats["wins"], stats["losses"], stats["ties"]) == (wins, losses, ties)
    assert stats["tie_fraction"] == pytest.approx(ties / 300)
    assert stats["win_rate"] == pytest.approx(wins / 300)       # over all days, ties included
    assert stats["sign_test_direction"] == "for"
    assert stats["sign_test_p"] == sign_test_p(wins, wins + losses) < 0.01


def test_a_policy_that_never_loses_is_not_called_worse():
    """Do-nothing keeps most days in band, where the best policy can only tie."""
    from scripts.analysis.run_health import verdict
    from scripts.paired_stats import paired_delta_stats

    stats = paired_delta_stats([10.0] * 30 + [0.0] * 270)
    assert stats["sign_test_direction"] == "for" and stats["sign_test_p"] < 0.01
    assert verdict(stats) == "CROSSED (mean and sign test agree)"
    # nothing but ties: no direction and no p-value
    flat = paired_delta_stats([0.0] * 10)
    assert flat["sign_test_direction"] == "tie" and flat["sign_test_p"] != flat["sign_test_p"]
    # a mean carried by a few big days is still called out
    assert "sign test is AGAINST" in verdict(paired_delta_stats([100.0] * 20 + [-0.1] * 60))
