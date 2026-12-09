"""The scenario corpus must follow the config's own network.

Every scenario-resolving entry point derives the default corpus from the
config's ``env.inp_path``. A default naming a specific network would silently
substitute another network's fires whenever a config carries no
``scenarios.<split>_path``, and because the paired comparison joins by scenario
id it would subtract two different scenarios and report the corpus difference as
a treatment effect.

The network pin cannot catch that when the other network is also shipped, so the
guard has to be about AGREEMENT between the config's network and the corpus, not
about membership.
"""
from __future__ import annotations

from pathlib import Path

import re
import pytest

from scripts import ROOT
from scripts.common import load_config
from wds.paths import resolve_scenario_path

NETS = ("morganfield",)


def _cfg(net: str) -> dict:
    return {"env": {"inp_path": f"data/networks/{net}/{net}.inp"}}


@pytest.mark.parametrize("net", NETS)
@pytest.mark.parametrize("split", ("train", "eval", "stress"))
def test_default_corpus_follows_the_configs_network(net, split):
    """With no scenarios block at all, the corpus is the config's OWN network."""
    p = resolve_scenario_path(_cfg(net), split)
    assert f"networks{Path('/').as_posix()}{net}" in p.as_posix()
    assert p.name == "scenarios.jsonl"
    assert p.parent.name == split


@pytest.mark.parametrize("net", NETS)
def test_directory_form_follows_the_configs_network(net):
    p = resolve_scenario_path(_cfg(net), "eval", filename=None)
    assert p.as_posix().endswith(f"data/networks/{net}/scenarios/eval")


def test_cross_network_path_is_rejected(monkeypatch):
    """An explicit path naming another network raises instead of substituting."""
    import wds.paths as paths

    cfg = _cfg("morganfield")
    cfg["scenarios"] = {
        "eval_path": "data/networks/fountain_run/scenarios/eval/scenarios.jsonl"}
    with pytest.raises(ValueError, match="ships networks"):        # the pin
        resolve_scenario_path(cfg, "eval")
    # widened, as adding a network would: the AGREEMENT check must still refuse
    monkeypatch.setattr(paths, "NETWORKS", paths.NETWORKS | {"fountain_run"})
    with pytest.raises(ValueError, match="points at network 'fountain_run'.*'morganfield'"):
        resolve_scenario_path(cfg, "eval")


def test_explicit_matching_path_is_kept():
    cfg = _cfg("morganfield")
    want = "data/networks/morganfield/scenarios/eval/scenarios.jsonl"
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
def test_every_shipped_run_config_resolves_to_its_own_corpus(cfg_path):
    """No shipped training/eval config may point at a foreign corpus.

    The glob is RECURSIVE and the network is the component after ``networks/``:
    a config in a subfolder of ``configs/`` would make a ``parent.parent.name``
    derivation return ``"configs"``, while a non-recursive glob would stop
    checking it at all. A config pointing at another network's corpus is exactly
    what this guards, so every config under ``configs/`` stays under the guard.
    """
    cfg = load_config(str(cfg_path))
    parts = cfg_path.as_posix().split("/networks/")[-1].split("/")
    net = parts[0]
    for split in ("train", "eval"):
        p = resolve_scenario_path(cfg, split)          # raises on a mismatch
        assert f"/networks/{net}/" in p.as_posix(), (cfg_path, split, p)


def test_pin_accepts_the_shipped_network_and_rejects_foreign():
    from wds.paths import NETWORKS as PINNED, network_name_from_inp
    assert set(PINNED) == set(NETS)
    for name in NETS:
        assert network_name_from_inp(f"data/networks/{name}/{name}.inp") == name
    with pytest.raises(ValueError):
        network_name_from_inp("data/inp/ky10.inp")


# =========================================================================
# design fingerprint -- the paired comparison must be on ONE physical model
# =========================================================================

SHIPPED_INP = "data/networks/morganfield/morganfield.inp"


def _other_design(tmp_path) -> str:
    """The shipped model with one PRV setpoint raised 1 m: same network, another design."""
    import wntr
    wn = wntr.network.WaterNetworkModel(str(ROOT / SHIPPED_INP))
    prv = wn.get_link(wn.valve_name_list[0])
    prv.initial_setting = float(prv.initial_setting) + 1.0
    out = tmp_path / "morganfield.inp"
    wntr.network.io.write_inpfile(wn, str(out))
    return str(out)


def test_design_fingerprint_separates_two_designs_of_one_network(tmp_path):
    """Two designs of one network must not hash alike.

    They are the same network with differently set devices, which is exactly the
    difference the reward fingerprint cannot see.
    """
    from scripts.provenance import design_fingerprint, design_mismatch

    shipped = {"inp_path": SHIPPED_INP}
    a = design_fingerprint(shipped)
    assert a.startswith("inp:")
    assert design_mismatch(a, a) is None

    other = {"inp_path": _other_design(tmp_path)}
    b = design_fingerprint(other)
    assert b.startswith("inp:")
    msg = design_mismatch(a, b)
    assert msg and "DESIGN MISMATCH" in msg


def test_design_fingerprint_reports_unverifiable_rather_than_failing():
    """An absent stamp says the check could not run, which is not a match."""
    from scripts.provenance import design_fingerprint, design_mismatch

    assert design_fingerprint({}) == "missing"
    assert design_fingerprint({"inp_path": "data/inp/not_a_real_file.inp"}
                              ).startswith("absent:")
    msg = design_mismatch("inp:abc", None)
    assert msg and "UNVERIFIED" in msg


def test_reward_fingerprint_cannot_see_the_design(tmp_path):
    """Why the design stamp has to exist: the reward stamp is blind to it."""
    from scripts.provenance import design_fingerprint, reward_fingerprint

    base = {"in_band_bonus_weight": 1.0, "hinge_cap_m": 25.0}
    one = dict(base, inp_path=_other_design(tmp_path))
    two = dict(base, inp_path=SHIPPED_INP)
    assert reward_fingerprint(one) == reward_fingerprint(two)      # blind
    assert design_fingerprint(one) != design_fingerprint(two)      # not blind


# =========================================================================
# the sign test must carry its counts, its tie fraction and its DIRECTION
# =========================================================================

def test_sign_test_reports_counts_ties_and_direction():
    """A bare two-sided binomial p cannot be read; the block must be self-describing.

    Uses 126 wins / 65 losses / 109 ties, a shape where the two tie conventions
    are BOTH significant at 1 % and point in OPPOSITE directions. Both
    statements are true and they answer different questions: given the policy
    deviated, was it better (yes), and on a scenario drawn at random, does it
    win (no).
    """
    import numpy as np

    from scripts.paired_stats import sign_test_p

    wins, losses, ties = 126, 65, 109
    n = wins + losses + ties
    p_uncond = sign_test_p(wins, n)                 # ties counted as losses
    p_cond = sign_test_p(wins, wins + losses)       # ties excluded

    assert p_uncond < 0.05 and wins < n - wins, "unconditional test runs AGAINST"
    assert p_cond < 0.05 and wins > losses, "conditional test runs FOR"
    # the exhibit: same data, both significant, opposite directions
    assert p_uncond < 0.01 and p_cond < 0.01

    # and the reporting block must expose enough to tell them apart.
    # CHECKED ON THE OUTPUT, not on the source text: a grep over
    # `inspect.getsource(paired_vs_do_nothing)` passes only while the statistic
    # is INLINED there and breaks on a refactor that changes nothing about the
    # artifact. Asserting the emitted keys is both stronger (a mention is not an
    # emission) and refactor-proof.
    from scripts.eval_policy import paired_vs_do_nothing
    from scripts.paired_stats import paired_delta_stats

    stats = paired_delta_stats([1.0] * wins + [-1.0] * losses + [0.0] * ties)
    for field in ("wins", "losses", "ties", "tie_fraction",
                  "sign_test_direction", "sign_test_p_ties_excluded"):
        assert field in stats, f"paired block does not report {field}"
    assert (stats["wins"], stats["losses"], stats["ties"]) == (wins, losses, ties)
    assert stats["sign_test_direction"] == "against"
    assert stats["sign_test_direction_ties_excluded"] == "for"
    assert stats["sign_test_p"] == p_uncond and stats["sign_test_p_ties_excluded"] == p_cond

    # and `paired_vs_do_nothing` must route its two blocks through it
    import inspect
    assert "paired_delta_stats" in inspect.getsource(paired_vs_do_nothing)
