"""Fire may only be demanded at CONSUMER junctions.

There are no hydrant lists: every consumer (``J-*``) junction is a possible
fire site, and an engine there draws the ISO needed fire flow. There are no
per-node fire-flow certificates.

What these tests protect:

* the consumer rule stays identical to the repo's canonical one
  (``scripts.eps.real_junctions``);
* fire flow and leaks never land on an assembly flange (``I-AV-*`` / ``O-AV-*`` /
  ``I-V-*`` / ``O-V-*`` / ``I-Pump-*``) or an installer split node
  (``MA_*`` / ``MB_*``) -- a footprint without a consumer is a hard failure,
  never a fallback onto flanges;
* scenario generation never consults the hydrant registry.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

NETWORKS = ("morganfield",)


def _gen():
    from scripts.data import generate_scenarios as gs

    return gs


@pytest.mark.parametrize("net", NETWORKS)
def test_consumer_rule_matches_scored_rule(net: str) -> None:
    """consumer_junctions() must agree with scripts.eps.real_junctions()."""
    wntr = pytest.importorskip("wntr")
    from scripts.eps import real_junctions

    inp = REPO / "data" / "networks" / net / f"{net}.inp"
    if not inp.exists():
        pytest.skip(f"{net} not built")
    wn = wntr.network.WaterNetworkModel(str(inp))

    assert _gen().consumer_junctions(wn.junction_name_list) == real_junctions(wn)


def test_consumer_rule_excludes_flanges_and_splits() -> None:
    """Unit-level: the rule is a name test, and it rejects both exclusions."""
    ids = [
        "J-1", "J-207",                       # consumers
        "I-AV-3", "O-AV-3", "I-V-9", "O-V-9",  # assembly flanges
        "I-Pump-2", "O-Pump-2",                # pump flanges
        "MA_P-15", "MB_P-15",                  # installer split nodes
    ]
    assert _gen().consumer_junctions(ids) == ["J-1", "J-207"]


@pytest.mark.parametrize("net", NETWORKS)
def test_shipped_scenarios_put_fire_only_on_consumers(net: str) -> None:
    """No fire flow or leak may land on a non-consumer junction.

    Holds for the shipped scenarios and must keep holding for anything
    regenerated.
    """
    path = REPO / "data" / "networks" / net / "scenarios" / "eval" / "scenarios.jsonl"
    if not path.exists():
        pytest.skip(f"{net} eval scenarios not generated")

    consumer_of = _gen().consumer_junctions
    offenders: set[str] = set()
    n_bursts = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            fire = json.loads(line).get("fire") or {}
            if fire.get("mode") != "bursts":
                continue
            sites = {str(lk["junction"]) for lk in (fire.get("impacts") or {}).get("leaks", [])}
            for burst in fire.get("bursts") or []:
                n_bursts += 1
                sites.update(str(j) for j in burst.get("junction_ids") or [])
                for byj in (burst.get("per_step_requested_lps") or {}).values():
                    sites.update(map(str, byj))
            offenders.update(sites - set(consumer_of(sites)))

    assert n_bursts > 0, "no bursts found to check"
    assert not offenders, (
        f"{net}: {len(offenders)} non-consumer junction(s) carry fire flow, "
        f"e.g. {sorted(offenders)[:5]}"
    )


def test_generator_ignores_the_registry() -> None:
    """The live path must not read hydrant_registry.yaml.

    The guard is on the call site of ``_load_hydrant_registry``, not on the
    function's existence.
    """
    src = (REPO / "scripts" / "data" / "generate_scenarios.py").read_text(
        encoding="utf-8"
    )
    live_calls = [
        line.strip()
        for line in src.splitlines()
        if "_load_hydrant_registry(" in line
        and not line.lstrip().startswith(("#", "*", '"'))
        and "def _load_hydrant_registry" not in line
    ]
    assert not live_calls, f"registry still consulted: {live_calls}"


@pytest.mark.parametrize("net", NETWORKS)
def test_every_fire_site_draws_the_needed_fire_flow(net: str) -> None:
    """Each engine draws the scenario's one ISO needed fire flow, at most
    ``engines`` sites at a time."""
    import yaml

    net_dir = REPO / "data" / "networks" / net
    path = net_dir / "scenarios" / "train" / "scenarios.jsonl"
    if not path.exists():
        pytest.skip(f"{net} train scenarios not generated")
    engines = int(yaml.safe_load((net_dir / "scenario_config.yaml").read_text(
        encoding="utf-8"))["fire"]["chain"]["response"]["engines"])
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            fire = json.loads(line).get("fire") or {}
            nff = float(fire["metadata"]["needed_fire_flow_lps"])
            for burst in fire.get("bursts") or []:
                for byj in (burst.get("per_step_requested_lps") or {}).values():
                    assert len(byj) <= engines
                    assert all(abs(float(q) - nff) < 1e-6 for q in byj.values())


def test_registry_is_optional_for_onboarding() -> None:
    """hydrant_registry.yaml must not be a required onboarding artifact."""
    src = (REPO / "scripts" / "data" / "onboard_network.py").read_text(
        encoding="utf-8"
    )
    start = src.index("required = {")
    block = src[start : src.index("}", start)]
    assert "hydrant_registry.yaml" not in block, (
        "hydrant_registry.yaml is still a required artifact"
    )
