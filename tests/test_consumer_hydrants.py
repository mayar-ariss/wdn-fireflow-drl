"""Fire may only be demanded at CONSUMER junctions.

There are no hydrant lists: every consumer (``J-*``) junction is a hydrant site
and a burning one draws the uniform ``fire_flow_per_node_lps``. There are no
per-node fire-flow certificates.

What these tests protect:

* the consumer rule stays identical to the repo's canonical one
  (``scripts.eps.real_junctions``);
* fire flow never lands on an assembly flange (``I-AV-*`` / ``O-AV-*`` /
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
    """No burst may name a non-consumer junction as a hydrant.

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
            for burst in fire.get("bursts") or []:
                n_bursts += 1
                hyd = [str(j) for j in burst.get("hydrant_junction_ids") or []]
                offenders.update(set(hyd) - set(consumer_of(hyd)))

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
def test_every_consumer_is_a_fire_site_at_the_uniform_draw(net: str) -> None:
    """No hydrant list: every consumer junction can burn.

    Over the 5000-scenario train corpus each of Morganfield's 259 consumers
    expects ~19 ignitions, so a junction never ignited means a hydrant list is
    in effect.
    Every burning junction draws the config's one fire_flow_per_node_lps.
    """
    import yaml

    wntr = pytest.importorskip("wntr")
    net_dir = REPO / "data" / "networks" / net
    path = net_dir / "scenarios" / "train" / "scenarios.jsonl"
    if not path.exists():
        pytest.skip(f"{net} train scenarios not generated")
    assert not (net_dir / "hydrants_capacity.json").exists()
    flow = float(yaml.safe_load((net_dir / "scenario_config.yaml").read_text(
        encoding="utf-8"))["fire"]["fire_flow_per_node_lps"])
    consumers = set(_gen().consumer_junctions(
        wntr.network.WaterNetworkModel(str(net_dir / f"{net}.inp")).junction_name_list))

    ignited, draws, step_max = set(), set(), 0.0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            fire = json.loads(line).get("fire") or {}
            for ev in (fire.get("metadata") or {}).get("events") or []:
                ignited.add(str(ev["ignition_junction"]))
            for burst in fire.get("bursts") or []:
                draws.update(round(float(q), 4)
                             for q in (burst.get("requested_lps_by_junction") or {}).values())
                for byj in (burst.get("per_step_requested_lps") or {}).values():
                    step_max = max([step_max, *map(float, byj.values())])
    assert ignited == consumers, (
        f"{len(consumers - ignited)} consumers never ignite, e.g. "
        f"{sorted(consumers - ignited)[:5]}; extra: {sorted(ignited - consumers)[:5]}")
    assert draws == {round(flow, 4)}, f"plateau draws are not uniform {flow}: {sorted(draws)[:6]}"
    # the env injects the per-step profile, so bound it too (ramps may stay below)
    assert step_max <= flow + 1e-6, f"a per-step request {step_max} exceeds {flow}"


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
