"""Where fires can be placed, and which junctions the band is scored on.

There are no hydrant lists: every junction except the start and end nodes of
pump and PRV links is a possible fire site (``wds.fire.chain.hydrant_junctions``),
found from the links, never from ID prefixes. Tanks and reservoirs are not
junctions, so never fire sites. An engine there draws the ISO needed fire flow.
There are no per-node fire-flow certificates.

The ``J-*`` consumer rule (``scripts.eps.real_junctions``) never admits an
assembly flange (``I-AV-*`` / ``O-AV-*`` / ``I-V-*`` / ``O-V-*`` / ``I-Pump-*``)
or an installer split node (``MA_*`` / ``MB_*``).
"""
from __future__ import annotations


def test_hydrants_exclude_pump_and_prv_ends_by_link_not_name() -> None:
    import wntr

    from wds.fire.chain import hydrant_junctions

    wn = wntr.network.WaterNetworkModel()
    wn.add_reservoir("R", base_head=100.0)
    wn.add_tank("T")
    for j in ("J-1", "J-2", "J-3", "TAP-1", "X", "J-4"):
        wn.add_junction(j)
    wn.add_pump("P", "R", "J-1")                       # J-1: pump end
    wn.add_pipe("p1", "J-1", "J-2")
    wn.add_valve("V", "J-2", "J-3", valve_type="PRV")  # J-2, J-3: PRV ends
    wn.add_valve("F", "J-3", "TAP-1", valve_type="TCV")  # not a PRV: TAP-1 stays
    wn.add_pipe("p2", "TAP-1", "X")
    wn.add_pipe("p3", "X", "T")
    wn.add_pipe("p4", "X", "J-4")
    assert hydrant_junctions(wn) == ["TAP-1", "X", "J-4"]


def test_consumer_rule_excludes_flanges_and_splits() -> None:
    """Unit-level: the rule is a name test, and it rejects both exclusions."""
    from types import SimpleNamespace

    from scripts.eps import real_junctions

    ids = [
        "J-1", "J-207",                       # consumers
        "I-AV-3", "O-AV-3", "I-V-9", "O-V-9",  # assembly flanges
        "I-Pump-2", "O-Pump-2",                # pump flanges
        "MA_P-15", "MB_P-15",                  # installer split nodes
    ]
    assert real_junctions(SimpleNamespace(junction_name_list=ids)) == ["J-1", "J-207"]
