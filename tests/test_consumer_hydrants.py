"""Where fires can be placed.

There are no hydrant lists: every junction except the start and end nodes of
pump and PRV links is a possible fire site (``wds.fire.chain.hydrant_junctions``),
found from the links, never from ID prefixes. Tanks and reservoirs are not
junctions, so never fire sites. An engine there draws the ISO needed fire flow.
There are no per-node fire-flow certificates.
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

