"""Fire may only be demanded at CONSUMER junctions.

There are no hydrant lists: every consumer (``J-*``) junction is a possible
fire site, and an engine there draws the ISO needed fire flow. There are no
per-node fire-flow certificates.

The consumer rule is the repo's one rule (``scripts.eps.real_junctions``): it
never admits an assembly flange (``I-AV-*`` / ``O-AV-*`` / ``I-V-*`` / ``O-V-*`` /
``I-Pump-*``) or an installer split node (``MA_*`` / ``MB_*``).
"""
from __future__ import annotations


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
