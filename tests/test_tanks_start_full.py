"""Tanks always start full.

Project rule. A network's ``.inp`` carries ``init_level = max_level``. The
training env must evaluate the same system the design was verified on, so the
env starts tanks at ``max_level`` and refuses any other mode; randomised tank
levels would make the trained-against system differ from the verified one.
"""
from __future__ import annotations

import pytest


def test_non_full_tank_modes_are_refused() -> None:
    """Only 'full' exists; the random/fixed/inp modes must raise, not load silently."""
    from wds.envs.epanet_control import EpanetControlEnv

    for mode in ("random", "fixed", "inp"):
        with pytest.raises(ValueError, match="tanks start full"):     # raised before the INP is read
            EpanetControlEnv(inp_path="unused.inp", initial_tank_mode=mode)
