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


def test_a_day_starts_with_full_tanks(tmp_path) -> None:
    """The model of ``_model`` holds 3 m of its 6 m."""
    from tests.test_derived_specs import _model
    from tests.test_input_checks import _core, _day

    core = _core(tmp_path, _model())
    core.reset_with_scenario(_day())
    levels = core._read_tank_levels()
    core.close()
    assert levels == pytest.approx([6.0], abs=1e-3)
