"""Tanks always start full.

Project rule. The shipped ``.inp`` carries ``init_level = max_level``. The
training env must evaluate the same system the design was verified on, so the
env starts tanks at ``max_level`` and refuses any other mode; randomised tank
levels would make the trained-against system differ from the verified one.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import wntr

REPO = Path(__file__).resolve().parents[1]


def test_non_full_tank_modes_are_refused() -> None:
    """Only 'full' exists; the random/fixed/inp modes must raise, not load silently."""
    from conftest import core_env

    for mode in ("random", "fixed", "inp"):
        with pytest.raises(ValueError, match="tanks start full"):
            core_env("morganfield", initial_tank_mode=mode)


def test_env_starts_tanks_at_max_whatever_the_inp_says(tmp_path) -> None:
    """On a copy whose tanks start at min_level, the env-written .inp must still
    carry init_level == max_level. The shipped .inp already starts them full, so
    on it a copy-through would pass too."""
    from conftest import core_env

    lines = (REPO / "data/networks/morganfield/morganfield.inp").read_text(encoding="utf-8").splitlines()
    for i in range(lines.index("[TANKS]") + 1, len(lines)):
        tok = lines[i].split()
        if not tok or tok[0].startswith("["):
            break
        if not tok[0].startswith(";"):
            tok[2] = tok[3]  # Init Level := Min Level
            lines[i] = " ".join(tok)
    low = tmp_path / "morganfield_low_tanks.inp"
    low.write_text("\n".join(lines) + "\n", encoding="utf-8")
    copy = wntr.network.WaterNetworkModel(str(low))
    assert copy.tank_name_list, "morganfield is expected to ship tanks"
    for tid in copy.tank_name_list:
        assert copy.get_node(tid).init_level < copy.get_node(tid).max_level - 1.0, tid

    env = core_env("morganfield", inp_path=str(low))
    try:
        env.reset()
        model = wntr.network.WaterNetworkModel(env._tmp_inp)
        for tid in copy.tank_name_list:
            tank = model.get_node(tid)
            assert tank.init_level == pytest.approx(tank.max_level, abs=1e-9), (
                f"tank={tid}: init {tank.init_level} != max {tank.max_level}")
    finally:
        env.close()
