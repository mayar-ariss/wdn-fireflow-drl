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


def test_morganfield_env_starts_tanks_at_max() -> None:
    """End-to-end: the env-written .inp must carry init_level == max_level.

    Seed-independent -- that is the point of the rule.
    """
    net = "morganfield"
    inp = REPO / "data" / "networks" / net / f"{net}.inp"
    cfg_path = REPO / "data" / "networks" / net / "configs" / "h1_bar.yaml"

    import os

    from wds.envs.env import make_env
    from scripts.config_loader import load_config

    shipped = wntr.network.WaterNetworkModel(str(inp))
    assert shipped.tank_name_list, "morganfield is expected to ship tanks"

    for seed in (0, 3):
        env = make_env(load_config(str(cfg_path)))
        env.reset(seed=seed)
        base = env.core
        written = [f for f in os.listdir(base._workdir) if f.endswith(".inp")]
        model = wntr.network.WaterNetworkModel(
            os.path.join(base._workdir, written[0])
        )
        for tid in shipped.tank_name_list:
            tank = model.get_node(tid)
            assert tank.init_level == pytest.approx(tank.max_level, abs=1e-9), (
                f"seed={seed} tank={tid}: init {tank.init_level} != max {tank.max_level}"
            )
