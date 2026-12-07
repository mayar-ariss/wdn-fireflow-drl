"""Tanks always start full.

Project rule. The shipped ``.inp`` carries ``init_level = max_level``. The
training env must evaluate the same system the design was verified on, so the
env's default and every shipped config start tanks at ``max_level`` too;
randomised tank levels would make the trained-against system differ from the
verified one.

``morganfield``, the only shipped network, carries 3 tanks, so it gets the
end-to-end check below as well as the config assertions.
"""
from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

NETWORKS = ("morganfield",)
REPO = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@pytest.mark.parametrize("net", NETWORKS)
def test_network_config_starts_tanks_full(net: str) -> None:
    cfg_path = REPO / "data" / "networks" / net / "configs" / "env.yaml"
    if not cfg_path.exists():
        pytest.skip(f"{cfg_path} not present")
    cfg = _load(cfg_path)
    assert str(cfg.get("initial_tank_mode", "")).strip().lower() == "full", (
        f"{net}: initial_tank_mode must be 'full' (tanks always start full)"
    )


def test_env_default_is_full() -> None:
    """The constructor default must be 'full', not 'inp' or 'random'."""
    import inspect

    from wds.envs.epanet_control import EpanetControlEnv

    default = inspect.signature(EpanetControlEnv.__init__).parameters[
        "initial_tank_mode"
    ].default
    assert str(default).strip().lower() == "full"


def test_non_full_tank_modes_are_refused() -> None:
    """Only 'full' exists; the random/fixed/inp modes must raise, not load silently."""
    from conftest import core_env

    if not (REPO / "data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    for mode in ("random", "fixed", "inp"):
        with pytest.raises(ValueError, match="tanks start full"):
            core_env("morganfield", initial_tank_mode=mode)


def test_morganfield_env_starts_tanks_at_max() -> None:
    """End-to-end: the env-written .inp must carry init_level == max_level.

    Seed-independent -- that is the point of the rule.
    """
    wntr = pytest.importorskip("wntr")

    net = "morganfield"
    inp = REPO / "data" / "networks" / net / f"{net}.inp"
    cfg_path = REPO / "data" / "networks" / net / "configs" / "1_mlp_ppo_small_md.yaml"
    if not inp.exists() or not cfg_path.exists():
        pytest.skip(f"{net} not built")

    import os

    from wds.envs.env import make_env, unwrap_to_epanet
    from scripts.config_loader import load_config

    shipped = wntr.network.WaterNetworkModel(str(inp))
    assert shipped.tank_name_list, "morganfield is expected to ship tanks"

    for seed in (0, 3):
        env = make_env(load_config(str(cfg_path)))
        env.reset(seed=seed)
        base = unwrap_to_epanet(env)
        written = [f for f in os.listdir(base._workdir) if f.endswith(".inp")]
        model = wntr.network.WaterNetworkModel(
            os.path.join(base._workdir, written[0])
        )
        for tid in shipped.tank_name_list:
            tank = model.get_node(tid)
            assert tank.init_level == pytest.approx(tank.max_level, abs=1e-9), (
                f"seed={seed} tank={tid}: init {tank.init_level} != max {tank.max_level}"
            )
