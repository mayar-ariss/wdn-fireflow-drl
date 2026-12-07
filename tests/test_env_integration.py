"""End-to-end integration test: multi-discrete decode against real EPANET env.

Does NOT modify EpanetControlEnv. Uses decode_and_apply to set EPANET state,
then steps the env with noop to advance simulation and verify valid outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import core_env
from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    decode_and_apply,
    make_hold_action,
    make_max_action,
)

ROOT = Path(__file__).resolve().parents[1]
_SPECS = ROOT / "data" / "networks" / "morganfield" / "specs"

pytestmark = pytest.mark.skipif(
    not (_SPECS / "action_catalog.json").exists(),
    reason=(
        "morganfield specs not yet generated — run the salhab_data pipeline "
        "and scripts/data/onboard_network.py first"
    ),
)


@pytest.fixture
def env_and_catalog(catalog):
    """Create env + catalog pair, reset env, yield, then close."""
    env = core_env("morganfield", service_pressure_min_m=14.0)
    obs, mask, info = env.reset(seed=42)
    yield env, catalog, obs, mask, info
    env.close()


class TestIntegrationBasic:
    def test_hold_produces_valid_obs(self, env_and_catalog) -> None:
        """All-hold via decode_and_apply, then noop step → valid obs."""
        env, catalog, obs, mask, info = env_and_catalog
        action = make_hold_action(catalog.n_actuators)
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == 0

        # Step with noop to advance simulation
        obs2, reward, done, mask2, info2 = env.step(0)
        assert obs2.shape == obs.shape
        assert not np.any(np.isnan(obs2))
        assert isinstance(reward, (int, float))

    def test_max_action_produces_valid_obs(self, env_and_catalog) -> None:
        """Max-everything via decode_and_apply, then noop step → valid obs."""
        env, catalog, obs, mask, info = env_and_catalog
        action = make_max_action(catalog)
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == catalog.n_actuators

        obs2, reward, done, mask2, info2 = env.step(0)
        assert obs2.shape == obs.shape
        assert not np.any(np.isnan(obs2))

    def test_partial_action(self, env_and_catalog) -> None:
        """Set only some actuators, hold others."""
        env, catalog, obs, mask, info = env_and_catalog
        action = make_hold_action(catalog.n_actuators)
        # Set first pump to 50% speed (index 3)
        action[0] = 3
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == 1

        obs2, reward, done, mask2, info2 = env.step(0)
        assert obs2.shape == obs.shape


class TestMultiStep:
    def test_three_steps_varied_actions(self, env_and_catalog) -> None:
        """Step through 3 timesteps with different action vectors."""
        env, catalog, obs, mask, info = env_and_catalog

        # Step 1: all hold
        action1 = make_hold_action(catalog.n_actuators)
        decode_and_apply(action1, catalog, env)
        obs1, r1, d1, m1, i1 = env.step(0)
        assert not d1

        # Step 2: set all pumps to 75%
        action2 = make_hold_action(catalog.n_actuators)
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PUMP:
                action2[k] = 4  # index 4 = 0.75
        decode_and_apply(action2, catalog, env)
        obs2, r2, d2, m2, i2 = env.step(0)

        # Step 3: max everything
        action3 = make_max_action(catalog)
        decode_and_apply(action3, catalog, env)
        obs3, r3, d3, m3, i3 = env.step(0)

        # All obs should be valid
        for obs_i in [obs1, obs2, obs3]:
            assert not np.any(np.isnan(obs_i))
            assert obs_i.shape == obs.shape


class TestCatalogEnvAgreement:
    def test_actuator_ids_resolve(self, env_and_catalog) -> None:
        """All actuator IDs in the catalog resolve to valid EPANET link indices."""
        env, catalog, obs, mask, info = env_and_catalog
        for aid in catalog.actuator_ids:
            link_idx = int(env._tk.ENgetlinkindex(str(aid)))
            assert link_idx > 0, f"Actuator {aid} not found in EPANET network"
