"""Tests for action decode and apply functions."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    ACTUATOR_TYPE_PRV,
    MultiDiscreteActionCatalog,
)
from wds.envs.catalog import (
    decode_and_apply,
    make_hold_action,
    make_max_action,
)


def _mock_env(catalog: MultiDiscreteActionCatalog) -> MagicMock:
    """Create a mock EpanetControlEnv with the EPANET toolkit interface."""
    env = MagicMock()
    env._link_index = {}
    # ENgetlinkindex returns a deterministic index based on the target ID
    env._tk.ENgetlinkindex.side_effect = lambda tid: hash(tid) % 1000
    return env


class TestMakeHoldAction:
    def test_shape(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = make_hold_action(catalog.n_actuators)
        assert action.shape == (catalog.n_actuators,)

    def test_all_zeros(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = make_hold_action(catalog.n_actuators)
        assert (action == 0).all()

    def test_dtype(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = make_hold_action(catalog.n_actuators)
        assert action.dtype == np.int32


class TestMakeMaxAction:
    def test_shape(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = make_max_action(catalog)
        assert action.shape == (catalog.n_actuators,)

    def test_pump_max_speed(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Pumps should be set to their last real level (max speed = 1.0)."""
        action = make_max_action(catalog)
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PUMP:
                idx = int(action[k])
                val = float(catalog.values[k, idx])
                assert val == 1.0, f"Pump {catalog.actuator_ids[k]} should be max speed"

    def test_prv_max_setpoint(self, catalog: MultiDiscreteActionCatalog) -> None:
        """PRV should be at maximum setpoint (80.0)."""
        action = make_max_action(catalog)
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PRV:
                idx = int(action[k])
                val = float(catalog.values[k, idx])
                assert val == 80.0, f"PRV {catalog.actuator_ids[k]} should be setpoint=80.0"

    def test_all_valid(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Max action should only use valid indices."""
        action = make_max_action(catalog)
        for k in range(catalog.n_actuators):
            assert catalog.valid_mask[k, action[k]], f"Invalid index for {catalog.actuator_ids[k]}"


class TestDecodeAndApply:
    def test_all_hold_zero_changes(self, catalog: MultiDiscreteActionCatalog) -> None:
        """All-hold should make zero ENsetlinkvalue calls."""
        env = _mock_env(catalog)
        action = make_hold_action(catalog.n_actuators)
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == 0
        env._tk.ENsetlinkvalue.assert_not_called()

    def test_known_pump_action(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Setting one pump to max speed makes correct EPANET calls."""
        env = _mock_env(catalog)
        action = make_hold_action(catalog.n_actuators)
        action[0] = 5  # max pump speed (index 5 = 1.0)
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == 1
        # Pump set calls: STATUS=1.0 then SETTING=1.0
        assert env._tk.ENsetlinkvalue.call_count == 2

    def test_max_action_changes_all(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Max action should change every actuator."""
        env = _mock_env(catalog)
        action = make_max_action(catalog)
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == catalog.n_actuators

    def test_padding_raises(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Padding index should raise ValueError."""
        env = _mock_env(catalog)
        action = make_hold_action(catalog.n_actuators)
        action[0] = 6  # padding for pump (only 6 real levels: 0-5)
        with pytest.raises(ValueError, match="padding"):
            decode_and_apply(action, catalog, env)

    def test_pump_off_status_zero(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Setting pump speed=0 should set STATUS=0 then SETTING=0."""
        env = _mock_env(catalog)
        action = make_hold_action(catalog.n_actuators)
        action[0] = 1  # index 1 = speed 0.0 (pump off)

        decode_and_apply(action, catalog, env)

        calls = env._tk.ENsetlinkvalue.call_args_list
        # Should have STATUS=0.0, SETTING=0.0 for the pump
        assert len(calls) == 2
        # First call: STATUS=0.0
        assert calls[0][0][2] == 0.0
        # Second call: SETTING=0.0
        assert calls[1][0][2] == 0.0

    def test_mixed_action(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Mix of hold and non-hold actions."""
        env = _mock_env(catalog)
        action = make_hold_action(catalog.n_actuators)
        # Set first pump to speed 0.5 (index 3)
        action[0] = 3
        # Set last actuator (a PRV) to some setpoint
        action[-1] = 5  # PRV index 5 = setpoint 50.0
        n_changed = decode_and_apply(action, catalog, env)
        assert n_changed == 2
