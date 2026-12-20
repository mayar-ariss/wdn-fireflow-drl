"""Tests for action decode and apply functions."""

from __future__ import annotations

from unittest.mock import MagicMock, call

import numpy as np
from wntr.epanet.util import EN

from wds.envs.catalog import (
    ACTUATOR_TYPE_PRV,
    ACTUATOR_TYPE_PUMP,
    MultiDiscreteActionCatalog,
    decode_and_apply,
    make_max_action,
)


def _mock_env(catalog: MultiDiscreteActionCatalog) -> MagicMock:
    """A mock EpanetControlEnv: link index k+1 for actuator k, identity unit conversion."""
    env = MagicMock()
    env._link_index = {}
    env._pumps_out = {}
    env._tk.ENgetlinkindex.side_effect = lambda tid: catalog.actuator_ids.index(tid) + 1
    env._p_from_si.side_effect = lambda v: v
    return env


def test_max_action_picks_each_actuators_highest_level(catalog: MultiDiscreteActionCatalog) -> None:
    """Hold and padding values are NaN, so this also proves every index is a real level."""
    action = make_max_action(catalog)
    for k in range(catalog.n_actuators):
        assert catalog.values[k, action[k]] == np.nanmax(catalog.values[k]), catalog.actuator_ids[k]


class TestDecodeAndApply:
    def test_all_hold_zero_changes(self, catalog: MultiDiscreteActionCatalog) -> None:
        """All-hold should make zero ENsetlinkvalue calls."""
        env = _mock_env(catalog)
        n_changed = decode_and_apply(np.zeros(catalog.n_actuators, dtype=np.int32), catalog, env)
        assert n_changed == 0
        env._tk.ENsetlinkvalue.assert_not_called()

    def test_pump_and_prv_writes(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Pump: STATUS=1 before SETTING (opening resets SETTING to 1.0). PRV: SETTING
        only (STATUS=OPEN would stop it regulating). Held actuators write nothing."""
        pump = int(np.flatnonzero(catalog.actuator_types == ACTUATOR_TYPE_PUMP)[0])
        prv = int(np.flatnonzero(catalog.actuator_types == ACTUATOR_TYPE_PRV)[-1])
        env = _mock_env(catalog)
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        # lowest valid level (the screen may prune some): a pump speed below the STATUS value 1.0
        for k in (pump, prv):
            action[k] = np.flatnonzero(catalog.valid_mask[k, 1:])[0] + 1
        n_changed = decode_and_apply(action, catalog, env)

        assert n_changed == 2
        assert env._tk.ENsetlinkvalue.call_args_list == [
            call(pump + 1, int(EN.STATUS), 1.0),
            call(pump + 1, int(EN.SETTING), catalog.values[pump, action[pump]]),
            call(prv + 1, int(EN.SETTING), catalog.values[prv, action[prv]]),
        ]
