"""Tests for multi-discrete per-actuator masking.

The ``catalog`` fixture is provided by ``tests/conftest.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    ACTUATOR_TYPE_PRV,
    HOLD_INDEX,
    MultiDiscreteActionCatalog,
)
from wds.envs.mask import MultiDiscreteMasker


def _real_levels(catalog: MultiDiscreteActionCatalog, k: int) -> np.ndarray:
    """Indices of actuator k's valid non-hold levels (hold, padding and pruned values are NaN)."""
    return np.flatnonzero(~np.isnan(catalog.values[k]))


def _current_settings(catalog: MultiDiscreteActionCatalog) -> np.ndarray:
    """Every actuator at a middle real level of its grid, so moves both ways exist."""
    return np.array([catalog.values[k, (lv := _real_levels(catalog, k))[len(lv) // 2]]
                     for k in range(catalog.n_actuators)])


def _grid_step(catalog: MultiDiscreteActionCatalog, k: int) -> float:
    return float(np.diff(catalog.values[k, _real_levels(catalog, k)]).min())


class TestDynamicMaskDisabled:
    def test_disabled_returns_static(self, catalog: MultiDiscreteActionCatalog) -> None:
        """When rate limiting is disabled, dynamic mask equals static mask."""
        masker = MultiDiscreteMasker(catalog, {"enabled": False})
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings)
        np.testing.assert_array_equal(mask, catalog.static_valid_mask())


class TestInvalidAlwaysMasked:
    def test_invalid_slots_stay_invalid_during_emergency(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Padding and screen-pruned slots must stay False even during emergency bypass."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.25,
            "valve_max_delta": 15.0,
            "emergency_delta_multiplier": 100.0,
        })
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings, emergency=True)
        assert not mask[~catalog.valid_mask].any()


class TestDeltaConstraint:
    @pytest.mark.parametrize("atype, key", [(ACTUATOR_TYPE_PUMP, "pump_max_delta"),
                                            (ACTUATOR_TYPE_PRV, "valve_max_delta")])
    def test_delta_masking(self, catalog: MultiDiscreteActionCatalog, atype, key) -> None:
        """Levels further than the delta limit from the current setting are masked out."""
        k = int(np.flatnonzero(catalog.actuator_types == atype)[0])
        limit = 1.5 * _grid_step(catalog, k)  # mid-step, clear of float ties
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True, "pump_max_delta": 1e6, "valve_max_delta": 1e6, key: limit})
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings)

        expected = np.abs(catalog.values[k] - settings[k]) <= limit  # NaN slots: False
        expected[HOLD_INDEX] = True
        np.testing.assert_array_equal(mask[k], expected)
        assert 2 < expected.sum() < len(_real_levels(catalog, k)) + 1, "limit must bind both ways"

    def test_delta_zero_freezes_negative_disables(self, catalog: MultiDiscreteActionCatalog) -> None:
        """0.0 = freeze: only hold and the current level pass. A ``delta_limit > 0`` gate
        would make 0.0 silently disable the constraint and leave every head fully open.
        Negative = disabled."""
        settings = _current_settings(catalog)
        masker = MultiDiscreteMasker(catalog, {"enabled": True, "pump_max_delta": 0.0, "valve_max_delta": 0.0})
        masker.reset(settings)
        mask = masker.apply(settings)
        for k in range(catalog.n_actuators):
            current = int(np.flatnonzero(catalog.values[k] == settings[k])[0])
            assert np.flatnonzero(mask[k]).tolist() == [HOLD_INDEX, current], catalog.actuator_ids[k]

        masker = MultiDiscreteMasker(catalog, {"enabled": True, "pump_max_delta": -1.0, "valve_max_delta": -1.0})
        masker.reset(settings)
        np.testing.assert_array_equal(masker.apply(settings), catalog.static_valid_mask())


class TestDwellConstraint:
    def test_dwell_blocks_changes(self, catalog: MultiDiscreteActionCatalog) -> None:
        """After a change, non-hold levels are blocked for dwell_steps."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 1e6,  # unrestricted delta
            "valve_max_delta": 1e6,
            "pump_dwell_steps": 3,
        })
        settings = _current_settings(catalog)
        masker.reset(settings)

        # pump 0 moves to its top level; the first apply registers the change
        changed_settings = settings.copy()
        changed_settings[0] = np.nanmax(catalog.values[0])
        masker.apply(changed_settings)

        mask2 = masker.apply(changed_settings)
        assert mask2[0, HOLD_INDEX]
        # Non-hold non-current levels should be blocked by dwell
        for j in _real_levels(catalog, 0):
            val = float(catalog.values[0, j])
            if abs(val - changed_settings[0]) <= 1e-6:
                continue  # same as current, not subject to dwell
            assert not mask2[0, j], f"Level {val} should be blocked by dwell"


class TestEmergencyBypass:
    def test_emergency_relaxes_delta(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Emergency bypass multiplies delta limits."""
        pumps = np.flatnonzero(catalog.actuator_types == ACTUATOR_TYPE_PUMP)
        limit = 1.5 * _grid_step(catalog, pumps[0])
        span = np.nanmax(catalog.values[pumps]) - np.nanmin(catalog.values[pumps])
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": limit,
            "valve_max_delta": 1e6,
            "emergency_delta_multiplier": span / limit + 1.0,  # relaxed limit covers the whole grid
        })
        settings = _current_settings(catalog)
        masker.reset(settings)

        normal_mask = masker.apply(settings, emergency=False)
        emergency_mask = masker.apply(settings, emergency=True)

        for k in pumps:
            real = _real_levels(catalog, k)
            assert not normal_mask[k, real].all(), "the normal limit must bind"
            assert emergency_mask[k, real].all(), (
                f"All pump levels should be valid in emergency for {catalog.actuator_ids[k]}"
            )
