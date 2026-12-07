"""Tests for multi-discrete per-actuator masking.

The ``catalog`` fixture is provided by ``tests/conftest.py``.
"""

from __future__ import annotations

import numpy as np

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    ACTUATOR_TYPE_PRV,
    HOLD_INDEX,
    MultiDiscreteActionCatalog,
)
from wds.envs.mask import MultiDiscreteMasker


def _current_settings(catalog: MultiDiscreteActionCatalog) -> np.ndarray:
    """Create plausible current settings: pumps at 0.5, PRV at 40.0."""
    return np.where(catalog.actuator_types == ACTUATOR_TYPE_PUMP, 0.5, 40.0)


class TestStaticMask:
    def test_equals_valid_mask(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Shape, hold and padding of ``valid_mask`` itself are pinned in test_catalog_md.py."""
        np.testing.assert_array_equal(catalog.static_valid_mask(), catalog.valid_mask)


class TestDynamicMaskDisabled:
    def test_disabled_returns_static(self, catalog: MultiDiscreteActionCatalog) -> None:
        """When rate limiting is disabled, dynamic mask equals static mask."""
        masker = MultiDiscreteMasker(catalog, {"enabled": False})
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings)
        np.testing.assert_array_equal(mask, catalog.static_valid_mask())


class TestDynamicMaskShape:
    def test_shape(self, catalog: MultiDiscreteActionCatalog) -> None:
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.25,
            "valve_max_delta": 15.0,
        })
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings)
        assert mask.shape == (catalog.n_actuators, catalog.max_levels)


class TestHoldNeverMasked:
    def test_hold_valid_under_rate_limit(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Hold (index 0) must be valid even under rate limiting."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.01,  # very restrictive
            "valve_max_delta": 0.01,
        })
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings)
        assert mask[:, HOLD_INDEX].all()


class TestPaddingAlwaysMasked:
    def test_padding_invalid_during_emergency(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Padding slots must stay False even during emergency bypass."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.25,
            "valve_max_delta": 15.0,
            "emergency_bypass_head_m": 50.0,
            "emergency_delta_multiplier": 100.0,
        })
        settings = _current_settings(catalog)
        masker.reset(settings)
        mask = masker.apply(settings, emergency=True)
        for k in range(catalog.n_actuators):
            n_real = int(catalog.action_nvec[k])
            if n_real < catalog.max_levels:
                assert not mask[k, n_real:].any(), (
                    f"Padding should be False for {catalog.actuator_ids[k]} even in emergency"
                )


class TestDeltaConstraint:
    def test_pump_delta_masking(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Pump levels beyond delta limit are masked out."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.25,
            "valve_max_delta": 100.0,  # unrestricted valves
        })
        settings = _current_settings(catalog)  # pumps at 0.5
        masker.reset(settings)
        mask = masker.apply(settings)

        # For first pump (at 0.5), only levels within ±0.25 should be valid:
        # hold(0), 0.25(idx=2), 0.5(idx=3), 0.75(idx=4) → valid
        # 0.0(idx=1), 1.0(idx=5) → masked out
        first_pump = 0
        assert mask[first_pump, HOLD_INDEX]  # hold always valid
        assert not mask[first_pump, 1]       # 0.0 → delta=0.5 > 0.25
        assert mask[first_pump, 2]           # 0.25 → delta=0.25 ≤ 0.25
        assert mask[first_pump, 3]           # 0.5 → delta=0.0 (same as current)
        assert mask[first_pump, 4]           # 0.75 → delta=0.25 ≤ 0.25
        assert not mask[first_pump, 5]       # 1.0 → delta=0.5 > 0.25

    def test_valve_delta_masking(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Valve levels beyond delta limit are masked out."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 100.0,
            "valve_max_delta": 10.0,
        })
        settings = _current_settings(catalog)  # PRVs at 40.0
        masker.reset(settings)
        mask = masker.apply(settings)

        # First PRV, at 40.0 with valve_max_delta=10.0: valid levels are 30.0-50.0 (within ±10.0)
        prv_k = int(np.flatnonzero(catalog.actuator_types == ACTUATOR_TYPE_PRV)[0])
        for j in range(1, int(catalog.action_nvec[prv_k])):
            val = float(catalog.values[prv_k, j])
            delta = abs(val - 40.0)
            assert mask[prv_k, j] == (delta <= 10.0), f"Level {val}: delta {delta} vs limit 10.0"


class TestDwellConstraint:
    def test_dwell_blocks_changes(self, catalog: MultiDiscreteActionCatalog) -> None:
        """After a change, non-hold levels are blocked for dwell_steps."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 1.0,  # unrestricted delta
            "valve_max_delta": 100.0,
            "pump_dwell_steps": 3,
        })
        # Start at 0.5
        settings = _current_settings(catalog)
        masker.reset(settings)

        # Simulate a change: pump 0 moves to 0.75
        changed_settings = settings.copy()
        changed_settings[0] = 0.75
        mask = masker.apply(changed_settings)

        # After the change, dwell counter resets to 0.
        # Next apply should block non-hold levels for pump 0
        mask2 = masker.apply(changed_settings)
        # Hold must still be valid
        assert mask2[0, HOLD_INDEX]
        # Non-hold non-current levels should be blocked by dwell
        for j in range(1, int(catalog.action_nvec[0])):
            val = float(catalog.values[0, j])
            if abs(val - 0.75) <= 1e-6:
                continue  # same as current, not subject to dwell
            assert not mask2[0, j], f"Level {val} should be blocked by dwell"


class TestEmergencyBypass:
    def test_emergency_relaxes_delta(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Emergency bypass multiplies delta limits."""
        masker = MultiDiscreteMasker(catalog, {
            "enabled": True,
            "pump_max_delta": 0.25,
            "valve_max_delta": 10.0,
            "emergency_delta_multiplier": 4.0,
        })
        settings = _current_settings(catalog)  # pumps at 0.5
        masker.reset(settings)

        normal_mask = masker.apply(settings, emergency=False)
        masker.reset(settings)  # re-reset to clear dwell state
        emergency_mask = masker.apply(settings, emergency=True)

        # Emergency should allow more levels than normal
        assert emergency_mask.sum() >= normal_mask.sum()

        # In emergency, pump delta = 0.25 × 4 = 1.0 (unrestricted for [0,1] range)
        # So all pump levels should be valid in emergency
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PUMP:
                n_real = int(catalog.action_nvec[k])
                assert emergency_mask[k, :n_real].all(), (
                    f"All pump levels should be valid in emergency for {catalog.actuator_ids[k]}"
                )
