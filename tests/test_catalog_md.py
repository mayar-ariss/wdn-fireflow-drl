"""Tests for MultiDiscreteActionCatalog."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    ACTUATOR_TYPE_PRV,
    HOLD_INDEX,
    MultiDiscreteActionCatalog,
)

INP_PATH = str(Path(__file__).resolve().parents[1] / "data" / "networks" / "morganfield" / "morganfield.inp")


def _catalog_available() -> bool:
    try:
        return MultiDiscreteActionCatalog.build(INP_PATH).n_actuators > 0
    except (ValueError, FileNotFoundError):
        return False


pytestmark = pytest.mark.skipif(
    not _catalog_available(),
    reason=(
        "morganfield shipped model not built (no pumps/PRVs to catalog)"
    ),
)


class TestCatalogBuild:
    def test_n_actuators_positive(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Catalog must have at least one actuator."""
        assert catalog.n_actuators > 0

    def test_actuator_count_matches_types(self, catalog: MultiDiscreteActionCatalog) -> None:
        """n_actuators equals number of typed actuators."""
        n_pumps = sum(1 for t in catalog.actuator_types if t == ACTUATOR_TYPE_PUMP)
        n_prv = sum(1 for t in catalog.actuator_types if t == ACTUATOR_TYPE_PRV)
        assert n_pumps + n_prv == catalog.n_actuators

    def test_max_levels_matches_nvec(self, catalog: MultiDiscreteActionCatalog) -> None:
        """max_levels equals the maximum of action_nvec."""
        assert catalog.max_levels == max(catalog.action_nvec)

    def test_pump_nvec(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Pumps: hold + 5 speed levels = 6 real levels."""
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PUMP:
                assert catalog.action_nvec[k] == 6, f"Pump {catalog.actuator_ids[k]}"

    def test_prv_nvec(self, catalog: MultiDiscreteActionCatalog) -> None:
        """PRV: hold + N setpoints, at least 10 levels."""
        for k in range(catalog.n_actuators):
            if catalog.actuator_types[k] == ACTUATOR_TYPE_PRV:
                assert catalog.action_nvec[k] >= 10, f"PRV {catalog.actuator_ids[k]}"

    def test_valid_mask_shape(self, catalog: MultiDiscreteActionCatalog) -> None:
        assert catalog.valid_mask.shape == (catalog.n_actuators, catalog.max_levels)

    def test_valid_mask_hold_always_true(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Hold (index 0) must be valid for every actuator."""
        assert catalog.valid_mask[:, HOLD_INDEX].all()

    def test_valid_mask_padding_false(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Padding slots (beyond n_real_levels) must be False."""
        for k in range(catalog.n_actuators):
            n_real = int(catalog.action_nvec[k])
            if n_real < catalog.max_levels:
                padding = catalog.valid_mask[k, n_real:]
                assert not padding.any(), (
                    f"Actuator {catalog.actuator_ids[k]}: padding should be False "
                    f"at indices [{n_real}:{catalog.max_levels}]"
                )

    def test_valid_mask_real_levels_true(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Real levels (indices 0 to n_real-1) must be True."""
        for k in range(catalog.n_actuators):
            n_real = int(catalog.action_nvec[k])
            real = catalog.valid_mask[k, :n_real]
            assert real.all(), f"Actuator {catalog.actuator_ids[k]}: real levels should be True"

    def test_actuator_ordering(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Pumps sorted, then PRVs sorted."""
        pump_ids = [aid for aid, t in zip(catalog.actuator_ids, catalog.actuator_types) if t == ACTUATOR_TYPE_PUMP]
        prv_ids = [aid for aid, t in zip(catalog.actuator_ids, catalog.actuator_types) if t == ACTUATOR_TYPE_PRV]

        assert pump_ids == sorted(pump_ids), "Pumps not sorted"
        assert prv_ids == sorted(prv_ids), "PRVs not sorted"

        # Verify ordering: all pumps first, then PRVs
        types = list(catalog.actuator_types)
        pump_end = len(pump_ids)
        assert all(t == ACTUATOR_TYPE_PUMP for t in types[:pump_end])
        assert all(t == ACTUATOR_TYPE_PRV for t in types[pump_end:])


class TestCatalogHash:
    def test_deterministic(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Hash must be identical across repeated calls."""
        h1 = catalog.hash()
        h2 = catalog.hash()
        assert h1 == h2

    def test_starts_with_sha256(self, catalog: MultiDiscreteActionCatalog) -> None:
        assert catalog.hash().startswith("sha256:")

    def test_rebuild_same_hash(self) -> None:
        """Two independent builds from the same INP produce the same hash."""
        c1 = MultiDiscreteActionCatalog.build(INP_PATH)
        c2 = MultiDiscreteActionCatalog.build(INP_PATH)
        assert c1.hash() == c2.hash()


class TestCatalogDecode:
    def test_all_hold(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Decoding an all-hold vector returns all value=None."""
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        commands = catalog.decode(action)
        assert len(commands) == catalog.n_actuators
        for cmd in commands:
            assert cmd["value"] is None

    def test_known_action(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Decoding a specific vector returns correct commands."""
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        # Set first pump to max speed (index 5 = 1.0)
        action[0] = 5
        commands = catalog.decode(action)
        assert commands[0]["value"] == 1.0
        assert commands[0]["type"] == "pump"

    def test_padding_raises(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Decoding with a padding index raises ValueError."""
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        # Pumps have 6 real levels; index 6 is padding
        action[0] = 6
        with pytest.raises(ValueError, match="padding"):
            catalog.decode(action)

    def test_out_of_range_raises(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        action[0] = catalog.max_levels  # one past the end
        with pytest.raises(ValueError, match="out of range"):
            catalog.decode(action)


class TestCatalogRoundTrip:
    def test_json_roundtrip(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Write to JSON and load back, verify equality."""
        payload = catalog.to_catalog_json()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
            f.flush()
            loaded = MultiDiscreteActionCatalog.from_json(f.name)

        assert loaded.n_actuators == catalog.n_actuators
        assert loaded.max_levels == catalog.max_levels
        assert loaded.actuator_ids == catalog.actuator_ids
        np.testing.assert_array_equal(loaded.action_nvec, catalog.action_nvec)
        np.testing.assert_array_equal(loaded.actuator_types, catalog.actuator_types)
        np.testing.assert_array_equal(loaded.valid_mask, catalog.valid_mask)

        # NaN comparison for values
        for k in range(catalog.n_actuators):
            for j in range(catalog.max_levels):
                if np.isnan(catalog.values[k, j]):
                    assert np.isnan(loaded.values[k, j])
                else:
                    assert loaded.values[k, j] == catalog.values[k, j]

        assert loaded.hash() == catalog.hash()
