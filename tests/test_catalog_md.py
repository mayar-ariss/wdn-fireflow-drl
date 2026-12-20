"""Tests for MultiDiscreteActionCatalog."""

from __future__ import annotations

import json

import numpy as np
import pytest

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    ACTUATOR_TYPE_PRV,
    HOLD_INDEX,
    MultiDiscreteActionCatalog,
)


class TestCatalogLayout:
    def test_valid_mask_hold_and_padding(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Hold is valid for every actuator; slots past action_nvec are padding and never
        valid. Real levels may be False: the build screen prunes lethal ones."""
        assert catalog.valid_mask[:, HOLD_INDEX].all()
        padding = np.arange(catalog.max_levels) >= catalog.action_nvec[:, None]
        assert not catalog.valid_mask[padding].any()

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


class TestCatalogDecode:
    def test_known_action(self, catalog: MultiDiscreteActionCatalog) -> None:
        """A level decodes to its catalog value; hold decodes to None."""
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        action[0] = catalog.action_nvec[0] - 1
        commands = catalog.decode(action)
        assert commands[0]["value"] == catalog.values[0, action[0]]
        assert commands[0]["type"] == "pump"
        assert all(cmd["value"] is None for cmd in commands[1:])

    def test_padding_raises(self, catalog: MultiDiscreteActionCatalog) -> None:
        """Decoding with a padding index raises ValueError."""
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        action[0] = catalog.action_nvec[0]  # first slot past the real levels
        with pytest.raises(ValueError, match="padding"):
            catalog.decode(action)

    def test_out_of_range_raises(self, catalog: MultiDiscreteActionCatalog) -> None:
        action = np.zeros(catalog.n_actuators, dtype=np.int32)
        action[0] = catalog.max_levels  # one past the end
        with pytest.raises(ValueError, match="out of range"):
            catalog.decode(action)


class TestCatalogRoundTrip:
    def test_json_roundtrip(self, catalog: MultiDiscreteActionCatalog, tmp_path) -> None:
        """Write to JSON and load back, verify equality."""
        path = tmp_path / "action_catalog_md.json"
        path.write_text(json.dumps(catalog.to_catalog_json()))
        loaded = MultiDiscreteActionCatalog.from_json(str(path))

        assert loaded.n_actuators == catalog.n_actuators
        assert loaded.max_levels == catalog.max_levels
        assert loaded.actuator_ids == catalog.actuator_ids
        np.testing.assert_array_equal(loaded.action_nvec, catalog.action_nvec)
        np.testing.assert_array_equal(loaded.actuator_types, catalog.actuator_types)
        np.testing.assert_array_equal(loaded.valid_mask, catalog.valid_mask)
        np.testing.assert_array_equal(loaded.values, catalog.values)   # NaN == NaN here

        assert loaded.hash() == catalog.hash()
