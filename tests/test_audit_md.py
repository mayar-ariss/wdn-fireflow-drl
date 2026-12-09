"""Tests for the multi-discrete run spec (scripts/run_spec.py)."""
from __future__ import annotations

import json

from scripts.run_spec import (
    build_replay_schema_md,
    build_run_spec_md,
)


# Shared test fixtures
OBS_DIM = 846
N_ACTUATORS = 16
MAX_LEVELS = 16
ACTION_NVEC = [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 12, 16, 16, 16, 16]


def _make_run_spec() -> dict:
    """Build a minimal run_spec dict."""
    return {
        "contracts": {
            "obs_contract_hash": "sha256:obs_hash_1",
            "action_catalog_md_hash": "sha256:md_hash_1",
            "actuator_spec_hash": "sha256:aspec_1",
            "train_scenarios_hash": "sha256:train_1",
            "eval_scenarios_hash": "sha256:eval_1",
            "stress_scenarios_hash": "sha256:stress_1",
        },
        "dims": {
            "obs_dim": OBS_DIM,
            "n_actuators": N_ACTUATORS,
            "max_levels": MAX_LEVELS,
        },
        "network": {"type": "mlp"},
        "action_space": {
            "type": "multi_discrete",
            "n_actuators": N_ACTUATORS,
            "max_levels": MAX_LEVELS,
            "action_nvec": list(ACTION_NVEC),
        },
        "replay_schema": build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS),
    }


# =============================================================================
# RunSpecMD tests
# =============================================================================


class TestRunSpecMD:
    def test_replay_schema_fields(self):
        schema = build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS)
        assert schema["n_actuators"] == N_ACTUATORS
        assert schema["max_levels"] == MAX_LEVELS

        field_names = [f["name"] for f in schema["fields"]]
        assert "action" in field_names
        assert "mask" in field_names
        assert "obs" in field_names

        action_field = next(f for f in schema["fields"] if f["name"] == "action")
        assert action_field["dtype"] == "int32"
        assert action_field["shape"] == [N_ACTUATORS]

        mask_field = next(f for f in schema["fields"] if f["name"] == "mask")
        assert mask_field["dtype"] == "bool"
        assert mask_field["shape"] == [N_ACTUATORS, MAX_LEVELS]

    def test_replay_schema_hash_deterministic(self):
        s1 = build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS)
        s2 = build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS)
        assert s1["hash"] == s2["hash"]

    def test_replay_schema_hash_changes_with_dims(self):
        s1 = build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS)
        s2 = build_replay_schema_md(OBS_DIM, 8, MAX_LEVELS)
        assert s1["hash"] != s2["hash"]

    def test_run_spec_round_trip(self):
        """All six contract hashes, dims, the replay schema and a list-valued
        action_nvec pass through unchanged, before and after a JSON round trip."""
        s = _make_run_spec()
        spec = build_run_spec_md(config={"algorithm": "ppo"}, runtime={}, seeds={}, **s)
        assert {k: spec[k] for k in s} == _make_run_spec()  # fresh copy: in-place edits show
        assert json.loads(json.dumps(spec, indent=2)) == spec
