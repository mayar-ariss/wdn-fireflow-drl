"""Tests for the multi-discrete run spec and resume guard (scripts/run_spec.py, scripts/resume_guard.py)."""
from __future__ import annotations

import json

from scripts.run_spec import (
    build_replay_schema_md,
    build_run_spec_md,
)
from scripts.resume_guard import check_resume_md


# Shared test fixtures
OBS_DIM = 846
N_ACTUATORS = 16
MAX_LEVELS = 16
ACTION_NVEC = [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 12, 16, 16, 16, 16]


def _make_run_spec() -> dict:
    """Build a minimal run_spec dict for resume guard tests."""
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


def _check(saved: dict, **over) -> list:
    """check_resume_md with every current value read from ``saved``, ``over`` replacing any."""
    kwargs = dict(
        contracts=saved["contracts"],
        dims=saved["dims"],
        network=saved["network"],
        action_space=saved["action_space"],
        replay_schema_hash=saved["replay_schema"]["hash"],
    )
    kwargs.update(over)
    return check_resume_md(saved=saved, **kwargs)


# =============================================================================
# RunSpecMD tests
# =============================================================================


class TestRunSpecMD:
    def test_replay_schema_fields(self):
        schema = build_replay_schema_md(OBS_DIM, N_ACTUATORS, MAX_LEVELS)
        assert schema["version"] == "v1_ppo_multi_discrete"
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


# =============================================================================
# Resume Guard tests
# =============================================================================


class TestResumeGuardMD:
    def test_matching_specs_no_mismatches(self):
        """Two identical specs -> no mismatches."""
        saved = _make_run_spec()
        mismatches = _check(saved)
        assert mismatches == []

    def test_catalog_hash_mismatch(self):
        """Different action_catalog_md_hash -> mismatch reported."""
        saved = _make_run_spec()
        contracts = dict(saved["contracts"])
        contracts["action_catalog_md_hash"] = "sha256:DIFFERENT"

        mismatches = _check(saved, contracts=contracts)
        assert any("action_catalog_md_hash" in m for m in mismatches)

    def test_actuator_count_mismatch(self):
        """Different n_actuators -> mismatch reported."""
        saved = _make_run_spec()
        dims = dict(saved["dims"])
        dims["n_actuators"] = 8

        mismatches = _check(saved, dims=dims)
        assert any("n_actuators" in m for m in mismatches)

    def test_action_nvec_mismatch(self):
        """Different action_nvec -> mismatch reported."""
        saved = _make_run_spec()
        action_space = dict(saved["action_space"])
        action_space["action_nvec"] = [6] * 16  # All 6 instead of mixed

        mismatches = _check(saved, action_space=action_space)
        assert any("action_nvec" in m for m in mismatches)

    def test_ignores_flat_fields(self):
        """No check for action_catalog_hash or n_actions (those are flat-only)."""
        saved = _make_run_spec()
        # Add flat-only fields to saved spec — should be ignored
        saved["contracts"]["action_catalog_hash"] = "sha256:FLAT_HASH"
        saved["dims"]["n_actions"] = 127

        mismatches = _check(saved)
        # No mismatches from flat-only fields
        assert not any("action_catalog_hash" in m and "md" not in m for m in mismatches)
        assert not any("n_actions" in m for m in mismatches)

    def test_scenario_drift_allowed(self):
        """Scenario hash mismatch allowed when allow_scenario_drift=True."""
        saved = _make_run_spec()
        contracts = dict(saved["contracts"])
        contracts["train_scenarios_hash"] = "sha256:DIFFERENT_TRAIN"

        mismatches = _check(saved, contracts=contracts, allow_scenario_drift=True)
        assert not any("train_scenarios_hash" in m for m in mismatches)

    def test_replay_schema_hash_mismatch(self):
        saved = _make_run_spec()
        mismatches = _check(saved, replay_schema_hash="sha256:BOGUS")
        assert any("replay_schema_hash" in m for m in mismatches)
