"""Hash-gated resume check: list the contracts a saved run would drift on.

Checks the observation contract, scenario hashes, the multi-discrete catalog
and actuator-spec hashes, dims, ``action_nvec``, network type and the replay
schema hash recorded in ``run_spec.json``. Tested but unwired: no trainer has a
resume path.
"""
from __future__ import annotations

from typing import Any, Dict, List


def check_resume_md(
    saved: Dict[str, Any],
    contracts: Dict[str, Any],
    dims: Dict[str, Any],
    network: Dict[str, Any],
    action_space: Dict[str, Any],
    replay_schema_hash: str,
    allow_scenario_drift: bool = False,
) -> List[str]:
    """Return list of mismatch descriptions. Empty = safe to resume.

    Checks all standard fields (obs contract, scenarios) PLUS
    multi-discrete-specific fields.

    Args:
        saved: The loaded run_spec.json dict.
        contracts: Current contract hashes.
        dims: Current dimensions.
        network: Current network config.
        action_space: Current action space config.
        replay_schema_hash: Current replay schema hash.
        allow_scenario_drift: Skip scenario hash checks if True.

    Returns:
        List of mismatch description strings. Empty means compatible.
    """
    mismatches: List[str] = []

    # --- Standard contract checks ---
    _compare_contract(mismatches, "obs_contract_hash", contracts, saved)

    if not allow_scenario_drift:
        _compare_contract(mismatches, "train_scenarios_hash", contracts, saved)
        _compare_contract(mismatches, "eval_scenarios_hash", contracts, saved)
        _compare_contract(mismatches, "stress_scenarios_hash", contracts, saved)

    # --- Multi-discrete-specific checks ---
    _compare_contract(mismatches, "action_catalog_md_hash", contracts, saved)
    _compare_contract(mismatches, "actuator_spec_hash", contracts, saved)

    # Dimension checks
    _compare_dim(mismatches, "obs_dim", dims, saved)
    _compare_dim(mismatches, "n_actuators", dims, saved)
    _compare_dim(mismatches, "max_levels", dims, saved)

    # Action nvec check (per-actuator cardinalities)
    saved_action_space = saved.get("action_space", {})
    current_nvec = action_space.get("action_nvec")
    saved_nvec = saved_action_space.get("action_nvec")
    if current_nvec is not None and saved_nvec is not None:
        if list(current_nvec) != list(saved_nvec):
            mismatches.append(
                f"action_nvec {saved_nvec} != {list(current_nvec)}"
            )

    # Network type check
    saved_network = saved.get("network", {})
    current_type = network.get("type")
    saved_type = saved_network.get("type")
    if current_type is not None and saved_type is not None:
        if current_type != saved_type:
            mismatches.append(
                f"network.type {saved_type} != {current_type}"
            )

    # Replay schema hash
    saved_schema = saved.get("replay_schema", {})
    saved_schema_hash = saved_schema.get("hash")
    if saved_schema_hash != replay_schema_hash:
        mismatches.append(
            f"replay_schema_hash {saved_schema_hash} != {replay_schema_hash}"
        )

    return mismatches


def _compare_contract(
    mismatches: List[str],
    key: str,
    current_contracts: Dict[str, Any],
    saved: Dict[str, Any],
) -> None:
    """Compare a contract hash between current and saved run spec."""
    current_val = current_contracts.get(key, "")
    saved_val = (saved.get("contracts") or {}).get(key, "")
    if current_val and saved_val and current_val != saved_val:
        mismatches.append(f"{key} {saved_val} != {current_val}")


def _compare_dim(
    mismatches: List[str],
    key: str,
    current_dims: Dict[str, Any],
    saved: Dict[str, Any],
) -> None:
    """Compare a dimension value between current and saved run spec."""
    current_val = current_dims.get(key)
    saved_val = (saved.get("dims") or {}).get(key)
    if current_val is None or saved_val is None:
        return
    if int(current_val) != int(saved_val):
        mismatches.append(f"{key} {saved_val} != {current_val}")
