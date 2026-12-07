"""Run specification written to ``runs/<net>/<run>/run_spec.json``.

Tracks the multi-discrete action space (catalog hash, actuator spec hash,
n_actuators, max_levels, action_nvec) next to the observation contract hash,
scenario hashes, seeds and the config snapshot.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict


def build_replay_schema_md(
    obs_dim: int,
    n_actuators: int,
    max_levels: int,
) -> Dict[str, Any]:
    """Build replay schema for multi-discrete PPO rollout buffer.

    - action: int32[n_actuators]
    - mask: bool[n_actuators, max_levels]
    - log_prob: float32[]  (joint scalar)
    - No next_obs, discount_pow, constraint_severity, aux_targets (PPO on-policy)

    Args:
        obs_dim: Observation dimensionality.
        n_actuators: Number of actuators (K).
        max_levels: Maximum levels per actuator (L).

    Returns:
        Schema dict with version, fields, and hash.
    """
    fields = [
        {"name": "obs", "dtype": "float32", "shape": [obs_dim]},
        {"name": "action", "dtype": "int32", "shape": [n_actuators]},
        {"name": "reward", "dtype": "float32", "shape": []},
        {"name": "done", "dtype": "float32", "shape": []},
        {"name": "value", "dtype": "float32", "shape": []},
        {"name": "log_prob", "dtype": "float32", "shape": []},
        {"name": "mask", "dtype": "bool", "shape": [n_actuators, max_levels]},
        {"name": "advantage", "dtype": "float32", "shape": []},
        {"name": "returns", "dtype": "float32", "shape": []},
    ]
    schema: Dict[str, Any] = {
        "version": "v1_ppo_multi_discrete",
        "fields": fields,
        "n_actuators": n_actuators,
        "max_levels": max_levels,
    }
    schema["hash"] = _hash_payload(schema)
    return schema


def build_run_spec_md(
    *,
    config: Dict[str, Any],
    contracts: Dict[str, Any],
    runtime: Dict[str, Any],
    seeds: Dict[str, Any],
    dims: Dict[str, Any],
    network: Dict[str, Any],
    replay_schema: Dict[str, Any],
    action_space: Dict[str, Any],
    hostname: str | None = None,
) -> Dict[str, Any]:
    """Build run specification for a multi-discrete training run.

    Args:
        config: Full config snapshot.
        contracts: Hash dict (obs_contract_hash, action_catalog_md_hash,
            actuator_spec_hash, train/eval/stress scenario hashes, etc.).
        runtime: JAX version, platform, etc.
        seeds: master_seed, rollout_seed, update_seed.
        dims: obs_dim, n_actuators, max_levels.
        network: type, n_params, trunk_hidden, etc.
        replay_schema: From ``build_replay_schema_md()``.
        action_space: type, n_actuators, max_levels, action_nvec.
        hostname: Machine hostname.

    Returns:
        Run spec dict ready for JSON serialization.
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hostname": hostname,
        "contracts": contracts,
        "runtime": runtime,
        "config": config,
        "seeds": seeds,
        "dims": dims,
        "network": network,
        "replay_schema": replay_schema,
        "action_space": action_space,
    }


def _hash_payload(payload: Dict[str, Any]) -> str:
    """SHA256 of canonical JSON."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()
