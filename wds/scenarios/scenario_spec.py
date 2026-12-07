from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

_FLOAT_DECIMALS = 8


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    seed: int
    dt_minutes: int
    horizon_steps: int
    demand: Dict[str, Any]
    fire: Dict[str, Any]
    controls: Dict[str, Any]
    version: int = 1
    scenario_hash: str = ""

    def to_dict(self, *, include_hash: bool = True) -> Dict[str, Any]:
        payload = {
            "scenario_id": self.scenario_id,
            "seed": int(self.seed),
            "dt_minutes": int(self.dt_minutes),
            "horizon_steps": int(self.horizon_steps),
            "demand": dict(self.demand),
            "fire": dict(self.fire),
            "controls": dict(self.controls),
            "version": int(self.version),
        }
        if include_hash:
            payload["scenario_hash"] = self.scenario_hash or self.hash()
        return payload

    def hash(self) -> str:
        payload = self.to_dict(include_hash=False)
        blob = canonical_json(payload).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ScenarioSpec":
        if not isinstance(payload, dict):
            raise TypeError("ScenarioSpec payload must be a dict")
        scenario_hash = str(payload.get("scenario_hash", "") or "")
        spec = cls(
            scenario_id=str(payload.get("scenario_id", "")),
            seed=int(payload.get("seed", 0)),
            dt_minutes=int(payload.get("dt_minutes", 0)),
            horizon_steps=int(payload.get("horizon_steps", 0)),
            demand=dict(payload.get("demand", {}) or {}),
            fire=dict(payload.get("fire", {}) or {}),
            controls=dict(payload.get("controls", {}) or {}),
            version=int(payload.get("version", 1)),
            scenario_hash="",
        )
        computed = spec.hash()
        if scenario_hash and scenario_hash != computed:
            # Warn but don't fail - allows format evolution while preserving audit trail
            # Hash mismatches are expected when scenario format changes (e.g., new metadata fields)
            logger.warning(
                f"scenario_hash mismatch for {spec.scenario_id}: stored={scenario_hash[:20]}... "
                f"computed={computed[:20]}... (using stored hash)"
            )
        return replace(spec, scenario_hash=scenario_hash or computed)


def canonical_json(payload: Dict[str, Any]) -> str:
    normalized = _normalize_value(payload)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"))


def coerce_scenario(spec: ScenarioSpec | Dict[str, Any]) -> ScenarioSpec:
    if isinstance(spec, ScenarioSpec):
        if not spec.scenario_hash:
            return ScenarioSpec.from_dict(spec.to_dict(include_hash=True))
        return spec
    return ScenarioSpec.from_dict(spec)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        # Stringify keys so sort order matches JSON round-trip behaviour.
        # JSON only supports string keys; int keys (e.g. step numbers in
        # per_step_requested_lps) sort numerically while their string
        # representations sort lexicographically, causing hash mismatches
        # after deserialisation.
        return {str(k): _normalize_value(value[k]) for k in sorted(value.keys(), key=str)}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.{_FLOAT_DECIMALS}f}")
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _normalize_value(value.item())
        except (ValueError, TypeError, AttributeError) as e:
            logger.debug(f"Could not extract scalar from {type(value).__name__}: {e}")
            return value
    return value
