from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import hashlib
import json


@dataclass(frozen=True)
class Action:
    action_id: int
    type: str
    target_id: Optional[str]
    value: Optional[float]
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        if self.type == "noop":
            return {"id": self.action_id, "type": self.type}
        if self.type == "pump_set":
            payload = {"id": self.action_id, "type": self.type, "pump": self.target_id, "level": self.value}
        elif self.type == "prv_set":
            payload = {"id": self.action_id, "type": self.type, "valve": self.target_id, "setpoint": self.value}
        else:
            raise ValueError(f"unknown action type {self.type!r}")
        if self.meta:
            payload["meta"] = self.meta
        return payload


@dataclass(frozen=True)
class ActionCatalog:
    actions: List[Action]
    allow_noop: bool
    mask_ineffective: bool

    @property
    def n_actions(self) -> int:
        return len(self.actions)

    def hash(self) -> str:
        payload = [a.to_dict() for a in self.actions]
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_actions": self.n_actions,
            "actions": [a.to_dict() for a in self.actions],
            "catalog_hash": self.hash(),
        }


def build_action_catalog(actuators_spec: Dict[str, Any], discretization_spec: Dict[str, Any]) -> ActionCatalog:
    pump_ids = list(actuators_spec.get("pumps", []))
    valve_specs = list(actuators_spec.get("valves", []))

    pump_levels = discretization_spec.get("pump_levels", [])
    prv_setpoints_by_id = discretization_spec.get("prv_setpoints_by_id") or {}

    allow_noop = bool(discretization_spec.get("allow_noop", True))
    mask_ineffective = bool(discretization_spec.get("mask_ineffective", False))

    actions: List[Action] = []
    actions.append(Action(action_id=0, type="noop", target_id=None, value=None, meta={}))
    action_id = 1

    for idx, pump_id in enumerate(pump_ids):
        for level in pump_levels:
            actions.append(
                Action(
                    action_id=action_id,
                    type="pump_set",
                    target_id=pump_id,
                    value=float(level),
                    meta={"target_index": idx},
                )
            )
            action_id += 1

    for idx, valve in enumerate(valve_specs):
        valve_id = valve.get("id")
        vtype = valve.get("type", "").upper()
        if vtype == "PRV":
            levels = prv_setpoints_by_id.get(valve_id) or []
            for setpoint in levels:
                actions.append(
                    Action(
                        action_id=action_id,
                        type="prv_set",
                        target_id=valve_id,
                        value=float(setpoint),
                        meta={"target_index": idx, "valve_type": vtype},
                    )
                )
                action_id += 1

    return ActionCatalog(actions=actions, allow_noop=allow_noop, mask_ineffective=mask_ineffective)
