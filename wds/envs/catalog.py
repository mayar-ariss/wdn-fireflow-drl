"""Multi-discrete action catalog and its EPANET decoder.

One categorical head per actuator, padded to a uniform ``(n_actuators, max_levels)``
shape so JAX sees fixed tensors:

  - hold action at index 0 for every actuator ("keep current setting");
  - no global noop -- the agent expresses "do nothing" as all-hold;
  - actuator ordering: pumps (sorted by id), then PRVs (sorted);
  - padding slots are ``False`` in ``valid_mask`` and never sampled.

``decode_and_apply()`` translates an action vector into ``ENsetlinkvalue`` calls on
the EPANET toolkit, mirroring the dispatch logic in
``EpanetControlEnv._apply_action()``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

# Actuator type codes
ACTUATOR_TYPE_PUMP = 1
ACTUATOR_TYPE_PRV = 3

HOLD_INDEX = 0

# Default discretization levels matching existing flat catalog (action_catalog.json).
# Pump speeds cover OFF + 0.25..1.0 rated; overspeed (>1.0) is not a
# normal control mode for water distribution pumps.
DEFAULT_PUMP_LEVELS: List[float] = [0.0, 0.25, 0.5, 0.75, 1.0]
DEFAULT_PRV_SETPOINTS: List[float] = [
    10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0,
    50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0,
]

_TYPE_NAME = {ACTUATOR_TYPE_PUMP: "pump", ACTUATOR_TYPE_PRV: "prv"}
_TYPE_CODE = {"pump": ACTUATOR_TYPE_PUMP, "prv": ACTUATOR_TYPE_PRV}


class MultiDiscreteActionCatalog:
    """Multi-discrete action catalog with per-actuator heads padded to uniform shape.

    Attributes:
        n_actuators: Number of actuators (pumps + PRVs).
        max_levels: Maximum number of levels per actuator head (including hold + padding).
        action_nvec: Shape ``(n_actuators,)`` int array — real level count per actuator
            (hold + real levels, excluding padding).
        actuator_ids: List of actuator ID strings in canonical order.
        actuator_types: Shape ``(n_actuators,)`` int array — 1=pump, 3=prv.
        values: Shape ``(n_actuators, max_levels)`` float array.
            ``NaN`` for hold (index 0) and padding slots.
        valid_mask: Shape ``(n_actuators, max_levels)`` bool array.
            ``True`` for hold and real levels, ``False`` for padding.
    """

    def __init__(
        self,
        *,
        n_actuators: int,
        max_levels: int,
        action_nvec: np.ndarray,
        actuator_ids: List[str],
        actuator_types: np.ndarray,
        values: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        self.n_actuators = n_actuators
        self.max_levels = max_levels
        self.action_nvec = np.asarray(action_nvec, dtype=np.int32)
        self.actuator_ids = list(actuator_ids)
        self.actuator_types = np.asarray(actuator_types, dtype=np.int32)
        self.values = np.asarray(values, dtype=np.float64)
        self.valid_mask = np.asarray(valid_mask, dtype=bool)

        assert self.action_nvec.shape == (n_actuators,)
        assert self.actuator_types.shape == (n_actuators,)
        assert self.values.shape == (n_actuators, max_levels)
        assert self.valid_mask.shape == (n_actuators, max_levels)
        assert len(self.actuator_ids) == n_actuators

    def decode(self, action_vector: np.ndarray) -> List[Dict[str, Any]]:
        """Decode ``(n_actuators,)`` int vector to list of actuator commands.

        Args:
            action_vector: Shape ``(n_actuators,)`` integer indices.

        Returns:
            List of dicts with keys ``actuator_id``, ``type``, ``value``.
            ``value`` is ``None`` for hold actions.

        Raises:
            ValueError: If any index falls in the padding range.
        """
        action_vector = np.asarray(action_vector, dtype=np.int32)
        if action_vector.shape != (self.n_actuators,):
            raise ValueError(
                f"Expected shape ({self.n_actuators},), got {action_vector.shape}"
            )

        commands: List[Dict[str, Any]] = []
        for k in range(self.n_actuators):
            idx = int(action_vector[k])
            if idx < 0 or idx >= self.max_levels:
                raise ValueError(
                    f"Action index {idx} out of range [0, {self.max_levels}) "
                    f"for actuator {self.actuator_ids[k]}"
                )
            if not self.valid_mask[k, idx]:
                raise ValueError(
                    f"Action index {idx} is a padding slot for actuator "
                    f"{self.actuator_ids[k]} (n_real_levels={int(self.action_nvec[k])})"
                )

            if idx == HOLD_INDEX:
                value = None
            else:
                value = float(self.values[k, idx])

            commands.append({
                "actuator_id": self.actuator_ids[k],
                "type": _TYPE_NAME[int(self.actuator_types[k])],
                "value": value,
            })
        return commands

    def static_valid_mask(self) -> np.ndarray:
        """Return shape ``(n_actuators, max_levels)`` bool mask.

        Padding slots are ``False``; hold and real levels are ``True``.
        """
        return self.valid_mask.copy()

    def hash(self) -> str:
        """SHA256 of canonical JSON representation."""
        payload = self._canonical_payload()
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_catalog_json(self) -> Dict[str, Any]:
        """Produce the flat ``action_catalog_md.json`` payload."""
        values_2d = [[float(self.values[k, j]) if j != HOLD_INDEX and self.valid_mask[k, j] else None
                      for j in range(self.max_levels)] for k in range(self.n_actuators)]
        valid_2d = [[j == HOLD_INDEX or bool(self.valid_mask[k, j])
                     for j in range(self.max_levels)] for k in range(self.n_actuators)]

        return {
            "n_actuators": self.n_actuators,
            "max_levels": self.max_levels,
            "actuator_ids": list(self.actuator_ids),
            "actuator_types": [_TYPE_NAME[int(t)] for t in self.actuator_types],
            "values": values_2d,
            "valid_mask": valid_2d,
            "hold_index": HOLD_INDEX,
            "action_nvec": [int(x) for x in self.action_nvec],
            "catalog_hash": self.hash(),
        }

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str) -> "MultiDiscreteActionCatalog":
        """Load from ``action_catalog_md.json``.

        Args:
            path: File path to the JSON catalog.

        Returns:
            A :class:`MultiDiscreteActionCatalog` instance.
        """
        data = json.loads(Path(path).read_text())
        n_act = int(data["n_actuators"])
        max_lev = int(data["max_levels"])
        act_ids = list(data["actuator_ids"])
        act_types = np.array([_TYPE_CODE[t] for t in data["actuator_types"]], dtype=np.int32)
        nvec = np.array(data["action_nvec"], dtype=np.int32)
        valid = np.array(data["valid_mask"], dtype=bool)
        values = np.array(data["values"], dtype=np.float64)  # None -> NaN

        return cls(
            n_actuators=n_act,
            max_levels=max_lev,
            action_nvec=nvec,
            actuator_ids=act_ids,
            actuator_types=act_types,
            values=values,
            valid_mask=valid,
        )

    @classmethod
    def build(
        cls,
        inp_path: str,
        *,
        pump_levels: Optional[List[float]] = None,
        prv_setpoints: Optional[List[float]] = None,
        prv_setpoints_by_id: Optional[Dict[str, List[float]]] = None,
        exclude_ids: Optional[List[str]] = None,
    ) -> "MultiDiscreteActionCatalog":
        """Build from EPANET INP file.

        Parses the INP to discover actuator IDs and types, then constructs
        the multi-discrete catalog with hold + levels + padding.

        Args:
            inp_path: Path to the EPANET ``.inp`` file.
            pump_levels: Pump speed levels (default: ``[0.0, 0.25, 0.5, 0.75, 1.0]``).
            prv_setpoints: Shared PRV setpoint levels (broadcast to all PRVs
                if ``prv_setpoints_by_id`` is not supplied).
            prv_setpoints_by_id: Per-PRV setpoint grids keyed by PRV id. Preferred
                over ``prv_setpoints`` because it lets each PRV cap its grid at its
                own ``max_safe_pressure_m`` (project policy: pipe damage avoidance
                dominates fire flow delivery).

        Returns:
            A :class:`MultiDiscreteActionCatalog` instance.
        """
        if pump_levels is None:
            pump_levels = list(DEFAULT_PUMP_LEVELS)
        if prv_setpoints_by_id is None and prv_setpoints is None:
            prv_setpoints = list(DEFAULT_PRV_SETPOINTS)

        pump_ids, valve_specs = _parse_actuators_from_inp(inp_path)

        # Sort actuators: pumps (sorted), PRVs (sorted). ``exclude_ids`` drops
        # devices that must not be agent-controllable (isolator PRVs sit at
        # sentinel setpoints far outside any sane grid -- offering them a
        # setpoint ladder makes every non-hold action a drastic,
        # episode-irreversible intervention).
        excl = set(exclude_ids or [])
        sorted_pumps = sorted(p for p in pump_ids if p not in excl)
        prv_ids = sorted(v["id"] for v in valve_specs
                         if v["type"].upper() == "PRV" and v["id"] not in excl)

        actuator_ids: List[str] = []
        actuator_types_list: List[int] = []
        levels_per_actuator: List[List[float]] = []

        for pid in sorted_pumps:
            actuator_ids.append(pid)
            actuator_types_list.append(ACTUATOR_TYPE_PUMP)
            levels_per_actuator.append(pump_levels)

        for vid in prv_ids:
            if prv_setpoints_by_id is not None:
                if vid not in prv_setpoints_by_id:
                    raise ValueError(
                        f"PRV {vid} missing from prv_setpoints_by_id; expected a "
                        f"per-PRV grid keyed on every PRV id in the INP."
                    )
                levels = prv_setpoints_by_id[vid]
            else:
                levels = prv_setpoints
            actuator_ids.append(vid)
            actuator_types_list.append(ACTUATOR_TYPE_PRV)
            levels_per_actuator.append(levels)

        n_actuators = len(actuator_ids)
        # max_levels = max(1 + len(levels)) across all actuators (hold + levels)
        max_levels = max(1 + len(lev) for lev in levels_per_actuator)

        action_nvec = np.zeros(n_actuators, dtype=np.int32)
        actuator_types_arr = np.array(actuator_types_list, dtype=np.int32)
        values = np.full((n_actuators, max_levels), np.nan, dtype=np.float64)
        valid_mask = np.zeros((n_actuators, max_levels), dtype=bool)

        for k in range(n_actuators):
            n_real = 1 + len(levels_per_actuator[k])  # hold + real levels
            action_nvec[k] = n_real
            valid_mask[k, 0] = True  # hold is always valid
            for j, val in enumerate(levels_per_actuator[k]):
                values[k, 1 + j] = val
                valid_mask[k, 1 + j] = True

        return cls(
            n_actuators=n_actuators,
            max_levels=max_levels,
            action_nvec=action_nvec,
            actuator_ids=actuator_ids,
            actuator_types=actuator_types_arr,
            values=values,
            valid_mask=valid_mask,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _canonical_payload(self) -> Dict[str, Any]:
        """Build canonical payload for hashing (deterministic)."""
        actuators = []
        for k in range(self.n_actuators):
            levels = []
            for j in range(int(self.action_nvec[k])):
                if j == HOLD_INDEX:
                    levels.append({"index": j, "value": None})
                else:
                    levels.append({"index": j, "value": round(float(self.values[k, j]), 8)})
            actuators.append({
                "id": self.actuator_ids[k],
                "type": _TYPE_NAME[int(self.actuator_types[k])],
                "levels": levels,
            })
        return {
            "version": "multi_discrete_v1",
            "n_actuators": self.n_actuators,
            "max_levels": self.max_levels,
            "actuators": actuators,
        }


def _parse_actuators_from_inp(inp_path: str) -> tuple[List[str], List[Dict[str, str]]]:
    """Parse pump IDs and valve specs from an EPANET INP file.

    Args:
        inp_path: Path to the ``.inp`` file.

    Returns:
        Tuple of ``(pump_ids, valve_specs)`` where ``valve_specs`` is a list
        of ``{"id": ..., "type": ...}`` dicts.
    """
    sections: Dict[str, List[List[str]]] = {"[PUMPS]": [], "[VALVES]": []}
    current = None
    for raw in Path(inp_path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line
            continue
        if current not in sections:
            continue
        parts = line.split()
        if parts:
            sections[current].append(parts)

    pump_ids = [row[0] for row in sections["[PUMPS]"]]
    valves = []
    for row in sections["[VALVES]"]:
        vtype = row[4] if len(row) > 4 else ""
        valves.append({"id": row[0], "type": vtype})

    return pump_ids, valves


# =============================================================================
# Decoding an action vector into EPANET commands
# =============================================================================

if TYPE_CHECKING:
    from wds.envs.epanet_control import EpanetControlEnv

_logger = logging.getLogger(__name__)

def write_setting(env: "EpanetControlEnv", actuator_id: str, actuator_type: int,
                  value: float) -> None:
    """Write ONE actuator setting to the live EPANET project.

    The single writer both action tracks go through (the multi-discrete decoder
    below and :class:`wds.envs.continuous.ContinuousWDSEnv`), so the two device
    conventions can never drift apart:

    * **PUMP** -- ``EN_STATUS`` BEFORE ``EN_SETTING``; ``value <= 0`` stops the
      pump. EPANET resets SETTING to 1.0 when STATUS is set open, so a SETTING
      written first is overwritten.
    * **PRV** -- ``EN_SETTING`` ONLY, converted from metres to the model's
      native pressure unit (psi for these GPM models). NO ``EN_STATUS`` write:
      on a PRV ``STATUS=OPEN`` means "stop regulating", and it persists through
      a SETTING write that follows it, so the valve stops regulating.

    Anything else is written raw with a warning: no unit conversion is safe when
    the quantity is unknown.
    """
    from wntr.epanet.util import EN

    link_idx = env._link_index.get(actuator_id)
    if link_idx is None:
        link_idx = int(env._tk.ENgetlinkindex(str(actuator_id)))
        env._link_index[str(actuator_id)] = link_idx

    if actuator_type == ACTUATOR_TYPE_PUMP:
        held = getattr(env, "_pumps_out", None)
        if held and actuator_id in held:
            # no power (fire.impacts): keep the command for when it returns
            held[actuator_id] = float(value)
            value = 0.0
        if value <= 0.0:
            env._tk.ENsetlinkvalue(link_idx, int(EN.STATUS), 0.0)
            env._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), 0.0)
        else:
            env._tk.ENsetlinkvalue(link_idx, int(EN.STATUS), 1.0)
            env._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), float(value))
    elif actuator_type == ACTUATOR_TYPE_PRV:
        env._tk.ENsetlinkvalue(link_idx, int(EN.SETTING),
                               env._valve_setting_from_si(actuator_id, float(value)))
    else:
        _logger.warning(
            "write_setting: unrecognised actuator type %r for %s; writing SETTING "
            "raw with no unit conversion", actuator_type, actuator_id)
        env._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), float(value))


def decode_and_apply(
    action_vector: np.ndarray,
    catalog: MultiDiscreteActionCatalog,
    env: "EpanetControlEnv",
) -> int:
    """Apply all actuator commands from a multi-discrete action vector.

    For each actuator:
      - If action index is 0 (hold): skip, do not call ``ENsetlinkvalue``.
      - If action index is in valid range: call ``ENsetlinkvalue`` with the
        mapped value using the same dispatch logic as
        ``EpanetControlEnv._apply_action()``.
      - If action index is in padding range: raise ``ValueError``.

    Args:
        action_vector: Shape ``(n_actuators,)`` integer level indices.
        catalog: The multi-discrete action catalog.
        env: An ``EpanetControlEnv`` instance (uses ``env._tk`` and
            ``env._link_index`` for EPANET API calls).

    Returns:
        Number of actuators actually changed (not held).

    Raises:
        ValueError: If any index is in the padding range.
    """
    n_changed = 0
    for cmd, atype in zip(catalog.decode(action_vector), catalog.actuator_types):
        if cmd["value"] is not None:
            write_setting(env, cmd["actuator_id"], int(atype), cmd["value"])
            n_changed += 1
    return n_changed


def make_hold_action(n_actuators: int) -> np.ndarray:
    """Return all-hold action vector (all zeros).

    Args:
        n_actuators: Number of actuators.

    Returns:
        Shape ``(n_actuators,)`` int array of zeros.
    """
    return np.zeros(n_actuators, dtype=np.int32)


def make_max_action(catalog: MultiDiscreteActionCatalog) -> np.ndarray:
    """Return action vector that sets all pumps to max speed, all valves to max-open.

    For pumps: highest speed level (last real level).
    For PRVs: maximum setpoint (last real level).

    Args:
        catalog: The multi-discrete action catalog.

    Returns:
        Shape ``(n_actuators,)`` int array of level indices.
    """
    return np.maximum(catalog.action_nvec - 1, 0)
