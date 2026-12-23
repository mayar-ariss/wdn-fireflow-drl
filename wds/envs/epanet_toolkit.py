"""EPANET toolkit I/O for ``EpanetControlEnv``: opening the project, unit
conversion, reading pressures, tanks and links, and the initial actuator state.
"""
from __future__ import annotations

import ctypes
import logging
import os
from typing import List, Tuple

import numpy as np

from wds.scenarios.scenario_spec import ScenarioSpec

logger = logging.getLogger(__name__)

#: Junction pressures (m) are clipped to this band; beyond the hard bound a read is invalid.
_PRESSURE_CLIP_LO, _PRESSURE_CLIP_HI = -100.0, 200.0
_PRESSURE_HARD_INVALID_ABS = 1.0e5


class ToolkitMixin:
    """Mixin of :class:`wds.envs.epanet_control.EpanetControlEnv`; reads and writes its state."""

    # ---------------- toolkit plumbing ----------------

    # === EPANET native-unit boundary ===========================================
    # The raw toolkit speaks the .inp's [OPTIONS] UNITS (for a GPM network:
    # psi, GPM, feet); this env computes in SI, so each toolkit value converts exactly
    # once. WNTR (wn.options.*, _write_modified_inp) converts on its own; leave it alone.
    # Not converted: pump SETTING and link STATUS (dimensionless), tank level fractions
    # (units cancel), and the raw PRV setting save/restore round-trip.

    def _latch_flow_units(self) -> None:
        """Cache the .inp's native unit system and its SI conversion factors.

        Called once, right after ``ENopen``. Raises RuntimeError on an unreadable
        flow-unit code rather than assume SI.
        """
        from wntr.epanet.util import FlowUnits, HydParam, to_si

        try:
            code = int(self._tk.ENgetflowunits())
            self._flow_units = FlowUnits(code)
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "Could not read EPANET flow units via ENgetflowunits; refusing to "
                "assume SI. Every toolkit read/write in this env depends on knowing "
                "the .inp's native unit system."
            ) from exc

        # Each conversion here is a pure scalar multiply, so cached factors keep hot reads numpy-safe.
        self._u_pressure = float(to_si(self._flow_units, 1.0, HydParam.Pressure))
        self._u_flow = float(to_si(self._flow_units, 1.0, HydParam.Demand))
        self._u_head = float(to_si(self._flow_units, 1.0, HydParam.HydraulicHead))

        logger.info(
            "EPANET native units: %s (traditional=%s) | psi->m %.12g | "
            "flow->m3/s %.12g | ft->m %.12g",
            self._flow_units.name,
            self._flow_units.is_traditional,
            self._u_pressure,
            self._u_flow,
            self._u_head,
        )

    # -- pressure (psi <-> m). Also carries PRV/PSV/PBV SETTING. --
    def _p_to_si(self, value):
        return value * self._u_pressure

    def _p_from_si(self, value):
        return value / self._u_pressure

    # -- volumetric flow: DEMAND, BASEDEMAND, link FLOW (GPM <-> m3/s) --
    def _q_to_si(self, value):
        return value * self._u_flow

    def _q_from_si(self, value):
        return value / self._u_flow

    # -- head / elevation / tank level (ft <-> m) --
    def _h_to_si(self, value):
        return value * self._u_head

    def _open_toolkit(self, inp_path: str, spec: ScenarioSpec) -> None:
        from wntr.epanet.toolkit import ENepanet
        from wntr.epanet.util import EN

        rpt = os.path.join(self._workdir, "epanet.rpt")
        out = os.path.join(self._workdir, "epanet.bin")

        self._tk = ENepanet(inpfile=inp_path, rptfile=rpt, binfile=out, version=2.2)
        self._tk.ENopen()
        # Switch off the report: with the project reused across episodes it grows
        # without bound. Use the project-handle API; the legacy ENsetstatusreport
        # acts on EPANET's default project and silently does nothing here.
        try:
            import ctypes as _ct
            _ph = self._tk._project
            _rc1 = self._tk.ENlib.EN_setstatusreport(_ph, _ct.c_int(0))      # EN_NO_REPORT
            _rc2 = self._tk.ENlib.EN_setreport(_ph, _ct.c_char_p(b"MESSAGES NO"))
            if _rc1 or _rc2:
                logger.warning("EPANET report suppression failed (rc %s/%s); "
                               "epanet.rpt will grow across reused episodes", _rc1, _rc2)
        except Exception as _exc:  # pragma: no cover - toolkit build without the symbols
            logger.warning("EPANET report suppression unavailable: %s", _exc)
        self._tk.ENopenH()
        self._tk.ENinitH(0)

        # Latch the .inp's native units (see the native-unit boundary note above).
        self._latch_flow_units()

        # Remove simple controls unless scenario says otherwise
        controls = dict(spec.controls or {})
        disable_controls = bool(controls.get("disable_epanet_controls", True))
        if disable_controls:
            for i in range(int(self._tk.ENgetcount(EN.CONTROLCOUNT)), 0, -1):
                self._tk.ENdeletecontrol(i)

        # Cache junction node indices in WNTR junction order
        self._junction_node_idx = np.asarray(
            [int(self._tk.ENgetnodeindex(jid)) for jid in self._junction_ids],
            dtype=np.int32,
        )

        # Cache tank node indices
        if self._tank_ids:
            self._tank_node_idx = np.asarray(
                [int(self._tk.ENgetnodeindex(tid)) for tid in self._tank_ids],
                dtype=np.int32,
            )

            # Tank geometry from the toolkit, in the same native units as the HEAD read
            # in _read_tank_levels. Per tank: elevation, max, min.
            tk = np.asarray(
                [[float(self._tk.ENgetnodevalue(int(node_idx), int(code)))
                  for code in (EN.ELEVATION, EN.MAXLEVEL, EN.MINLEVEL)]
                 for node_idx in self._tank_node_idx],
                dtype=np.float32,
            )
            # Convert all of them (and HEAD in _read_tank_levels) so level arithmetic
            # stays in one unit system and absolute levels come out in metres.
            self._tank_elevations = self._h_to_si(tk[:, 0])
            self._tank_max_levels = self._h_to_si(tk[:, 1])
            self._tank_min_levels = self._h_to_si(tk[:, 2])

    def _solve(self) -> None:
        """Solve at the current clock; sets ``_pda_convergence_failure`` when it fails.

        An unbalanced solve is only warning 1, which WNTR does not raise. Left alone,
        EPANET then halts (ENnextH returns 0) and the day reads as survived.
        """
        try:
            self._t_sec = int(self._tk.ENrunH())
            error = "unbalanced" if self._tk.errcode == 1 else None
        except Exception as e:
            error = e
        if error is not None:
            logger.warning("EPANET hydraulic solver failed at step %s: %s", self._step, error)
            self._pda_convergence_failure = True

    def _close_toolkit(self) -> None:
        if self._tk is None:
            return
        try:
            self._tk.ENcloseH()
        except Exception:
            pass
        try:
            self._tk.ENclose()
        except Exception:
            pass
        self._tk = None
        self._leak_orig = {}     # the project they belonged to is gone

    # ---------------- initial actuator state ----------------

    def _get_actuator_settings(self) -> Tuple[np.ndarray, np.ndarray]:
        """Current pump speeds (relative, 0 when closed) and PRV setpoints (m)."""
        from wntr.epanet.util import EN

        def read(link_id: str, code) -> float:
            return float(self._tk.ENgetlinkvalue(self._link_index[link_id], int(code)))

        speeds = [read(p, EN.SETTING) if read(p, EN.STATUS) > 0 else 0.0 for p in self._pump_ids]
        setpoints = [self._p_to_si(read(v, EN.SETTING)) for v in self._valve_ids]
        return np.array(speeds, dtype=np.float32), np.array(setpoints, dtype=np.float32)

    def _ensure_initial_actuator_state(self) -> None:
        """Open every pump at full speed and every PRV at its .inp setting."""
        from wntr.epanet.util import EN

        for link_id in self._pump_ids + self._valve_ids:
            idx = self._link_index[link_id] = int(self._tk.ENgetlinkindex(link_id))
            # STATUS resets SETTING, and an open PRV is in bypass until its setting is written again,
            # so read a PRV's first. Native units in and out.
            setting = 1.0 if link_id in self._pump_ids else float(self._tk.ENgetlinkvalue(idx, int(EN.SETTING)))
            self._tk.ENsetlinkvalue(idx, int(EN.STATUS), 1.0)
            self._tk.ENsetlinkvalue(idx, int(EN.SETTING), setting)

    def _read_link_status(self, link_ids: List[str]) -> np.ndarray:
        """1.0 for each open link (pump or valve), 0.0 for each closed one."""
        from wntr.epanet.util import EN

        return np.array([self._tk.ENgetlinkvalue(self._link_index[i], int(EN.STATUS)) > 0 for i in link_ids],
                        dtype=np.float32)

    def _read_junction_pressures(self) -> np.ndarray:
        raw = self._read_junction_pressures_raw()
        return self._sanitize_pressures(raw)

    def _read_junction_pressures_raw(self) -> np.ndarray:
        if self._junction_node_idx is None:
            return np.zeros((0,), dtype=np.float32)
        from wntr.epanet.util import EN

        # EPANET called directly: WNTR's per-call wrapper is most of the cost of this read
        tk, value, code = self._tk, ctypes.c_double(), int(EN.PRESSURE)
        read, project, ref = tk.ENlib.EN_getnodevalue, tk._project, ctypes.byref(value)
        out = np.empty((self._junction_node_idx.shape[0],), dtype=np.float32)
        for i, node_idx in enumerate(self._junction_node_idx.tolist()):
            tk.errcode = read(project, node_idx, code, ref)
            if tk.errcode:
                tk._error()
            out[i] = value.value
        # EN.PRESSURE is native (psi under GPM). This is the only entry point for
        # junction pressure, so converting here covers every consumer.
        return self._p_to_si(out)

    def _sanitize_pressures(self, pressures: np.ndarray) -> np.ndarray:
        if pressures.size == 0:
            self._reset_pressure_guard()
            return pressures

        raw = pressures.astype(np.float64, copy=False)
        finite_mask = np.isfinite(raw)
        abs_mask = np.abs(raw) > _PRESSURE_HARD_INVALID_ABS
        invalid_mask = (~finite_mask) | abs_mask

        if np.any(invalid_mask):
            idx = int(np.flatnonzero(invalid_mask)[0])
            val = raw[idx]
            self._pressure_invalid = True
            self._pressure_invalid_index = idx
            self._pressure_invalid_value = float(val) if np.isfinite(val) else float("nan")
            if not np.isfinite(val):
                self._pressure_invalid_reason = "nan_or_inf"
            else:
                self._pressure_invalid_reason = "abs_gt_hard"
        else:
            self._pressure_invalid = False
            self._pressure_invalid_reason = None
            self._pressure_invalid_index = None
            self._pressure_invalid_value = None

        clip_lo, clip_hi = _PRESSURE_CLIP_LO, _PRESSURE_CLIP_HI
        sanitized = np.nan_to_num(raw, nan=clip_lo, neginf=clip_lo, posinf=clip_hi)
        clipped = np.clip(sanitized, clip_lo, clip_hi).astype(np.float32)

        clip_mask = (~finite_mask) | (raw < clip_lo) | (raw > clip_hi)
        self._pressure_clip_count = int(np.count_nonzero(clip_mask))

        return clipped

    def _read_tank_levels(self) -> np.ndarray | None:
        """Read current tank levels (m) as HEAD - ELEVATION.

        EN.TANKLEVEL returns the initial level, not the current one, during an
        extended-period simulation.
        """
        if self._tank_node_idx is None or self._tank_node_idx.size == 0:
            return None
        if self._tank_elevations is None:
            return None
        from wntr.epanet.util import EN

        # HEAD is native (feet under GPM); _tank_elevations is already SI.
        head = np.array([self._tk.ENgetnodevalue(int(i), int(EN.HEAD)) for i in self._tank_node_idx])
        return (self._h_to_si(head) - self._tank_elevations).astype(np.float32)

    def _compute_tank_level_fracs(self, tank_levels: np.ndarray | None) -> np.ndarray | None:
        """Compute tank levels as fraction of usable capacity."""
        if tank_levels is None or self._tank_max_levels is None:
            return None
        # Fraction of usable capacity (max - min)
        usable = self._tank_max_levels - self._tank_min_levels
        current = tank_levels - self._tank_min_levels
        return np.clip(current / np.maximum(usable, 1e-6), 0.0, 1.0)

    def _reset_pressure_guard(self) -> None:
        self._pressure_invalid = False
        self._pressure_invalid_reason = None
        self._pressure_invalid_index = None
        self._pressure_invalid_value = None
        self._pressure_clip_count = 0
