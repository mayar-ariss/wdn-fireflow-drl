"""Scenario application for ``EpanetControlEnv``: the per-episode .inp, base
demands, fire injection and the fire impact chain (leaks, pump power).
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

import numpy as np

from wds.scenarios.scenario_spec import ScenarioSpec

logger = logging.getLogger(__name__)

_PATTERN_FLOOR = 0.05
"""Minimum demand pattern multiplier.

Prevents fire demand injection artifacts: (1) division by near-zero inflating
BASEDEMAND by up to 7 785x, (2) EPANET multiplying injected demand by
zero-valued patterns, silently zeroing fire delivery.  Floor of 0.05 caps max
inflation at 20x.  Side effect: junctions with true zero demand at certain
timesteps get ~5% of base demand added (~0.07-0.3 L/s per junction),
negligible vs system total of ~560 L/s.
"""


def observed_ids(wn) -> Dict[str, list]:
    """The junctions, tanks, pumps and PRVs the env observes and controls, in .inp
    order, never sorted: it is the observation layout. Every pump; every PRV."""
    return {"junctions": list(wn.junction_name_list), "tanks": list(wn.tank_name_list),
            "pumps": list(wn.pump_name_list),
            "prvs": [v for v in wn.valve_name_list if str(wn.get_link(v).valve_type) == "PRV"]}


class ScenarioMixin:
    """Mixin of :class:`wds.envs.epanet_control.EpanetControlEnv`; reads and writes its state."""

    def _cache_base_demands(self) -> None:
        from wntr.epanet.util import EN

        base = np.zeros((self._junction_node_idx.shape[0],), dtype=np.float64)
        for i, node_idx in enumerate(self._junction_node_idx):
            try:
                base[i] = float(self._tk.ENgetnodevalue(int(node_idx), int(EN.BASEDEMAND)))
            except Exception:
                base[i] = 0.0
        self._written_demands = base     # native units, what the open project holds
        # EN.BASEDEMAND is native (GPM); convert once so the attribute really is m3/s.
        self._base_demands_m3s = self._q_to_si(base)
        # Clean copy for the model-reuse fast path (fire injection mutates
        # BASEDEMAND in the open project; ENinitH does not restore it).
        self._clean_base_demands_m3s = self._base_demands_m3s.copy()
        self._junction_index = {jid: i for i, jid in enumerate(self._junction_ids)}

    def _model_signature(self, spec: "ScenarioSpec") -> str:
        """Canonical signature of everything `_write_modified_inp` bakes into
        the per-episode model. Two episodes with equal signatures produce
        byte-identical .inp files, so the open EPANET project can be reused.
        """
        tank_mode = str(getattr(self, "initial_tank_mode", "full") or "full").lower()
        payload = {
            "inp": str(self.inp_path),
            "dt": int(spec.dt_minutes),
            "hz": int(spec.horizon_steps),
            "demand": spec.demand or {},
            "controls": spec.controls or {},
            "tank_mode": tank_mode,
        }
        return json.dumps(payload, sort_keys=True, default=str)

    def _write_base_demands(self, demands_m3s: np.ndarray) -> None:
        """Write BASEDEMAND where it differs from the last write; the only writer of it."""
        from wntr.epanet.util import EN

        native = self._q_from_si(demands_m3s)       # EN.BASEDEMAND takes the native flow unit (GPM)
        for i in np.flatnonzero(native != self._written_demands):
            self._tk.ENsetnodevalue(int(self._junction_node_idx[i]), int(EN.BASEDEMAND), float(native[i]))
        self._written_demands = native

    def _restore_base_demands(self) -> None:
        """Write the clean base demands back into the open project (fast path)."""
        self._write_base_demands(self._clean_base_demands_m3s)

    def _clear_impacts(self) -> None:
        """Undo the last episode's ``fire.impacts``. Emitter coefficients survive
        ENinitH on the model-reuse fast path, so restore the originals, BEFORE
        ENinitH there (it seeds each node's emitter flow from its coefficient)."""
        from wntr.epanet.util import EN
        for node_idx, native in getattr(self, "_leak_orig", {}).items():
            self._tk.ENsetnodevalue(node_idx, int(EN.EMITTER), native)
        self._leak_orig: Dict[int, float] = {}
        self._leak_coef_si: Dict[str, float] = {}
        self._pumps_out: Dict[str, float] = {}
        self._demand_scale = np.ones(len(self._junction_ids))

    def _apply_impacts(self, step: int) -> None:
        """Apply this step's ``fire.impacts`` (wds/fire/chain.py): open services
        as emitters, the lost structures' domestic demand, pumps without power. A pump without
        power is held off; ``catalog.write_setting`` keeps the agent's latest
        command for it, which is restored when power returns."""
        imp = (self._current.fire or {}).get("impacts") if self._current is not None else None
        if not imp:
            return
        from wntr.epanet.util import EN
        from wds.envs.catalog import ACTUATOR_TYPE_PUMP, write_setting

        coef: Dict[str, float] = {}
        for lk in imp.get("leaks", []):
            if int(lk["start_step"]) <= step < int(lk["end_step"]):
                coef[lk["junction"]] = coef.get(lk["junction"], 0.0) + float(lk["coef_si"])
        for jid in set(coef) | set(self._leak_coef_si):
            c = coef.get(jid, 0.0)
            if c == self._leak_coef_si.get(jid, 0.0):
                continue
            node_idx = int(self._tk.ENgetnodeindex(str(jid)))
            if node_idx not in self._leak_orig:
                if self._emitter_exponent != 0.5:
                    raise ValueError(
                        f"fire leaks are sized for EMITTER EXPONENT 0.5 (q = C sqrt(p)), but "
                        f"{self.inp_path} sets {self._emitter_exponent}, which EPANET applies to "
                        "every emitter; decide how a leak maps onto that exponent first")
                self._leak_orig[node_idx] = float(self._tk.ENgetnodevalue(node_idx, int(EN.EMITTER)))
            # q = C sqrt(p): C in m3/s per m^0.5 -> native flow per (native pressure)^0.5.
            # EPANET 2.2 stops updating a node's emitter flow at coefficient 0 but keeps
            # reporting the last one in EN.DEMAND, so "off" is a negligible coefficient.
            native = self._leak_orig[node_idx] + c * float(np.sqrt(self._u_pressure)) / self._u_flow
            self._tk.ENsetnodevalue(node_idx, int(EN.EMITTER), native or 1e-9)
            if c:
                self._leak_coef_si[jid] = c
            else:
                self._leak_coef_si.pop(jid, None)

        scale = np.ones(len(self._junction_ids))
        for lk in imp.get("leaks", []):
            if int(lk["start_step"]) <= step:
                scale[self._junction_index[lk["junction"]]] -= lk["n_services_lost"] / lk["n_services"]
        self._demand_scale = np.clip(scale, 0.0, 1.0)

        out = {p["pump"] for p in imp.get("pumps", [])
               if int(p["start_step"]) <= step < int(p["end_step"])}
        for pid in sorted(out - set(self._pumps_out)):
            link_idx = int(self._tk.ENgetlinkindex(str(pid)))
            command = float(self._tk.ENgetlinkvalue(link_idx, int(EN.SETTING)))
            write_setting(self, pid, ACTUATOR_TYPE_PUMP, 0.0)
            self._pumps_out[pid] = command
        for pid in sorted(set(self._pumps_out) - out):
            write_setting(self, pid, ACTUATOR_TYPE_PUMP, self._pumps_out.pop(pid))

    def _pattern_column(self, t_sec: int) -> int:
        """The ``_junction_pattern_mults`` column EPANET uses in a solve at ``t_sec``: the
        interval the clock is in. Not the step count, which ENnextH's extra stops at
        tank events push ahead of the clock."""
        col = int(t_sec) // (int(self._current.dt_minutes) * 60)
        return min(col, self._junction_pattern_mults.shape[1] - 1)

    def _apply_fire_uplift(self, step: int, solve_t_sec: int) -> None:
        """Inject this step's fire demand (absolute L/s) into BASEDEMAND.

        EPANET multiplies BASEDEMAND by the junction pattern and the demand
        multiplier, so the fire is divided by both first. ``solve_t_sec`` is the
        clock of the upcoming solve. Patterns come from
        ``_junction_pattern_mults``, floored to ``_PATTERN_FLOOR``.
        Sets ``fire_injected_total_lps`` (L/s).
        """
        if self._tk is None or self._junction_node_idx is None:
            return
        fire = dict(self._current.fire or {}) if self._current is not None else {}
        if str(fire.get("mode", "") or "") != "profile":
            self.fire_injected_total_lps = 0.0
            return

        uplift_by_j = self._fire_request_by_junction(step)
        uplift = np.zeros_like(self._base_demands_m3s, dtype=np.float64)
        total_lps = 0.0
        for jid, val in uplift_by_j.items():
            idx = self._junction_index.get(str(jid))
            if idx is None:
                raise ValueError(f"scenario {self._current.scenario_id} has a fire at {jid}, which is not a "
                                 f"junction of {self.inp_path}")
            v = float(val)
            if v <= 0.0:
                continue
            uplift[idx] = v / 1000.0
            total_lps += v

        if self._junction_pattern_mults is not None:
            uplift /= np.maximum(self._junction_pattern_mults[:, self._pattern_column(solve_t_sec)], _PATTERN_FLOOR)
        # The demand multiplier applies to the base, not to the absolute fire.
        uplift /= max(float(self._demand_multiplier), 1e-9)
        self._write_base_demands(self._base_demands_m3s * self._demand_scale + uplift)

        self.fire_injected_total_lps = float(total_lps)

    @staticmethod
    def _reject_unsupported_scenario_fields(spec: "ScenarioSpec") -> None:
        """Hard-fail on a fire mode, demand type or day length this env does not
        support, rather than silently ignore it."""
        fire = dict(getattr(spec, "fire", None) or {})
        demand = dict(getattr(spec, "demand", None) or {})
        scenario_id = getattr(spec, "scenario_id", "<unknown>")
        if str(fire.get("mode", "") or "") not in ("", "none", "profile"):
            raise ValueError(f"Scenario {scenario_id} uses fire mode {fire.get('mode')!r}; "
                             "only 'profile' is implemented.")
        if str(demand.get("type", "none")) != "none":
            raise ValueError(f"Scenario {scenario_id} asks for demand type {demand.get('type')!r}; "
                             "only 'none' is implemented.")
        if int(spec.dt_minutes) * int(spec.horizon_steps) > 24 * 60:
            # past 24 h the sin/cos clock repeats and no longer says how much of the day is left
            raise ValueError(f"Scenario {scenario_id} is longer than 24 h, which the agent's clock input "
                             "cannot tell apart")

    # ---------------- scenario -> INP via WNTR ----------------

    def _write_modified_inp(self, out_inp: str, spec: ScenarioSpec) -> None:
        import wntr

        if self.inp_path is None:
            raise ValueError(
                "inp_path must be set before running EPANET simulation. "
                "Provide inp_path in the environment config or constructor."
            )
        wn = wntr.network.WaterNetworkModel(self.inp_path)
        rules = [n for n, c in wn.controls() if not isinstance(c, wntr.network.controls.Control)]
        patterned = [p for p in wn.pump_name_list if wn.get_link(p).speed_pattern_name]
        if rules or patterned:
            raise ValueError(f"{self.inp_path} would override the agent: [RULES] {rules[:5]}, pumps with a speed "
                             f"pattern {patterned[:5]}; remove them from the model")

        dt_seconds = int(spec.dt_minutes) * 60
        wn.options.time.hydraulic_timestep = dt_seconds
        wn.options.time.report_timestep = dt_seconds
        wn.options.time.duration = int(spec.horizon_steps) * dt_seconds

        # === Configure Pressure-Dependent Analysis (PDA) ===
        # Cache [OPTIONS] DEMAND MULTIPLIER: EPANET also applies it to the fire written
        # into BASEDEMAND, so injection divides it out and delivery attribution uses it.
        self._demand_multiplier = float(
            getattr(wn.options.hydraulic, "demand_multiplier", 1.0) or 1.0)
        # one exponent for every emitter in EPANET: the model's own and the fire leaks
        self._emitter_exponent = float(wn.options.hydraulic.emitter_exponent)
        wn.options.hydraulic.demand_model = "PDA"
        wn.options.hydraulic.required_pressure = self.pda_required_pressure
        wn.options.hydraulic.minimum_pressure = self.pda_minimum_pressure
        wn.options.hydraulic.pressure_exponent = self.pda_pressure_exponent

        ids = observed_ids(wn)
        self._junction_ids = ids["junctions"]

        # Pump/valve I/O nodes: their pressures are solver artifacts, so termination ignores them.
        self._infra_node_ids: set = {
            n
            for link in map(wn.get_link, list(wn.pump_name_list) + list(wn.valve_name_list))
            for n in (link.start_node_name, link.end_node_name)
        }
        self._pump_ids = ids["pumps"]
        self._valve_ids = ids["prvs"]

        # Load per-junction pressure thresholds
        self._load_per_junction_thresholds()

        # Record tank ids and start each tank FULL, at max_level (tank geometry
        # is read from the toolkit in _open_toolkit, in the .inp's native units)
        self._tank_ids = ids["tanks"]
        for tank_id in self._tank_ids:
            tank = wn.get_node(tank_id)
            tank_max = float(getattr(tank, "max_level", 10.0))
            tank_min = float(getattr(tank, "min_level", 0.0))
            if tank_max - tank_min > 0:
                tank.init_level = tank_max

        # Cache demand pattern multipliers so fire injection can divide them out.
        n_steps = int(spec.horizon_steps) + 1
        n_junctions = len(self._junction_ids)
        pattern_mults = np.ones((n_junctions, n_steps), dtype=np.float64)
        # Track which WNTR pattern objects need flooring (pattern_name → object)
        _patterns_to_floor: dict[str, Any] = {}
        # Pattern period in minutes (typically 60).
        pattern_period_min = max(1, int(wn.options.time.pattern_timestep) // 60)

        for i, jid in enumerate(self._junction_ids):
            try:
                junction = wn.get_node(jid)
                if hasattr(junction, "demand_timeseries_list") and junction.demand_timeseries_list:
                    # Get the first (primary) demand's pattern
                    demand_ts = junction.demand_timeseries_list[0]
                    pat_name = getattr(demand_ts, "pattern_name", None)
                    if pat_name:
                        pattern = wn.get_pattern(pat_name)
                        if pattern is not None and hasattr(pattern, "multipliers"):
                            mults = np.asarray(pattern.multipliers, dtype=np.float64)
                            if len(mults) > 0:
                                # Index pattern by physical time, not step index.
                                for step in range(n_steps):
                                    hour_idx = int(step * int(spec.dt_minutes) / pattern_period_min) % len(mults)
                                    pattern_mults[i, step] = mults[hour_idx]
                                _patterns_to_floor[pat_name] = pattern
            except Exception:
                # Keep default of 1.0 if pattern lookup fails
                pass

        # Apply pattern floor: ensures EPANET never multiplies BASEDEMAND by
        # near-zero, and _apply_fire_uplift never divides by near-zero.
        n_clamped = int(np.sum(pattern_mults < _PATTERN_FLOOR))
        if n_clamped > 0:
            logger.debug(
                "Pattern floor %.4f applied: %d/%d entries clamped (%.1f%%)",
                _PATTERN_FLOOR, n_clamped, pattern_mults.size,
                100.0 * n_clamped / pattern_mults.size,
            )
        pattern_mults = np.maximum(pattern_mults, _PATTERN_FLOOR)
        self._junction_pattern_mults = pattern_mults

        # Write floored values back to WNTR pattern objects so the .inp file
        # that EPANET reads has the same floored multipliers.
        for pat_name, pattern in _patterns_to_floor.items():
            try:
                raw = np.asarray(pattern.multipliers, dtype=np.float64)
                floored = np.maximum(raw, _PATTERN_FLOOR)
                pattern.multipliers = floored.tolist()
            except Exception:
                pass

        # Newer WNTR versions have no WaterNetworkModel.write_inpfile; use the module-level writer.
        wntr.network.io.write_inpfile(wn, out_inp, version=2.2)

    def _fire_request_by_junction(self, step: int) -> Dict[str, float]:
        """This step's fire request (L/s by junction), summed over bursts. The
        per-step profile is authoritative: an unscripted step has no fire."""
        fire = (self._current.fire or {}) if self._current is not None else {}
        if str(fire.get("mode", "") or "") != "profile":
            return {}
        agg: Dict[str, float] = {}
        for burst in fire.get("bursts") or []:
            profile = burst.get("per_step_requested_lps") or {}
            # JSON stringifies the step keys; a spec built in code may not
            for jid, val in (profile.get(step) or profile.get(str(step)) or {}).items():
                agg[str(jid)] = agg.get(str(jid), 0.0) + float(val)
        return agg
