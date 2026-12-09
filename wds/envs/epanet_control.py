"""The simulator core: ``EpanetControlEnv`` (reset, step, observation).

Toolkit I/O, scenario application and scoring live in the mixins it
inherits from (``epanet_toolkit``, ``epanet_scenario``, ``epanet_scoring``).
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)

from wds.scenarios.scenario_spec import ScenarioSpec, coerce_scenario
from wds.envs.obs_utils import segment_bounds
from wds.envs.epanet_scenario import ScenarioMixin
from wds.envs.epanet_scoring import ScoringMixin
from wds.envs.epanet_toolkit import ToolkitMixin


# --------------- observation normalization helpers ---------------

def _normalize_linear_obs(
    values: np.ndarray, min_val: float, max_val: float
) -> np.ndarray:
    """Normalize *values* to [-1, 1] via ``2*(x - min)/(max - min) - 1``, clipped.

    The clip keeps out-of-range slots inside the advertised band (morganfield's
    two held-closed isolators sit at a 500 m setpoint). Those slots are constant
    over an episode, so clipping only shifts a first-layer bias.
    """
    out = 2.0 * (values - min_val) / (max_val - min_val) - 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _segment_meta(obs_map: dict, name: str) -> dict:
    """Return the *meta* dict for observation segment *name*."""
    for seg in obs_map.get("segments", []):
        if isinstance(seg, dict) and seg.get("name") == name:
            return seg.get("meta", {})
    return {}


class EpanetControlEnv(ToolkitMixin, ScenarioMixin, ScoringMixin):
    """Closed-loop, stepwise EPANET control environment (WNTR ENepanet toolkit wrapper).

    Builds a per-scenario .inp with WNTR (bursts fire is injected per step at
    runtime) and steps hydraulics via ENrunH/ENnextH. Actions set both EN_STATUS
    and EN_SETTING: pumps often start closed, and a speed alone does not open them.
    Observations are junction pressures (m) in WNTR junction order, or the full
    vector when an ``observation_map`` is injected.
    """

    def __init__(
        self,
        *,
        inp_path: str | None = None,
        dt_minutes: int = 60,
        horizon_steps: int = 24,
        customer_junctions_path: str | None = None,
        # Flat service-pressure floor for all customer junctions (AWWA's minimum is 14 m).
        service_pressure_min_m: float = 25.0,   # band is [25, 55]; every shipped config sets it
        pressure_clip_lo: float = -100.0,
        pressure_clip_hi: float = 200.0,
        pressure_hard_invalid_abs: float = 1.0e5,
        terminate_below_m: float | None = None,
        step_penalty_clip: float = 30.0,
        absorbing_charge_per_step: float | None = None,
        in_band_bonus_weight: float = 1.0,
        service_pressure_max_m: float = 55.0,
        # --- demand-weighted hinge reward ---
        hinge_cap_m: float = 25.0,
        hinge_weight_floor_lps: float = 0.01,
        # True: a solver failure is a truncation (bootstrapped, no charge), not a death.
        # Needs a bootstrapping trainer, or crashing the solver scores 0 and beats
        # surviving; train_ppo_cont.py refuses it without ``ppo.bootstrap_truncation``.
        solver_failure_is_truncation: bool = False,
        # Solve the final control step instead of re-scoring the previous state.
        # env_hinge.yaml sets True; ``reward_fingerprint`` stamps it.
        solve_final_step: bool = False,
        # Index the demand pattern by the EPANET clock, not the step counter: ENnextH
        # stops at tank events, so the clock can lag 300 x step by up to one interval.
        # env_hinge.yaml sets True; ``reward_fingerprint`` stamps it.
        pattern_index_by_clock: bool = False,
        # Tanks start full: a project convention matching the verified design, not a
        # tunable. The key stays because every config carries it.
        initial_tank_mode: str = "full",
        # === Pressure-Dependent Analysis (PDA), always on ===
        # Physical orifice parameters, not service thresholds. The required pressure
        # must match the band floor, or the reward scores a band PDA does not enforce.
        pda_required_pressure: float = 25.0,    # m - matches the band floor; below it delivery is curtailed
        pda_minimum_pressure: float = 0.1,      # m - zero delivery below this
        pda_pressure_exponent: float = 0.5,     # orifice relationship (Todini 2003)
        # === PRV observation normalization range ===
        prv_obs_range: tuple[float, float] | None = None,
    ):
        self._repo_root = Path(__file__).resolve().parents[2]
        # a falsy inp_path is kept as-is: reset raises a ValueError naming the fix
        self.inp_path = str(self._repo_root / inp_path) if inp_path else inp_path
        self.dt_minutes = int(dt_minutes)
        self.horizon_steps = int(horizon_steps)
        self._current: ScenarioSpec | None = None

        self.service_pressure_min_m = float(service_pressure_min_m)
        self._per_junction_thresholds: np.ndarray | None = None
        self.pressure_clip_lo = float(pressure_clip_lo)
        self.pressure_clip_hi = float(pressure_clip_hi)
        self.pressure_hard_invalid_abs = float(pressure_hard_invalid_abs)
        self.terminate_below_m = (
            float(terminate_below_m) if terminate_below_m is not None else None
        )
        #: Absorbing state: the live reward is clipped to +-step_penalty_clip, and every
        #: early termination costs absorbing_charge_per_step x remaining steps, once,
        #: so dying never beats surviving and returns compare across episode lengths.
        self.step_penalty_clip = float(step_penalty_clip)
        #: Absorbing rate per remaining step; defaults to ``step_penalty_clip``.
        #: ``_assert_absorbing_dominance`` requires it to be at least the worst live step.
        self.absorbing_charge_per_step = float(
            absorbing_charge_per_step if absorbing_charge_per_step is not None else step_penalty_clip)
        self.service_pressure_max_m = float(service_pressure_max_m)
        self.in_band_bonus_weight = float(in_band_bonus_weight)
        #: Per-junction cap (m) of the hinge reward; see ``_demand_weighted_deficit``.
        #: Zero margin is deliberate: the design's floor margin is under a metre, so a
        #: margin-graded score would move the quiet-day optimum off the design. Fire
        #: enters through the demand weights; a separate fire income would double-count it.
        self.hinge_cap_m = float(hinge_cap_m)
        #: Weight floor so a zero-demand customer junction still registers.
        self.hinge_weight_floor_lps = float(hinge_weight_floor_lps)
        self.solver_failure_is_truncation = bool(solver_failure_is_truncation)
        self.solve_final_step = bool(solve_final_step)
        self.pattern_index_by_clock = bool(pattern_index_by_clock)
        # dying must never beat surviving
        self._assert_absorbing_dominance()
        #: Demand-weighted band deficit of the LAST scored step, metres, >= 0,
        #: exposed as info["band_deficit_m"]; the reward is minus this.
        self.band_deficit_m = 0.0
        self.band_fraction = 0.0
        self._rc_in_band = 0.0
        # Tank initialization: tanks start full (see the note on the parameter)
        self.initial_tank_mode = str(initial_tank_mode).strip().lower()
        if self.initial_tank_mode != "full":
            raise ValueError(f"initial_tank_mode {initial_tank_mode!r} is not supported: tanks start full")


        # === Pressure-Dependent Analysis (PDA) Parameters ===
        self.pda_required_pressure = float(pda_required_pressure)  # Full delivery above this (min zone requirement)
        self.pda_minimum_pressure = float(pda_minimum_pressure)    # Zero delivery below this
        self.pda_pressure_exponent = float(pda_pressure_exponent)  # Orifice exponent (Todini 2003: 0.5)

        # === PRV observation normalization ===
        self.prv_obs_range: tuple[float, float] = prv_obs_range or (10.0, 80.0)

        # Fire-active flag for downstream consumers (avoids recomputation)
        self.fire_active = False

        # PDA convergence tracking
        self._pda_convergence_failure = False

        self._workdir = tempfile.mkdtemp(prefix=f"wdsrl_epanet_ctl_{os.getpid()}_")
        self._tmp_inp: str | None = None

        self._tk = None  # ENepanet instance
        # Native-unit conversion factors, latched by _latch_flow_units() when the
        # toolkit opens; seeded to the SI identity and unused before then.
        self._flow_units = None
        self._u_pressure = 1.0
        self._u_flow = 1.0
        self._u_head = 1.0
        self._t_sec = 0
        self._step = 0

        # Junction observation order (WNTR order)
        self._junction_ids: List[str] = []
        self._junction_node_idx: np.ndarray | None = None

        # Tank data
        self._tank_ids: List[str] = []
        self._tank_node_idx: np.ndarray | None = None
        self._tank_max_levels: np.ndarray | None = None
        self._tank_min_levels: np.ndarray | None = None
        self._tank_elevations: np.ndarray | None = None  # For computing current level from HEAD
        self._prev_tank_levels: np.ndarray | None = None  # For observation delta segment

        # Cached link indices for controlled actuators
        self._link_index: Dict[str, int] = {}
        self._pump_ids: List[str] = []
        self._valve_ids: List[str] = []

        # Fire metrics
        self._fire_min_pressure_m: float = 0.0  # Set when per-junction thresholds loaded
        self.fire_req_total_lps: float = 0.0
        self.fire_delivery_ratio: float = 0.0
        self.fire_pressure_min_m: float = 0.0
        self.fire_injected_total_lps: float = 0.0

        # Baseline demands for per-step burst injection (m3/s)
        self._base_demands_m3s: np.ndarray | None = None
        self._junction_index: Dict[str, int] = {}

        # Cached demand pattern multipliers: shape (n_junctions, n_timesteps)
        # Used to compensate fire demand injection so fire is absolute, not pattern-scaled
        self._junction_pattern_mults: np.ndarray | None = None

        # Pressure guard state (set per read)
        self._reset_pressure_guard()

        self._valve_type_by_id: Dict[str, str] = {}

        if customer_junctions_path is None:
            raise ValueError(
                "customer_junctions_path is required (specs/customer_junctions*.json)."
            )
        self._customer_junctions_path = str(self._repo_root / customer_junctions_path)
        self._customer_ids = self._load_customer_ids(self._customer_junctions_path)
        self._customer_idx: np.ndarray | None = None
        self._terminate_junction_idx: np.ndarray | None = None
        self._infra_node_ids: set = set()

        # Optional injected by training script env factory
        # self.observation_map = ...
        # self.action_meta = ...
        # self.rate_limit_config = ...

    # ---------------- public API ----------------

    def set_scenario(self, spec: ScenarioSpec | Dict[str, Any]) -> None:
        self._current = coerce_scenario(spec)

    def get_scenario(self) -> ScenarioSpec | None:
        return self._current

    def reset_with_scenario(self, spec: ScenarioSpec | Dict[str, Any]):
        self.set_scenario(spec)
        return self.reset(seed=self._current.seed if self._current else None)

    def reset(self, seed: int | None = None):
        if self._current is None:
            self._current = ScenarioSpec(
                scenario_id="default",
                seed=int(seed or 0),
                dt_minutes=self.dt_minutes,
                horizon_steps=self.horizon_steps,
                demand={"type": "none"},
                fire={"mode": "none"},
                controls={},
            )

        # Model reuse: when the per-episode .inp would be byte-identical, keep the open
        # project and reset with ENinitH + a base-demand restore instead of a rebuild.
        _sig = self._model_signature(self._current)
        _fast = (self._tk is not None
                 and getattr(self, "_model_sig", None) == _sig
                 and getattr(self, "_junction_node_idx", None) is not None
                 and getattr(self, "_clean_base_demands_m3s", None) is not None)
        self._model_reuse = bool(_fast)
        if not _fast:
            self._close_toolkit()
        self._step = 0
        self._t_sec = 0
        if not _fast:
            self._link_index = {}
            self._pump_ids = []
            self._valve_ids = []
        self.fire_req_total_lps = 0.0
        self.fire_delivery_ratio = 0.0
        self.fire_pressure_min_m = 0.0
        self.fire_injected_total_lps = 0.0
        # Clear per-episode scoring state, or the model-reuse fast path carries the
        # previous episode's values into this reset's info.
        self.fire_active = False
        self.negative_pressure_count = 0
        self.tank_min_level_frac = 1.0
        self.band_fraction = 0.0
        self.band_deficit_m = 0.0
        self._rc_in_band = 0.0
        if not _fast:
            self._base_demands_m3s = None
            self._junction_index = {}
        self._demand_multiplier = float(getattr(self, "_demand_multiplier", 1.0))
        self._customer_idx = None
        self._terminate_junction_idx = None
        self._prev_tank_levels = None  # For observation delta segment
        self._reset_pressure_guard()

        # Reject scenario schema fields this env does not implement (supply-side
        # failures, demand randomisation, the 'junctions' fire mode).
        self._reject_unsupported_scenario_fields(self._current)

        if _fast:
            # initflag 10 = EN_INITFLOW: re-initialize link flows rather than warm-start
            # from the last episode's, which can settle a scenario into the other
            # equilibrium. ENinitH does not restore the base demands fire injection
            # mutates, hence the explicit restore.
            self._model_reuse_count = int(getattr(self, "_model_reuse_count", 0)) + 1
            # emitters first: ENinitH seeds emitter flows from the coefficients it sees
            self._clear_impacts()
            self._tk.ENinitH(10)
            self._restore_base_demands()
            self._cache_base_demands()
        else:
            # Drop the previous episode's temp .inp, or one ~835 KB file accumulates per episode.
            prev_inp = getattr(self, "_tmp_inp", None)
            if prev_inp and os.path.exists(prev_inp):
                try:
                    os.remove(prev_inp)
                except OSError:
                    pass
            tmp_inp = os.path.join(
                self._workdir, f"scenario_{self._current.scenario_id}_{self._current.seed}.inp"
            )
            self._tmp_inp = tmp_inp
            self._write_modified_inp(tmp_inp, self._current)

            self._open_toolkit(tmp_inp, self._current)
            self._cache_base_demands()
            self._model_sig = _sig

        # Set the initial actuator state after ENinitH and before the first ENrunH.
        self._clear_impacts()
        self._ensure_initial_actuator_state()
        self._apply_impacts(self._step)

        # Solve at t=0
        self._apply_fire_uplift(self._step)
        self._pda_convergence_failure = False
        try:
            self._t_sec = int(self._tk.ENrunH())
        except Exception as e:
            # PDA can fail to converge in extreme pressure scenarios
            logger.warning(f"EPANET hydraulic solver failed at t=0: {e}")
            self._pda_convergence_failure = True
            self._t_sec = 0

        # customer indices for reward/metrics
        self._customer_idx = self._compute_customer_indices()

        # Termination pressure check: customer junctions minus pump/valve I/O
        # nodes whose pressures are EPANET solver artifacts, not service failures.
        self._terminate_junction_idx = self._compute_terminate_junction_idx()

        pressures = self._read_junction_pressures()
        obs = self._build_observation(pressures)
        # Score the t = 0 solve, without charging a reward: eval_baselines.record_step_metrics
        # consumes the reset info as a real step, so defaults would misreport it.
        if pressures.size and self._customer_idx is not None and self._customer_idx.size:
            _svc = self._compute_service_metrics(pressures)
            _cust = pressures[self._customer_idx]
            _above = float((_cust > float(self.service_pressure_max_m)).mean()) if _cust.size else 0.0
            self.band_fraction = max(0.0, 1.0 - float(_svc["service_violation_frac"]) - _above)
            self.band_deficit_m = self._demand_weighted_deficit(pressures)
            _tl = self._read_tank_levels()
            if _tl is not None and np.asarray(_tl).size:
                _tf = self._compute_tank_level_fracs(_tl)
                if _tf is not None and _tf.size:
                    self.tank_min_level_frac = float(_tf.min())
            self.fire_active = bool(self._fire_request_by_junction(0))
        info = self._build_info(obs_pressures=pressures)
        return obs, info

    def step(self):
        """Advance one control step. Actuation is written by the wrapper
        (``wds.envs.catalog.write_setting``) before this call."""
        if self._current is None or self._tk is None:
            raise RuntimeError("Environment must be reset before stepping.")

        self._step += 1

        # Advance to next hydraulic event
        tstep = int(self._tk.ENnextH())
        _horizon = int(self._current.horizon_steps)
        done = (tstep <= 0) or (self._step >= _horizon)
        # At the horizon ENnextH returns tstep == 0, so by default the last step
        # re-scores the previous state. `solve_final_step` solves it instead; it is
        # opt-in and stamped because it changes every surviving episode's return.
        _solve_this_step = (self._step <= _horizon) if self.solve_final_step else (not done)
        if _solve_this_step:
            self._apply_impacts(self._step)

            # Solve hydraulics at the advanced time. ENnextH has already moved
            # the clock, so the upcoming solve lands at `t_sec + tstep`.
            self._apply_fire_uplift(self._step, solve_t_sec=int(self._t_sec) + int(max(tstep, 0)))
            try:
                self._t_sec = int(self._tk.ENrunH())
            except Exception as e:
                # PDA can fail to converge in extreme pressure scenarios
                logger.warning(f"EPANET hydraulic solver failed at step {self._step}: {e}")
                self._pda_convergence_failure = True
                done = True  # End episode early on convergence failure

        done = done or bool(self._pda_convergence_failure)

        pressures = self._read_junction_pressures()
        obs = self._build_observation(pressures)

        # Observation guard: a NaN/Inf or a wrong shape raises instead of reaching
        # the policy. Both are asserts, so `python -O` strips them.
        obs_map = getattr(self, "observation_map", None)
        if isinstance(obs_map, dict):
            _obs_dim = int(obs_map.get("obs_dim", 0))
            assert obs.shape == (_obs_dim,), (
                f"obs shape {obs.shape} != contract ({_obs_dim},)"
            )
            assert np.all(np.isfinite(obs)), (
                f"NaN/Inf in obs at step {self._step}"
            )

        reward = float(self._compute_reward_from_pressures(pressures))

        # --- absorbing state: bound the live step; charge one death -------
        _clipC = float(self.step_penalty_clip)
        _clipped = float(np.clip(reward, -_clipC, _clipC))
        self._rc_step_clip = _clipped - reward
        reward = _clipped
        _absorb_pen = -float(self.absorbing_charge_per_step) * max(
            1, int(self._current.horizon_steps) - self._step)
        _absorb_used = False
        if self._pressure_invalid:
            self._rc_pressure_invalid = _absorb_pen
            _absorb_used = True
            reward += self._rc_pressure_invalid
            done = True
        else:
            self._rc_pressure_invalid = 0.0
        # PDA convergence failure handling
        if self._pda_convergence_failure:
            if self.solver_failure_is_truncation:
                # A NUMERICAL failure is not a hydraulic collapse: no charge,
                # and WDSEnv reports it as `truncated` (value bootstrapped).
                self._rc_pda_failure = 0.0
            else:
                self._rc_pda_failure = 0.0 if _absorb_used else _absorb_pen
                _absorb_used = True
            reward += self._rc_pda_failure
            done = True
        else:
            self._rc_pda_failure = 0.0
        info = self._build_info(obs_pressures=pressures)
        info["pda_convergence_failure"] = self._pda_convergence_failure
        if self._pressure_invalid:
            info["pressure_invalid_penalty"] = float(self._rc_pressure_invalid)
        if self.terminate_below_m is not None and isinstance(info, dict):
            # Service junctions only (see _compute_terminate_junction_idx).
            _t_idx = getattr(self, "_terminate_junction_idx", None)
            if _t_idx is not None and _t_idx.size > 0:
                min_p = float(np.min(pressures[_t_idx]))
            else:
                min_p = float(info["service_min_pressure_m"])
            if np.isfinite(min_p) and min_p < float(self.terminate_below_m):
                done = True
                penalty = 0.0 if _absorb_used else _absorb_pen
                _absorb_used = True
                reward += penalty
                info["terminate_penalty"] = penalty
                info["terminate_violation"] = True
        # Signed parts of the raw (pre-reward_scale) reward:
        # sum(reward_components.values()) == reward. WDSEnv applies reward_scale downstream.
        info["band_fraction"] = float(getattr(self, "band_fraction", 0.0))
        info["solver_failure_truncated"] = bool(
            self._pda_convergence_failure and self.solver_failure_is_truncation)
        info["reward_components"] = {
            "in_band_income": float(getattr(self, "_rc_in_band", 0.0)),
            "step_clip_correction": float(getattr(self, "_rc_step_clip", 0.0)),
            "pressure_invalid": float(getattr(self, "_rc_pressure_invalid", 0.0)),
            "pda_convergence_failure": float(getattr(self, "_rc_pda_failure", 0.0)),
            "early_termination": float(info.get("terminate_penalty", 0.0)),
        }
        info["reward_total"] = float(reward)

        # Termination reason, in the priority order of the checks above.
        if done:
            if self._pressure_invalid:
                info["termination_reason"] = "pressure_invalid"
            elif self._pda_convergence_failure:
                info["termination_reason"] = "pda_failure"
            elif info.get("terminate_violation", False):
                info["termination_reason"] = "terminate_below_m"
            else:
                info["termination_reason"] = "horizon"
            info["episode_step"] = int(self._step)
        return obs, reward, done, info

    # Valve SETTING depends on type: PRV/PSV/PBV carry a pressure, TCV a loss
    # coefficient K, FCV a flow. The shipped network has only PRVs.
    _VALVE_SETTING_PRESSURE = frozenset({"PRV", "PSV", "PBV"})

    def close(self) -> None:
        """Release the toolkit and remove this env's temp workdir (gym API)."""
        self._close_toolkit()
        wd = getattr(self, "_workdir", None)
        if wd and os.path.isdir(wd):
            import shutil
            shutil.rmtree(wd, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---------------- obs / info / reward ----------------

    def _build_observation(self, pressures: np.ndarray | None = None) -> np.ndarray:
        """Build the full observation vector with all 9 segments, normalized.

        Layout and sizes come from ``observation_map.json``
        (``validate_observation_contract`` raises on a mismatch). On the shipped
        morganfield design (obs_dim 628):

          1. junction_service      [0:298]     pressures, m
          2. tank_levels           [298:301]   m
          3. tank_level_deltas     [301:304]   m per control interval
          4. time_features         [304:306]   sin/cos of the hour
          5. pump_speeds           [306:311]   relative speed
          6. pump_status           [311:316]   binary 0/1
          7. valve_settings        [316:323]   per-type normalised
          8. valve_status          [323:330]   binary 0/1
          9. junction_fire_request [330:628]   L/s

        Segments are raw unless ``env.observation_norm`` maps them onto [-1, 1]
        via ``wds.envs.env.OBS_SEGMENT_RANGES``.
        """
        obs_map = getattr(self, "observation_map", None)
        if not isinstance(obs_map, dict):
            return pressures

        obs_dim = int(obs_map.get("obs_dim", 0))
        obs = np.zeros((obs_dim,), dtype=np.float32)

        # -- gather data once --------------------------------------------------
        tank_levels = self._read_tank_levels()           # (n_tanks,) metres or None
        pump_speeds, valve_settings = self._get_actuator_settings()
        fire_by_j = self._fire_request_by_junction(self._step)

        def put(name: str, values: np.ndarray | None) -> None:
            """Copy *values* raw into segment *name*, truncated to its length."""
            bounds = segment_bounds(obs_map, name)
            if bounds is None or values is None:
                return
            start, length = bounds
            take = min(int(length), values.shape[0])
            obs[start : start + take] = values[:take]

        # -- 1. junction_service ------------------------------------------------
        put("junction_service", pressures)

        # -- 2. tank_levels -----------------------------------------------------
        put("tank_levels", tank_levels)

        # -- 3. tank_level_deltas -----------------------------------------------
        if tank_levels is not None:
            if self._prev_tank_levels is not None:
                deltas = tank_levels - self._prev_tank_levels
            else:
                deltas = np.zeros_like(tank_levels)
            put("tank_level_deltas", deltas)

        # -- 4. time_features ---------------------------------------------------
        bounds = segment_bounds(obs_map, "time_features")
        if bounds:
            start, length = bounds
            t_hours = self._step * self.dt_minutes / 60.0
            angle = 2.0 * np.pi * t_hours / 24.0
            obs[start] = np.float32(np.sin(angle))
            if length > 1:
                obs[start + 1] = np.float32(np.cos(angle))

        # -- 5. pump_speeds -----------------------------------------------------
        put("pump_speeds", pump_speeds)

        # -- 6. pump_status (binary) --------------------------------------------
        bounds = segment_bounds(obs_map, "pump_status")
        if bounds and self._pump_ids:
            start, length = bounds
            status = self._read_link_status(self._pump_ids)
            take = min(int(length), status.shape[0])
            obs[start : start + take] = status[:take]

        # -- 7. valve_settings (per-type normalization) -------------------------
        bounds = segment_bounds(obs_map, "valve_settings")
        if bounds and valve_settings.size > 0:
            start, length = bounds
            take = min(int(length), valve_settings.shape[0])
            norm_vs = np.zeros(take, dtype=np.float32)
            for vi in range(take):
                raw = float(valve_settings[vi])
                vid = self._valve_ids[vi] if vi < len(self._valve_ids) else ""
                vtype = self._valve_type_by_id.get(vid, "").upper()
                if vtype == "PRV":
                    lo, hi = self.prv_obs_range
                    norm_vs[vi] = _normalize_linear_obs(
                        np.float32(raw), lo, hi
                    )
                else:
                    norm_vs[vi] = np.float32(raw)
            obs[start : start + take] = norm_vs

        # -- 8. valve_status (binary) -------------------------------------------
        bounds = segment_bounds(obs_map, "valve_status")
        if bounds and self._valve_ids:
            start, length = bounds
            status = self._read_link_status(self._valve_ids)
            take = min(int(length), status.shape[0])
            obs[start : start + take] = status[:take]

        # -- 9. junction_fire_request -------------------------------------------
        bounds = segment_bounds(obs_map, "junction_fire_request")
        if bounds:
            start, length = bounds
            fire_vals = np.zeros((length,), dtype=np.float32)
            ids = _segment_meta(obs_map, "junction_fire_request").get("ids")
            if not isinstance(ids, list) or not ids:
                ids = obs_map.get("id_lists", {}).get("junction_ids", [])
            if ids:
                take = min(len(ids), int(length))
                for i in range(take):
                    fire_vals[i] = float(fire_by_j.get(str(ids[i]), 0.0))
            obs[start : start + length] = fire_vals

        # -- update prev tank levels for next step's delta ----------------------
        # _prev_tank_levels is used only here; reward/info paths never consume it.
        if tank_levels is not None:
            self._prev_tank_levels = tank_levels.copy()

        return obs

# ---------------- helpers ----------------

def make_env(**kwargs) -> EpanetControlEnv:
    return EpanetControlEnv(**kwargs)
