# wds/envs/epanet_control.py

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

from wds.scenarios.scenario_spec import ScenarioSpec, coerce_scenario
from wds.envs.obs_utils import segment_bounds


# --------------- demand-pattern floor ---------------

_PATTERN_FLOOR = 0.05
"""Minimum demand pattern multiplier.

Prevents fire demand injection artifacts: (1) division by near-zero inflating
BASEDEMAND by up to 7 785x, (2) EPANET multiplying injected demand by
zero-valued patterns, silently zeroing fire delivery.  Floor of 0.05 caps max
inflation at 20x.  Side effect: junctions with true zero demand at certain
timesteps get ~5% of base demand added (~0.07-0.3 L/s per junction),
negligible vs system total of ~560 L/s.
"""

# --------------- observation normalization helpers ---------------

def _normalize_linear_obs(
    values: np.ndarray, min_val: float, max_val: float
) -> np.ndarray:
    """Normalize *values* to [-1, 1] via ``2*(x - min)/(max - min) - 1``, CLIPPED.

    Without the clip an out-of-range value leaves the advertised [-1, 1] band
    silently: morganfield's two held-closed isolators sit at a 500 m setpoint
    and, against ``prv_obs_range = (10, 80)``, would land at exactly 13.0.

    Those two slots are CONSTANT over an episode -- both isolators are excluded
    from the action space on both the multi-discrete and continuous tracks --
    so clipping cannot change what the policy learns beyond a first-layer bias
    shift. The ``junction_service`` features carry raw metres and
    ``junction_fire_request`` raw L/s; see ``env.observation_norm`` and
    ``OBS_SEGMENT_RANGES`` in wds/envs/env.py.
    """
    out = 2.0 * (values - min_val) / (max_val - min_val) - 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _segment_meta(obs_map: dict, name: str) -> dict:
    """Return the *meta* dict for observation segment *name*."""
    for seg in obs_map.get("segments", []):
        if isinstance(seg, dict) and seg.get("name") == name:
            return seg.get("meta", {})
    return {}


class EpanetControlEnv:
    """
    Closed-loop, stepwise EPANET control environment (WNTR ENepanet toolkit wrapper).

    Key behaviors:
    - Builds a scenario-specific INP using WNTR (bursts fire is injected per step at runtime).
    - Opens EPANET toolkit and steps hydraulics via ENrunH/ENnextH.
    - Applies actions by setting both EN_STATUS and EN_SETTING where appropriate.
      (critical: pumps often start CLOSED; setting speed alone does not open them)

    Observations:
    - By default: junction pressure head (m) for junctions, ordered by WNTR wn.junction_name_list.
    - If observation_map is injected: fills "junction_service" segment.
    """

    def __init__(
        self,
        *,
        inp_path: str | None = None,
        dt_minutes: int = 60,
        horizon_steps: int = 24,
        seed: int = 0,
        action_catalog_path: str | None = None,
        customer_junctions_path: str | None = None,
        # Flat service-pressure floor applied to all customer junctions.
        # AWWA recommends >= 14 m at all points during peak hourly demand or
        # firefighting conditions.
        service_pressure_min_m: float = 25.0,   # band is [25, 55]. Every shipped config sets it explicitly; this default only guards a config that forgets.
        pressure_clip_lo: float = -100.0,
        pressure_clip_hi: float = 200.0,
        pressure_hard_invalid_abs: float = 1.0e5,
        pressure_invalid_penalty: float = -5.0,  # "ratio" or "absolute"  # L/s normalization for absolute mode
        terminate_below_m: float | None = None,
        terminate_penalty: float = -1.0,
        terminate_penalty_per_step: float | None = None,
        step_penalty_clip: float | None = None,
        absorbing_charge_per_step: float | None = None,
        in_band_bonus_weight: float = 2.0,
        service_pressure_max_m: float = 55.0,
        fire_reward_weight: float = 10.0,
        # --- graded band score (OPT-IN, default reproduces the shipped reward) ---
        band_score_mode: str = "indicator",
        band_saturation_m: float = 40.0,
        band_over_margin_m: float = 25.0,
        band_quantile: float = 0.05,
        # --- demand-weighted hinge (OPT-IN via
        #     band_score_mode="demand_weighted_hinge") ---
        hinge_cap_m: float = 25.0,
        hinge_weight_floor_lps: float = 0.01,
        storage_tte_weight: float = 0.0,
        storage_tte_horizon_steps: int = 24,
        # A hydraulic-solver failure is a TRUNCATION (bootstrap, no charge)
        # rather than a death when True. Default keeps the shipped semantics.
        #
        # ONLY SOUND WITH A BOOTSTRAPPING TRAINER. With no charge and a reward
        # bounded above by 0 (the hinge), an unbootstrapped truncation scores
        # exactly 0 for every remaining step, which weakly dominates any
        # surviving continuation -- i.e. it pays to crash the solver. The
        # continuous trainer REFUSES to start when this is set without
        # ``ppo.bootstrap_truncation`` (scripts/train_ppo_cont.py).
        solver_failure_is_truncation: bool = False,
        # Solve the FINAL control step (t == duration) instead of re-scoring the
        # previous step's state. Default False; env_hinge*.yaml set True, and
        # ``reward_fingerprint`` stamps it.
        solve_final_step: bool = False,
        # Index the demand pattern by the EPANET CLOCK rather than by the step
        # counter. They are not the same: ENnextH stops at intermediate tank
        # events, so a control step can advance less than one interval and the
        # clock falls behind 300 x step by up to one whole interval. Default
        # False; env_hinge*.yaml set True, and ``reward_fingerprint`` stamps it.
        pattern_index_by_clock: bool = False,
        initial_actuation_mode: str = "max",
        initial_valve_mode: str | None = None,
        initial_pump_range: tuple[float, float] | None = None,
        initial_prv_range: tuple[float, float] | None = None,
        # Tank initialization.
        # Tanks START FULL. This is a hard project convention, not a tunable
        # default: the shipped .inp carries init_level = max_level, and the training env
        # must evaluate the same system the design was verified on, so "full" is
        # the only mode; the key stays because every config carries it.
        initial_tank_mode: str = "full",
        # Emergency constraint parameters
        tank_critical_level_frac: float = 0.20,
        # === Pressure-Dependent Analysis (PDA) ===
        # PDA mode makes hydraulic delivery physically realistic under pressure stress.
        # These are PHYSICAL parameters (orifice hydraulics), NOT service thresholds.
        demand_model: str = "PDA",              # "PDA" or "DDA"
        # These defaults must match the band floor and the stamped PDA defaults.
        # A required pressure below `service_pressure_min_m` would SCORE a band
        # the delivery physics does not enforce, and
        # REWARD_FINGERPRINT_DYNAMICS_DEFAULTS omits pda_minimum_pressure from
        # the stamp when it equals 0.1, so any other default would run a config
        # omitting the key under a stamp claiming 0.1. Every shipped config sets
        # all three explicitly.
        pda_required_pressure: float = 25.0,    # m - matches the band floor. DELIVERY
                                                # PHYSICS under PDA, not just scoring:
                                                # a node below it is curtailed.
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
        self._rng = np.random.default_rng(int(seed))  # int(): seed=None must not mean "unseeded"
        self._current: ScenarioSpec | None = None

        # Flat service-pressure floor (AWWA: >= 14 m at all points during peak
        # demand or firefighting). Applied uniformly to all customer junctions
        # by _load_per_junction_thresholds() once junction IDs are known.
        self.service_pressure_min_m = float(service_pressure_min_m)
        self._per_junction_thresholds: np.ndarray | None = None
        self.pressure_clip_lo = float(pressure_clip_lo)
        self.pressure_clip_hi = float(pressure_clip_hi)
        self.pressure_hard_invalid_abs = float(pressure_hard_invalid_abs)
        self.pressure_invalid_penalty = float(pressure_invalid_penalty)
        self.fire_reward_weight = float(fire_reward_weight)
        self.terminate_below_m = (
            float(terminate_below_m) if terminate_below_m is not None else None
        )
        self.terminate_penalty = float(terminate_penalty)
        self.terminate_penalty_per_step = (
            float(terminate_penalty_per_step) if terminate_penalty_per_step is not None else None
        )
        #: ABSORBING-STATE reward mode. When set, the live per-step reward is
        #: clipped to [-step_penalty_clip, +step_penalty_clip], and EVERY early
        #: termination (pressure_invalid, PDA failure, service floor) costs
        #: exactly -absorbing_charge_per_step x remaining steps, once. Without it
        #: a fixed death penalty can be cheaper than struggling on, and a policy
        #: learns to collapse the solver and exit. In the clipped MDP dying can
        #: never beat surviving, and episode returns are comparable across
        #: episode lengths.
        self.step_penalty_clip = (
            float(step_penalty_clip) if step_penalty_clip is not None else None
        )
        #: The ABSORBING RATE, separate from the live clip; defaults to
        #: ``step_penalty_clip``. Under the income reward the charge need not
        #: exceed the live magnitude: live raw reward is
        #: ``in_band_bonus_weight * band_fraction + fire_reward_weight * ratio``
        #: with ``band_fraction = max(0, .)`` and ``ratio`` clipped to [0, 1],
        #: therefore live reward lies in [0, w_b + w_f] and is never negative, and
        #: surviving weakly dominates dying for ANY positive charge. A rate below
        #: the live maximum keeps that invariant and stops one extra step of
        #: life from outpricing one step of perfect fire service. Under
        #: the hinge, ``_assert_absorbing_dominance`` enforces the bound.
        self.absorbing_charge_per_step = (
            float(absorbing_charge_per_step)
            if absorbing_charge_per_step is not None
            else (float(step_penalty_clip) if step_penalty_clip is not None else None)
        )
        #: Income weights: reward = in_band_bonus_weight x
        #: band_fraction + fire_reward_weight x (delivered/requested).
        self.service_pressure_max_m = float(service_pressure_max_m)
        self.in_band_bonus_weight = float(in_band_bonus_weight)
        #: How the in-band income term scores pressure. ``"indicator"`` (the
        #: default) is a two-sided COUNT FRACTION of junctions inside
        #: [floor, cap]. ``"graded_quantile"`` is a low quantile of a
        #: per-junction GRADED score.
        #:
        #: WHY THE INDICATOR IS A WEAK SIGNAL: at the design posture
        #: ``band_fraction`` is EXACTLY 1.0 on most steps, so together with the
        #: fire ratio the raw reward is pinned at its maximum with ZERO gradient
        #: on most fire-active steps, and no reweighting repairs a reward that is
        #: constant there. The graded quantile does not saturate and separates
        #: steps approaching a collapse from safe steps; the indicator cannot.
        self.band_score_mode = str(band_score_mode)
        #: Pressure at which a junction's graded score reaches 1.0. Sits ABOVE the
        #: floor and INSIDE the band, which is the resolution of a trilemma: a
        #: score saturating anywhere in [floor, cap] reproduces the indicator's
        #: flatness, and one grading all the way to the cap makes the CAP the
        #: argmax and drives the network into over-pressure. 40 m = floor + 15 is
        #: a TUNABLE, not a derived quantity.
        self.band_saturation_m = float(band_saturation_m)
        #: Pressure above the cap at which the graded score reaches 0.
        self.band_over_margin_m = float(band_over_margin_m)
        #: Which order statistic of the per-junction score becomes the reward.
        #: The demand-weighted MEAN removes saturation but does NOT separate
        #: pre-collapse from safe steps because a mean washes out a few-node
        #: signal, and the hard MIN separates but takes only a few distinct
        #: values. The unweighted 5th percentile is both non-saturating and
        #: discriminating.
        self.band_quantile = float(band_quantile)
        #: ``"demand_weighted_hinge"``: the band term becomes a NEGATIVE,
        #: demand-weighted, zero-margin hinge in METRES:
        #:
        #:     h(p)   = min(cap, max(0, floor - p)) + min(cap, max(0, p - ceiling))
        #:     w_jt   = base_jt + fire_jt   [L/s requested at this step]
        #:     score  = - sum_j w_jt h(p_jt) / sum_j w_jt          in [-cap, 0]
        #:
        #: It is EXACTLY zero iff every demand-carrying customer junction is
        #: inside [floor, ceiling], so the verified design at a = 0 is the argmax
        #: on a quiet day (zero margin is deliberate: the design's full-day floor
        #: margin is under a metre, so any margin-graded score has its
        #: quiet-day optimum OFF the design). It grades the 25 -> 0 m descent
        #: continuously, and the fire enters through the weights, so a burning
        #: hydrant (31.5 L/s) carries ~97x a mean junction without a separate
        #: fire income. Under PDA(25/0.1/0.5) the fire ratio IS the
        #: demand-weighted Wagner fraction of hydrant pressure, so a fire income
        #: term would restate the band term at 5x weight.
        self.hinge_cap_m = float(hinge_cap_m)
        #: Weight floor so a zero-demand customer junction still registers.
        self.hinge_weight_floor_lps = float(hinge_weight_floor_lps)
        #: The storage time-to-empty tie-breaker is not implemented. Both keys
        #: stay accepted: env_hinge*.yaml carry them and the hinge
        #: reward_fingerprint hashes them from the config.
        if float(storage_tte_weight) != 0.0:
            raise ValueError("storage_tte_weight must be 0.0: the storage tie-breaker is not implemented")
        self.solver_failure_is_truncation = bool(solver_failure_is_truncation)
        self.solve_final_step = bool(solve_final_step)
        self.pattern_index_by_clock = bool(pattern_index_by_clock)
        # dying must never beat surviving
        self._assert_absorbing_dominance()
        #: Demand-weighted band deficit of the LAST scored step, metres, >= 0.
        #: Computed in EVERY mode (it is the evaluation endpoint) and exposed
        #: as info["band_deficit_m"]; only the hinge mode PAYS on it.
        self.band_deficit_m = 0.0
        self.band_fraction = 0.0
        self._rc_in_band = 0.0
        self.initial_actuation_mode = str(initial_actuation_mode)
        self.initial_valve_mode = (
            str(initial_valve_mode) if initial_valve_mode is not None else None
        )
        self.initial_pump_range = initial_pump_range
        self.initial_prv_range = initial_prv_range
        # Tank initialization: tanks start full (see the note on the parameter)
        self.initial_tank_mode = str(initial_tank_mode).strip().lower()
        if self.initial_tank_mode != "full":
            raise ValueError(f"initial_tank_mode {initial_tank_mode!r} is not supported: tanks start full")

        # Emergency constraint parameters
        self.tank_critical_level_frac = float(tank_critical_level_frac)

        # === Pressure-Dependent Analysis (PDA) Parameters ===
        # PDA makes hydraulic delivery pressure-responsive (physically realistic).
        # Below required_pressure, flow is curtailed; below minimum_pressure, zero flow.
        # These are PHYSICAL parameters (orifice hydraulics), NOT service thresholds.
        # Service thresholds are per-junction in the reward function.
        self.demand_model = str(demand_model).upper() if demand_model else "PDA"
        self.pda_required_pressure = float(pda_required_pressure)  # Full delivery above this (min zone requirement)
        self.pda_minimum_pressure = float(pda_minimum_pressure)    # Zero delivery below this
        self.pda_pressure_exponent = float(pda_pressure_exponent)  # Orifice exponent (Todini 2003: 0.5)

        # === PRV observation normalization ===
        self.prv_obs_range: tuple[float, float] = prv_obs_range or (10.0, 80.0)

        # Fire-active flag for downstream consumers (avoids recomputation)
        self.fire_active = False

        # PDA convergence tracking
        self._pda_convergence_failure = False
        self._pda_convergence_penalty = -100.0  # Large penalty for hydraulic failure

        self._workdir = tempfile.mkdtemp(prefix=f"wdsrl_epanet_ctl_{os.getpid()}_")
        self._tmp_inp: str | None = None

        self._tk = None  # ENepanet instance
        # Native-unit conversion factors, latched from the .inp by
        # _latch_flow_units() the moment the toolkit opens. Seeded to the SI
        # identity so attribute access is safe before any toolkit exists; they
        # are never USED in that state, because every consumer sits behind a
        # live self._tk.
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

        if action_catalog_path is None:
            raise ValueError(
                "action_catalog_path is required. "
                "Run onboard_network.py to generate specs."
            )
        self._action_catalog_path = str(self._repo_root / action_catalog_path)
        self._valve_type_by_id: Dict[str, str] = {}
        self._actions = self._load_actions(self._action_catalog_path)
        self.n_actions = len(self._actions)

        if customer_junctions_path is None:
            raise ValueError(
                "customer_junctions_path is required. "
                "Run onboard_network.py to generate specs."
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
        if seed is not None:
            self._rng = np.random.default_rng(seed)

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

        # --- MODEL REUSE: the per-episode .inp is byte-identical
        # across episodes whenever nothing scenario-specific is baked into it
        # (bursts fire is injected at runtime; demand type "none"; tanks full).
        # A reset then costs one ENinitH + a base-demand restore instead of a
        # fresh .inp write + ENopen. Any signature change falls back to the
        # full rebuild.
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
        # Per-episode scoring state must be cleared here, or the model-reuse
        # fast path carries it across episodes: a reused reset after a death
        # would report the DEAD episode's fire flag, negative-pressure count
        # and tank minimum on the new episode's reset info.
        self.fire_active = False
        self.negative_pressure_count = 0
        self.tank_min_level_frac = 1.0
        self.band_fraction = 0.0
        self.band_deficit_m = 0.0
        self._rc_in_band = 0.0
        self._rc_fire_income = 0.0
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
        self._reject_legacy_scenario_fields(self._current)

        if _fast:
            # Re-initialize the OPEN project. initflag 10 = EN_INITFLOW: link
            # flows are re-initialized from settings/diameters instead of
            # warm-starting from the PREVIOUS EPISODE'S terminal flows. With
            # flag 0 the t=0 Newton solve is warm-started from history, and on
            # a knife-edge scenario it settles into the OTHER equilibrium
            # (check-valve-shut pumps, bypassed PRV). Settings/statuses are
            # rewritten by _ensure_initial_actuator_state below; flows are the
            # one channel that would otherwise carry over. Base demands are the
            # one thing runtime fire injection mutates that ENinitH does not
            # restore, hence the explicit restore.
            self._model_reuse_count = int(getattr(self, "_model_reuse_count", 0)) + 1
            # emitters first: ENinitH seeds emitter flows from the coefficients it sees
            self._clear_impacts()
            self._tk.ENinitH(10)
            self._restore_base_demands()
            self._cache_base_demands()
        else:
            # The per-episode model is a TEMPORARY file: drop the previous episode's
            # before writing the next, or one ~835 KB .inp accumulates per episode
            # and parallel training fills the disk. `_close_toolkit()` has already
            # released it.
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

        # IMPORTANT: set initial actuator state AFTER ENinitH and BEFORE first ENrunH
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
        # SCORE THE t = 0 SOLVE, do not report defaults for it. The reset info is
        # consumed as a real step by `eval_baselines.record_step_metrics`, so
        # constant defaults (band_deficit_m = 0.0, band_fraction = 0.0,
        # tank_min_level_frac = 1.0) would assert an in-band state and a full
        # tank rather than measure them. These are the same quantities the
        # reward computes, without the reward itself being charged.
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
        mask = np.ones(self.n_actions, dtype=np.bool_)
        info = self._build_info(obs_pressures=pressures)
        return obs, mask, info

    def step(self, action: int):
        if self._current is None or self._tk is None:
            raise RuntimeError("Environment must be reset before stepping.")

        self._step += 1

        # Advance to next hydraulic event
        tstep = int(self._tk.ENnextH())
        _horizon = int(self._current.horizon_steps)
        done = (tstep <= 0) or (self._step >= _horizon)
        # THE FINAL CONTROL STEP. ENnextH returns tstep == 0 once the clock has
        # advanced TO the duration, and the gate `done = tstep <= 0 or step >=
        # horizon` then skips the solve, so the last control step re-scores the
        # previous step's stale state with no action applied: a phantom
        # transition whose reward, observation and termination test all
        # describe the previous step. `solve_final_step` solves it instead.
        #
        # STAMPED, NOT UNCONDITIONAL. Solving the last step changes the return of
        # every horizon-surviving episode by one live step and lets the
        # termination gate fire on a state the default path never solves, so
        # making it unconditional would silently move the default reward's
        # numbers while `reward_fingerprint` stayed put. `solve_final_step` is
        # False by default and True in env_hinge*.yaml, where it is stamped.
        #
        # NOTE the step counter is not the clock: ENnextH stops at intermediate
        # tank events, so on a scenario with such events the final step is solved
        # at the last hydraulic time reached, not necessarily at t == duration.
        # See `pattern_index_by_clock`.
        _solve_this_step = (self._step <= _horizon) if self.solve_final_step else (not done)
        if _solve_this_step:
            # Apply action at the current (advanced) time
            self._apply_action(int(action))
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

        # Observation guard: a NaN/Inf anywhere in the vector raises instead of
        # reaching the policy (junction pressures are already sanitised, the
        # other segments are not). The shape check restates how
        # _build_observation allocates the vector. Both are asserts, so
        # `python -O` strips them.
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

        # --- absorbing-state mode: bound the live per-step reward -----------
        _clipC = self.step_penalty_clip
        self._rc_step_clip = 0.0
        _absorb_pen = 0.0
        _absorb_used = False
        if _clipC is not None:
            _clipped = float(np.clip(reward, -float(_clipC), float(_clipC)))
            self._rc_step_clip = _clipped - reward
            reward = _clipped
            _absorb_pen = -float(self.absorbing_charge_per_step) * max(
                1, int(self._current.horizon_steps) - self._step)
        if self._pressure_invalid:
            if _clipC is not None:
                self._rc_pressure_invalid = 0.0 if _absorb_used else _absorb_pen
                _absorb_used = True
            else:
                self._rc_pressure_invalid = float(self.pressure_invalid_penalty)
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
            elif _clipC is not None:
                self._rc_pda_failure = 0.0 if _absorb_used else _absorb_pen
                _absorb_used = True
            else:
                self._rc_pda_failure = float(self._pda_convergence_penalty)
            reward += self._rc_pda_failure
            done = True
        else:
            self._rc_pda_failure = 0.0
        mask = np.ones(self.n_actions, dtype=np.bool_)
        info = self._build_info(obs_pressures=pressures)
        info["pda_convergence_failure"] = self._pda_convergence_failure
        if self._pressure_invalid:
            info["pressure_invalid_penalty"] = float(self._rc_pressure_invalid)
        if self.terminate_below_m is not None and isinstance(info, dict):
            # Compute termination min-pressure from service junctions only,
            # excluding pump/valve I/O nodes whose pressures are EPANET
            # solver artifacts (not service failures).
            _t_idx = getattr(self, "_terminate_junction_idx", None)
            if _t_idx is not None and _t_idx.size > 0:
                min_p = float(np.min(pressures[_t_idx]))
            else:
                min_p = float(info["service_min_pressure_m"])
            if np.isfinite(min_p) and min_p < float(self.terminate_below_m):
                done = True
                # Scale penalty by remaining steps so early termination is never
                # cheaper than surviving.  Without this, an episode terminated at
                # step 5 pays a fixed -1.0 but misses ~19 steps of accumulated
                # penalties, making crashing look better than struggling.
                if _clipC is not None:
                    penalty = 0.0 if _absorb_used else _absorb_pen
                    _absorb_used = True
                elif self.terminate_penalty_per_step is not None:
                    steps_remaining = int(self._current.horizon_steps) - self._step
                    penalty = float(self.terminate_penalty_per_step) * max(1, steps_remaining)
                else:
                    penalty = float(self.terminate_penalty)
                reward += penalty
                info["terminate_penalty"] = penalty
                info["terminate_violation"] = True
        # Per-component reward breakdown for diagnostics and logging.
        # Each value is the signed contribution to the raw (pre-reward_scale) reward.
        # Invariant: sum(reward_components.values()) == reward (this scalar),
        # where `reward` is the pre-scale total built above.  WDSEnv (wds/envs/env.py)
        # applies reward_scale + reward_clip downstream and writes reward_total,
        # so downstream consumers should either (a) use these raw components as-is
        # when attributing gradient or (b) multiply by WDSEnv.reward_scale (env.yaml
        # `reward_scale`) to compare against the scaled episode return.
        # band_fraction is the reward's own in-band measure, exposed so the band
        # endpoint is readable from an eval JSON without dividing in_band_income
        # by the weight.
        info["band_fraction"] = float(getattr(self, "band_fraction", 0.0))
        info["solver_failure_truncated"] = bool(
            self._pda_convergence_failure and self.solver_failure_is_truncation)
        # storage_tte and terminate_tank are not implemented; their keys stay at
        # 0.0 so the component set the logs and tests carry stays fixed.
        info["reward_components"] = {
            "in_band_income": float(getattr(self, "_rc_in_band", 0.0)),
            "storage_tte": 0.0,
            "fire_income": float(getattr(self, "_rc_fire_income", 0.0)),
            "step_clip_correction": float(getattr(self, "_rc_step_clip", 0.0)),
            "pressure_invalid": float(getattr(self, "_rc_pressure_invalid", 0.0)),
            "pda_convergence_failure": float(getattr(self, "_rc_pda_failure", 0.0)),
            "early_termination": float(info.get("terminate_penalty", 0.0)),
            "terminate_tank": 0.0,
        }
        info["reward_total"] = float(reward)

        # Termination reason (populated when done=True).  Priority order matches
        # the decision flow above: solver/invalid pressure checks first, then
        # hard-terminate gates, then natural horizon expiry.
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
        return obs, reward, done, mask, info

    # ---------------- toolkit plumbing ----------------

    # === EPANET native-unit boundary ===========================================
    #
    # The raw toolkit (``self._tk.ENget*`` / ``ENset*``) speaks the units declared
    # by the .inp's ``[OPTIONS] UNITS`` line.  The shipped Kentucky network
    # declares ``GPM``, which is US customary: **psi, gallons/min, feet**.  This env
    # computes in SI throughout -- metres, m3/s -- and every threshold it owns
    # (``terminate_below_m``, ``service_pressure_min_m``,
    # the PRV setpoint grid in ``action_catalog_md.json``) is authored in metres.
    #
    # Converting at the toolkit boundary is therefore mandatory, and it must happen
    # EXACTLY ONCE per value.  Note carefully that the *other* path into EPANET --
    # WNTR (``wn.options.hydraulic.*``, ``_write_modified_inp``) -- already converts
    # SI to native on write.  Anything that goes through WNTR is correct as-is and
    # must NOT be touched.
    #
    # Deliberately NOT converted:
    #   * pump SETTING  -- a dimensionless relative speed in every unit system
    #   * link STATUS   -- dimensionless 0/1
    #   * the ``_prev_valve_setting`` save/restore round-trip -- raw psi in, raw psi
    #     out, self-cancelling; converting one side would break the PRV bypass restore
    #   * tank level FRACTIONS -- feet/feet cancels

    def _latch_flow_units(self) -> None:
        """Cache the .inp's native unit system and its SI conversion factors.

        Called once, immediately after ``ENopen``.  Refuses to guess: an unreadable
        flow-unit code means every physical value the toolkit hands back is of
        unknown provenance, and silently assuming SI is exactly the defect this
        method exists to remove.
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

        # Every HydParam conversion used here is a pure scalar multiply (verified
        # across GPM/LPS/CMH for Pressure, Demand, HydraulicHead and Elevation), so
        # caching factors keeps the hot read paths allocation-free and numpy-safe.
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

    # -- valve SETTING: the quantity depends on the VALVE TYPE --
    #
    # PRV / PSV / PBV carry a PRESSURE; TCV carries a dimensionless loss
    # coefficient K; FCV carries a FLOW. The shipped network contains PRVs
    # exclusively (7 on morganfield, zero TCV/FCV/PSV/PBV), so in practice this always
    # takes the pressure branch -- but dispatching on type keeps the boundary
    # correct if a different device is ever installed.
    _VALVE_SETTING_PRESSURE = frozenset({"PRV", "PSV", "PBV"})

    def _valve_setting_to_si(self, valve_id: str, raw: float) -> float:
        vtype = str(self._valve_type_by_id.get(str(valve_id), "") or "").upper()
        if vtype == "TCV":
            return raw          # dimensionless K
        if vtype == "FCV":
            return self._q_to_si(raw)
        # PRV/PSV/PBV, and the unknown case -- every valve in the shipped models
        # is a PRV, so pressure is the correct default.
        return self._p_to_si(raw)

    def _valve_setting_from_si(self, valve_id: str, value: float) -> float:
        vtype = str(self._valve_type_by_id.get(str(valve_id), "") or "").upper()
        if vtype == "TCV":
            return value
        if vtype == "FCV":
            return self._q_from_si(value)
        return self._p_from_si(value)

    def _open_toolkit(self, inp_path: str, spec: ScenarioSpec) -> None:
        from wntr.epanet.toolkit import ENepanet
        from wntr.epanet.util import EN

        rpt = os.path.join(self._workdir, "epanet.rpt")
        out = os.path.join(self._workdir, "epanet.bin")

        self._tk = ENepanet(inpfile=inp_path, rptfile=rpt, binfile=out, version=2.2)
        self._tk.ENopen()
        # Report suppression. With the project kept open across episodes
        # (reset reuse) EPANET APPENDS its status report to epanet.rpt for the
        # life of the worker -- at STATUS FULL every solver trial and every
        # PRV/pump status switch -- and it grows without bound. Nothing reads
        # the report; switch it off.
        # WNTR's 2.2 wrapper drives a PROJECT HANDLE (`EN_open(self._project,
        # ...)`); the legacy `ENsetstatusreport` acts on EPANET's default
        # project and silently does nothing here (rc 0, report keeps growing).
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

        # Latch the INP's native unit system. The raw toolkit returns and accepts
        # values in the units the .inp declares -- the shipped network is
        # `[OPTIONS] UNITS GPM`, i.e. US customary: psi, GPM, feet. Everything this
        # env computes with is SI. See _to_si_* / _from_si_* below; the WNTR path
        # (wn.options.*, _write_modified_inp) converts on its own and is untouched.
        self._latch_flow_units()

        # Remove simple controls unless scenario says otherwise
        controls = dict(spec.controls or {})
        disable_controls = bool(controls.get("disable_epanet_controls", True))
        if disable_controls:
            try:
                nctrl = int(self._tk.ENgetcount(EN.CONTROLCOUNT))
                for i in range(nctrl, 0, -1):
                    self._tk.ENdeletecontrol(int(i))
            except Exception:
                pass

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

            # Re-read tank properties from EPANET toolkit in the INP's native
            # unit system.  WNTR always converts to SI (meters), but
            # ENgetnodevalue(EN.HEAD) returns in native units (feet for GPM).
            # Mixing WNTR-meters with toolkit-feet produces wrong tank level
            # fractions.  Reading all tank geometry from the toolkit ensures
            # HEAD - ELEVATION, level - min_level, and max - min are all in
            # the same unit system. Read per tank (elevation, max, min), in that order.
            tk = np.asarray(
                [[float(self._tk.ENgetnodevalue(int(node_idx), int(code)))
                  for code in (EN.ELEVATION, EN.MAXLEVEL, EN.MINLEVEL)]
                 for node_idx in self._tank_node_idx],
                dtype=np.float32,
            )
            # These come back in the .inp's native length unit (feet under GPM).
            # Convert ALL of them, together with the HEAD read in
            # _read_tank_levels, so that HEAD - ELEVATION, level - min_level and
            # max - min stay in one system. The level FRACTION is unit-free
            # because feet/feet cancels; the absolute level in metres, which the
            # observation and any metre-authored threshold see, is not.
            self._tank_elevations = self._h_to_si(tk[:, 0])
            self._tank_max_levels = self._h_to_si(tk[:, 1])
            self._tank_min_levels = self._h_to_si(tk[:, 2])

    def _cache_base_demands(self) -> None:
        from wntr.epanet.util import EN

        base = np.zeros((self._junction_node_idx.shape[0],), dtype=np.float64)
        for i, node_idx in enumerate(self._junction_node_idx):
            try:
                base[i] = float(self._tk.ENgetnodevalue(int(node_idx), int(EN.BASEDEMAND)))
            except Exception:
                base[i] = 0.0
        # EN.BASEDEMAND is GPM under a GPM .inp; the attribute name asserts m3/s
        # and every consumer treats it as such. Convert once, here.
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
            "demand_model": str(self.demand_model),
        }
        return json.dumps(payload, sort_keys=True, default=str)

    def _restore_base_demands(self) -> None:
        """Write the clean base demands back into the open project (fast path)."""
        clean = self._clean_base_demands_m3s
        from wntr.epanet.util import EN
        for i, node_idx in enumerate(self._junction_node_idx):
            try:
                self._tk.ENsetnodevalue(
                    int(node_idx), int(EN.BASEDEMAND),
                    self._q_from_si(float(clean[i])))
            except Exception:
                continue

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
                # shortcut: assumes [OPTIONS] EMITTER EXPONENT 0.5 (true of the shipped
                # model; WNTR's toolkit has no ENgetoption), check a newly onboarded INP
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

    def _apply_fire_uplift(self, step: int, solve_t_sec: int | None = None) -> None:
        """Inject fire demand at junctions for the current timestep.

        Fire demand is stored in the scenario as absolute L/s values, but EPANET
        multiplies BASEDEMAND by the junction's demand pattern: actual = BASEDEMAND × pat(t).
        To inject fire as absolute (not pattern-scaled) flow, we divide fire_val by
        pat(t) before adding to BASEDEMAND. This way:
            actual_fire = (fire_val / pat(t)) × pat(t) = fire_val

        Pattern multipliers are cached in `_junction_pattern_mults` (shape: n_junctions × n_steps)
        during `_write_modified_inp` from WNTR pattern data.  All values are floored to
        ``_PATTERN_FLOOR`` (0.05) both in the cache and in the .inp file that EPANET reads,
        preventing division-by-near-zero and ensuring EPANET never zeroes out injected demand.

        Updates:
            self.fire_injected_total_lps: Total fire demand injected (L/s)
        """
        if self._tk is None or self._junction_node_idx is None:
            return
        fire = dict(self._current.fire or {}) if self._current is not None else {}
        if str(fire.get("mode", "") or "") != "bursts":
            self.fire_injected_total_lps = 0.0
            return

        uplift_by_j = self._fire_request_by_junction(step)
        uplift = np.zeros_like(self._base_demands_m3s, dtype=np.float64)
        total_lps = 0.0
        for jid, val in uplift_by_j.items():
            idx = self._junction_index.get(str(jid))
            if idx is None:
                continue
            v = float(val)
            if v <= 0.0:
                continue
            uplift[idx] = v / 1000.0
            total_lps += v

        from wntr.epanet.util import EN

        for i, node_idx in enumerate(self._junction_node_idx):
            try:
                base_val = float(self._base_demands_m3s[i]) * float(self._demand_scale[i])
                fire_val = float(uplift[i])

                # Compensate for demand pattern multiplier using cached patterns.
                # EPANET computes: actual_demand = BASEDEMAND × pattern(t)
                # Fire demand should be absolute (not pattern-scaled), so we
                # divide by pattern(t) before adding to BASEDEMAND. This way:
                #   actual_fire = (fire_val / pattern(t)) × pattern(t) = fire_val
                # The cached patterns are already floored to _PATTERN_FLOOR in
                # _write_modified_inp(), and the .inp file has matching floored
                # values.  The max() here is a belt-and-suspenders guard.
                if fire_val > 0.0 and self._junction_pattern_mults is not None:
                    # THE COMPENSATION MUST USE THE COLUMN EPANET WILL USE, and
                    # that is set by the CLOCK the upcoming solve lands on, not
                    # by the step counter -- ENnextH stops at intermediate tank
                    # events, so the two diverge by up to a whole interval on
                    # this model. Off by default because indexing by clock
                    # changes the fire actually injected on drifted steps;
                    # `pattern_index_by_clock` is stamped by reward_fingerprint.
                    _col = self._step
                    if self.pattern_index_by_clock and solve_t_sec is not None:
                        _col = int(round(solve_t_sec / max(self.dt_minutes * 60.0, 1e-9)))
                    _col = max(0, min(int(_col), self._junction_pattern_mults.shape[1] - 1))
                    pat_val = max(
                        float(self._junction_pattern_mults[i, _col]),
                        _PATTERN_FLOOR,
                    )
                    fire_val = fire_val / pat_val
                # EPANET also multiplies BASEDEMAND by [OPTIONS] DEMAND
                # MULTIPLIER (EN.DEMAND = BASEDEMAND x pattern x multiplier).
                # The fire is an ABSOLUTE flow, so divide that out too; the base
                # term is left alone because scaling the base IS the multiplier's job.
                if fire_val > 0.0:
                    fire_val = fire_val / max(
                        float(getattr(self, "_demand_multiplier", 1.0)), 1e-9)

                # base_val and fire_val are both m3/s at this point. EN.BASEDEMAND
                # expects the .inp's native flow unit (GPM), so convert the sum on
                # the way out. Writing the m3/s sum straight into a GPM field
                # would deliver a fire of v L/s as v/1000 GPM = v x 6.309e-5 L/s,
                # a 15,850x shortfall.
                self._tk.ENsetnodevalue(
                    int(node_idx), int(EN.BASEDEMAND), self._q_from_si(base_val + fire_val)
                )
            except Exception:
                continue

        self.fire_injected_total_lps = float(total_lps)

    @staticmethod
    def _reject_legacy_scenario_fields(spec: "ScenarioSpec") -> None:
        """Hard-fail if the scenario carries a field or mode this env does not implement.

        Unsupported: scenario-driven pump failures, demand randomisation (any
        ``demand.type`` but ``"none"``) and the ``"junctions"`` fire mode. This
        guard catches stale scenario data so training never silently proceeds
        against a schema the env does not understand.
        """
        fire = dict(getattr(spec, "fire", None) or {})
        scenario_id = getattr(spec, "scenario_id", "<unknown>")
        if "pump_failures" in fire:
            raise ValueError(
                f"Scenario {scenario_id} contains a 'pump_failures' field, but "
                "scenario-driven pump failures are not supported. "
                "Regenerate scenarios from the current generator."
            )
        metadata = fire.get("metadata") or {}
        if isinstance(metadata, dict) and "n_pump_failures" in metadata:
            raise ValueError(
                f"Scenario {scenario_id} contains 'fire.metadata.n_pump_failures', but "
                "scenario-driven pump failures are not supported. "
                "Regenerate scenarios from the current generator."
            )
        if str(fire.get("mode", "") or "") == "junctions":
            raise ValueError(
                f"Scenario {scenario_id} uses the unsupported fire mode 'junctions'; only "
                "'bursts' is implemented. Regenerate scenarios from the current generator."
            )
        demand = dict(getattr(spec, "demand", None) or {})
        if str(demand.get("type", "none")) != "none":
            raise ValueError(
                f"Scenario {scenario_id} asks for demand type {demand.get('type')!r}, but "
                "scenario demand randomisation is not supported; only 'none' is."
            )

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

    # ---------------- initial actuator state (CRITICAL) ----------------

    def _extract_controlled_link_ids(self) -> Tuple[List[str], List[str]]:
        # Order of FIRST APPEARANCE, never sorted: it is the layout of the
        # pump/valve observation segments, which the contract check cannot see.
        def ids(kind: str) -> List[str]:
            return list(dict.fromkeys(
                a["target_id"] for a in self._actions
                if a.get("type") == kind and a.get("target_id")))
        return ids("pump_set"), ids("prv_set")

    def _get_actuator_settings(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get current pump speeds and valve settings as arrays.

        Returns:
            Tuple of (pump_speeds, valve_settings) as numpy arrays.
            pump_speeds: (n_pumps,) array of speed settings (0-1 for relative speed)
            valve_settings: (n_valves,) array of settings (PRV setpoint in m)
        """
        if self._tk is None:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
        from wntr.epanet.util import EN

        # _ensure_initial_actuator_state has cached every index the model has;
        # a link missing from the model raises KeyError below and reads 0.0.
        pump_speeds = []
        for pid in self._pump_ids:
            try:
                idx = self._link_index[pid]
                status = float(self._tk.ENgetlinkvalue(idx, int(EN.STATUS)))
                setting = float(self._tk.ENgetlinkvalue(idx, int(EN.SETTING)))
                # If pump is closed (status=0), treat speed as 0
                pump_speeds.append(setting if status > 0 else 0.0)
            except Exception:
                pump_speeds.append(0.0)

        valve_settings = []
        for vid in self._valve_ids:
            try:
                idx = self._link_index[vid]
                # The docstring promises "PRV setpoint in m"; the toolkit hands
                # back psi. This array feeds the observation vector, where it is
                # normalised against prv_obs_range -- a METRE range.
                setting = self._valve_setting_to_si(
                    vid, float(self._tk.ENgetlinkvalue(idx, int(EN.SETTING))))
                valve_settings.append(setting)
            except Exception:
                valve_settings.append(0.0)

        return (
            np.array(pump_speeds, dtype=np.float32),
            np.array(valve_settings, dtype=np.float32),
        )

    def _ensure_initial_actuator_state(self) -> None:
        """
        Ensure actuators are in a sane, controllable state after controls removal.

        - Open all controlled pumps and set speed=1.0
        - Open all controlled valves (leave settings as in INP)
        """
        if self._tk is None:
            return
        from wntr.epanet.util import EN

        pumps, valves = self._extract_controlled_link_ids()
        self._pump_ids = list(pumps)
        self._valve_ids = list(valves)

        valve_set = set(valves)
        _prev_valve_setting: Dict[str, float] = {}

        # Cache indices + open everything
        for lid in pumps + valves:
            if lid not in self._link_index:
                try:
                    self._link_index[lid] = int(self._tk.ENgetlinkindex(lid))
                except Exception:
                    # If ID mismatch, leave it uncached.
                    continue
            idx = self._link_index[lid]
            # Remember the INP SETTING before forcing the link open. For a REGULATING
            # valve, STATUS=OPEN means BYPASS — a PRV in that state passes whatever
            # pressure reaches it and its zone ceases to exist. Re-applying the setting
            # afterwards is what returns it to ACTIVE. Without this, a PRV-zoned design
            # runs unregulated.
            if lid in valve_set:
                try:
                    _prev_valve_setting[lid] = float(
                        self._tk.ENgetlinkvalue(idx, int(EN.SETTING)))
                except Exception:
                    pass
            # Force open
            try:
                self._tk.ENsetlinkvalue(idx, int(EN.STATUS), 1.0)
            except Exception:
                pass

        pump_values_by_id, valve_values_by_id = self._collect_actuation_values()

        # Pump speed (configurable)
        for pid in pumps:
            if pid not in self._link_index:
                continue
            idx = self._link_index[pid]
            value = self._initial_setting(
                kind="pump",
                target_id=pid,
                values=pump_values_by_id.get(pid, []),
            )
            if value is None:
                value = 1.0
            try:
                # CRITICAL: Set STATUS first, then SETTING.
                # EPANET resets SETTING to 1.0 when STATUS is set to 1 (open).
                status = 0.0 if float(value) <= 0.0 else 1.0
                self._tk.ENsetlinkvalue(idx, int(EN.STATUS), status)
                self._tk.ENsetlinkvalue(idx, int(EN.SETTING), float(value))
            except Exception:
                pass

        # Valve settings (optional; leave as-is if no config)
        for vid in valves:
            if vid not in self._link_index:
                continue
            idx = self._link_index[vid]
            value = self._initial_setting(
                kind="valve",
                target_id=vid,
                values=valve_values_by_id.get(vid, []),
            )
            if value is None:
                # No configured initial value: restore the INP setting so a regulating
                # valve goes back to ACTIVE instead of staying in the forced-open bypass
                # applied above.
                #
                # DELIBERATELY UNCONVERTED. `prev` was read raw from the toolkit a
                # few lines above and is written straight back: native psi in,
                # native psi out. The round-trip is self-cancelling, and converting
                # either side alone would corrupt the PRV bypass restore.
                prev = _prev_valve_setting.get(vid)
                if prev is not None:
                    try:
                        self._tk.ENsetlinkvalue(idx, int(EN.SETTING), float(prev))
                    except Exception:
                        pass
                continue
            try:
                # A configured value, by contrast, comes from the metre-authored
                # `prv_set` catalog and must be converted to native pressure.
                self._tk.ENsetlinkvalue(
                    idx, int(EN.SETTING), self._valve_setting_from_si(vid, float(value)))
            except Exception:
                pass

    def _collect_actuation_values(self) -> tuple[Dict[str, List[float]], Dict[str, List[float]]]:
        # _load_actions already normalised every entry: str target_id, float value.
        by_type: Dict[str, Dict[str, set]] = {"pump_set": {}, "prv_set": {}}
        for a in self._actions:
            tid, val = a.get("target_id"), a.get("value")
            if a.get("type") in by_type and tid is not None and val is not None:
                by_type[a["type"]].setdefault(tid, set()).add(val)
        return tuple({k: sorted(v) for k, v in by_type[t].items()} for t in ("pump_set", "prv_set"))

    def _initial_setting(
        self,
        *,
        kind: str,
        target_id: str,
        values: List[float],
    ) -> float | None:
        mode = str(self.initial_actuation_mode or "max").strip().lower()
        if kind == "valve" and self.initial_valve_mode:
            mode = str(self.initial_valve_mode).strip().lower()

        # Default behavior: pumps at 1.0, valves unchanged
        if mode in {"max", "default"}:
            return 1.0 if kind == "pump" else None

        # Catalog-based
        if mode == "catalog_random":
            if values:
                return float(self._rng.choice(values))

        # Random ranges (use provided range or fall back to catalog range)
        if mode in {"random", "random_uniform", "catalog_random"}:
            if kind == "pump":
                rng_range = self.initial_pump_range
            else:
                vtype = self._valve_type_by_id.get(str(target_id))
                rng_range = self.initial_prv_range if vtype == "PRV" else None
            if rng_range is None and values:
                rng_range = (float(min(values)), float(max(values)))
            if rng_range is not None:
                lo, hi = float(rng_range[0]), float(rng_range[1])
                if hi < lo:
                    lo, hi = hi, lo
                if hi == lo:
                    return float(lo)
                return float(self._rng.uniform(lo, hi))
            return None

        return None

    # ---------------- scenario -> INP via WNTR ----------------

    def _write_modified_inp(self, out_inp: str, spec: ScenarioSpec) -> None:
        import wntr

        if self.inp_path is None:
            raise ValueError(
                "inp_path must be set before running EPANET simulation. "
                "Provide inp_path in the environment config or constructor."
            )
        wn = wntr.network.WaterNetworkModel(self.inp_path)

        dt_seconds = int(spec.dt_minutes) * 60
        wn.options.time.hydraulic_timestep = dt_seconds
        wn.options.time.report_timestep = dt_seconds
        wn.options.time.duration = int(spec.horizon_steps) * dt_seconds

        # === Configure Pressure-Dependent Analysis (PDA) ===
        # PDA mode curtails demand when pressure falls below required level.
        # This is physically realistic for fire scenarios where pressure stress
        # limits actual water delivery through pipes (orifice equation).
        # Note: These are PHYSICAL parameters, NOT per-junction service thresholds.
        # [OPTIONS] DEMAND MULTIPLIER scales EVERY base demand EPANET sees --
        # including the fire uplift this env writes into BASEDEMAND. Cache it so
        # the injection can divide it out (fire is an ABSOLUTE flow) and the
        # delivery attribution can scale the base correctly; uncompensated, a
        # model with multiplier m would inject m x the scenario's fire.
        self._demand_multiplier = float(
            getattr(wn.options.hydraulic, "demand_multiplier", 1.0) or 1.0)
        if self.demand_model == "PDA":
            wn.options.hydraulic.demand_model = "PDA"
            wn.options.hydraulic.required_pressure = self.pda_required_pressure
            wn.options.hydraulic.minimum_pressure = self.pda_minimum_pressure
            wn.options.hydraulic.pressure_exponent = self.pda_pressure_exponent
            logger.debug(
                f"PDA mode: required_pressure={self.pda_required_pressure}m, "
                f"minimum_pressure={self.pda_minimum_pressure}m, "
                f"exponent={self.pda_pressure_exponent}"
            )
        else:
            wn.options.hydraulic.demand_model = "DDA"
            logger.debug("DDA mode: demand always satisfied regardless of pressure")

        # Record junction ordering
        self._junction_ids = list(wn.junction_name_list)

        # Identify pump/valve I/O nodes (infrastructure, not customer-service).
        # Pump suction/discharge and valve I/O nodes can have non-physical
        # pressures (EPANET solver artifacts).  These must be excluded from
        # the termination pressure check to avoid spurious early termination.
        self._infra_node_ids: set = {
            n
            for link in map(wn.get_link, list(wn.pump_name_list) + list(wn.valve_name_list))
            for n in (link.start_node_name, link.end_node_name)
        }

        # Load per-junction pressure thresholds
        self._load_per_junction_thresholds()

        # Record tank ids and start each tank FULL, at max_level (tank geometry
        # is read from the toolkit in _open_toolkit, in the .inp's native units)
        self._tank_ids = list(wn.tank_name_list)
        for tank_id in self._tank_ids:
            tank = wn.get_node(tank_id)
            tank_max = float(getattr(tank, "max_level", 10.0))
            tank_min = float(getattr(tank, "min_level", 0.0))
            if tank_max - tank_min > 0:
                tank.init_level = tank_max

        # Cache demand pattern multipliers for fire injection compensation.
        # EPANET computes: actual_demand = BASEDEMAND × pattern(t)
        # Fire demand should be absolute (not pattern-scaled), so we need to
        # divide by pattern(t) when injecting fire into BASEDEMAND.
        n_steps = int(spec.horizon_steps) + 1
        n_junctions = len(self._junction_ids)
        pattern_mults = np.ones((n_junctions, n_steps), dtype=np.float64)
        # Track which WNTR pattern objects need flooring (pattern_name → object)
        _patterns_to_floor: dict[str, Any] = {}
        # Pattern period in minutes (from WNTR / INP file, typically 60).
        # Used to index pattern by physical time, not step index.  At dt=60
        # these are identical, but at sub-hourly dt the step index diverges
        # from the pattern hour.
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

    # ---------------- action application ----------------

    def _apply_action(self, action_id: int) -> None:
        if action_id < 0 or action_id >= self.n_actions:
            raise ValueError(f"action_id out of range: {action_id} (n_actions={self.n_actions})")

        a = self._actions[action_id]
        a_type = a.get("type", "noop")
        if a_type == "noop":
            return

        target_id = a.get("target_id")
        value = a.get("value")
        if not target_id or value is None:
            return

        from wntr.epanet.util import EN

        # cache link index
        link_idx = self._link_index.get(target_id)
        if link_idx is None:
            link_idx = int(self._tk.ENgetlinkindex(str(target_id)))
            self._link_index[str(target_id)] = link_idx

        v = float(value)

        if a_type == "pump_set":
            # CRITICAL: speed does not open a closed pump; must set status too.
            if v <= 0.0:
                self._tk.ENsetlinkvalue(link_idx, int(EN.STATUS), 0.0)   # closed
                self._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), 0.0)
            else:
                self._tk.ENsetlinkvalue(link_idx, int(EN.STATUS), 1.0)   # open
                self._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), v)
            return

        if a_type == "prv_set":
            # Keep valves open; set setting.
            # A PRV SETTING is a PRESSURE, so it must be written in the .inp's
            # native pressure unit (psi under GPM). The action catalog authors
            # these setpoints in metres, so writing v raw would turn a 20 m
            # setpoint into 20 psi = 14.07 m and silently dismantle the zoned
            # design. The shipped network contains PRVs only -- no
            # TCV (dimensionless K) or FCV (a flow) -- so pressure is the correct
            # and only interpretation here.
            self._tk.ENsetlinkvalue(link_idx, int(EN.STATUS), 1.0)
            self._tk.ENsetlinkvalue(
                link_idx, int(EN.SETTING), self._valve_setting_from_si(target_id, v))
            return

        # Fallback: try setting. Unit-ambiguous by construction -- we do not know
        # what quantity an unrecognised a_type carries -- so pass through raw and
        # say so rather than guessing a conversion.
        logger.warning(
            "_set_link_setting: unrecognised a_type %r for %s; writing SETTING raw "
            "with no unit conversion", a_type, target_id,
        )
        self._tk.ENsetlinkvalue(link_idx, int(EN.SETTING), v)

    # ---------------- obs / info / reward ----------------

    def _build_observation(self, pressures: np.ndarray | None = None) -> np.ndarray:
        """Build the full observation vector with all 9 segments, normalized.

        Nine segments, laid out and SIZED BY ``observation_map.json`` -- the
        offsets belong to the loaded network, not to this docstring, and
        ``validate_observation_contract`` raises when the map does not describe
        the model. On the shipped morganfield design (obs_dim 628):

          1. junction_service      [0:298]     pressures, m
          2. tank_levels           [298:301]   m
          3. tank_level_deltas     [301:304]   m per control interval
          4. time_features         [304:306]   sin/cos of the hour
          5. pump_speeds           [306:311]   relative speed
          6. pump_status           [311:316]   binary 0/1
          7. valve_settings        [316:323]   per-type normalised
          8. valve_status          [323:330]   binary 0/1
          9. junction_fire_request [330:628]   L/s

        Scaling is per segment: raw at source unless
        ``env.observation_norm`` is on, which maps each segment onto [-1, 1]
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

    def _read_link_status(self, link_ids: List[str]) -> np.ndarray:
        """Read binary open/closed status for a list of links (pumps or valves).

        Returns:
            (n_links,) float32 array with 1.0 = open, 0.0 = closed.
        """
        if self._tk is None or not link_ids:
            return np.zeros(len(link_ids), dtype=np.float32)
        from wntr.epanet.util import EN

        out = np.zeros(len(link_ids), dtype=np.float32)
        for i, lid in enumerate(link_ids):
            try:  # a link missing from the model raises KeyError and reads 0.0
                idx = self._link_index[lid]
                out[i] = 1.0 if float(self._tk.ENgetlinkvalue(idx, int(EN.STATUS))) > 0 else 0.0
            except Exception:
                pass
        return out

    def _fire_request_by_junction(self, step: int) -> Dict[str, float]:
        if self._current is None:
            return {}
        fire = dict(self._current.fire or {})
        mode = str(fire.get("mode", "") or "")
        if mode == "bursts":
            active = self._fire_active_bursts(step)
            if not active:
                return {}
            agg: Dict[str, float] = {}
            for burst in active:
                per_j = self._burst_request_by_junction(burst, step)
                for jid, val in per_j.items():
                    agg[jid] = float(agg.get(jid, 0.0)) + float(val)
            return agg
        return {}

    def _fire_active_bursts(self, step: int) -> List[Dict[str, Any]]:
        # both callers have already checked _current and mode == "bursts"
        fire = dict(self._current.fire or {})
        bursts = fire.get("bursts", []) or []
        active: List[Dict[str, Any]] = []
        for burst in bursts:
            if not isinstance(burst, dict):
                continue
            t0 = int(burst.get("t_start_step", 0))
            t1 = int(burst.get("t_end_step", self._current.horizon_steps))
            if t1 <= t0:
                continue
            if t0 <= step < t1:
                active.append(burst)
        return active

    def _burst_request_by_junction(self, burst: Dict[str, Any], step: int = 0) -> Dict[str, float]:
        # Profile format: per_step_requested_lps contains temporal profile
        # (fire fighting demand with ramp-up/down + persistent structural damage leakage)
        per_step = burst.get("per_step_requested_lps")
        if isinstance(per_step, dict):
            step_key = step
            # Try both int key and string key (JSON may stringify keys)
            step_data = per_step.get(step_key) or per_step.get(str(step_key))
            if isinstance(step_data, dict) and step_data:
                return {str(k): float(v) for k, v in step_data.items()}
            # A present profile is AUTHORITATIVE: a step it does not script
            # is a step with no fire. A burst carries t_end_step = horizon but
            # scripts only its active steps, so falling through to a static
            # `requested_lps_by_junction` would re-light the fire on every
            # unscripted step up to the horizon.
            return {}

        # Static format: requested_lps_by_junction (no profile present)
        per_j = burst.get("requested_lps_by_junction")
        if isinstance(per_j, dict) and per_j:
            return {str(k): float(v) for k, v in per_j.items()}
        junction_ids = burst.get("junction_ids", []) or []
        if not junction_ids:
            return {}
        if "requested_lps_mean" in burst:
            val = float(burst.get("requested_lps_mean", 0.0))
            if val <= 0.0:
                return {}
            return {str(jid): val for jid in junction_ids}
        if "requested_total_lps" in burst:
            total = float(burst.get("requested_total_lps", 0.0))
            if total <= 0.0:
                return {}
            per = total / float(max(1, len(junction_ids)))
            return {str(jid): float(per) for jid in junction_ids}
        return {}

    def _fire_objective_type(self, fire: Dict[str, Any]) -> str:
        obj = fire.get("objective")
        if isinstance(obj, dict):
            t = obj.get("type")
            if t:
                return str(t)
        bursts = fire.get("bursts", []) or []
        for burst in bursts:
            if not isinstance(burst, dict):
                continue
            obj = burst.get("objective")
            if isinstance(obj, dict) and obj.get("type"):
                return str(obj.get("type"))
        return "flow"

    def _required_pressure_default(self, fire: Dict[str, Any]) -> float:
        """Get required pressure for fire delivery calculation.

        Uses scenario-specified value if available, otherwise falls back
        to the minimum of all per-junction thresholds.
        """
        delivery = fire.get("delivery", {})
        if isinstance(delivery, dict):
            if "required_pressure_m" in delivery:
                try:
                    return float(delivery.get("required_pressure_m"))
                except (TypeError, ValueError):
                    pass
            if "required_pressure_m_default" in delivery:
                try:
                    return float(delivery.get("required_pressure_m_default"))
                except (TypeError, ValueError):
                    pass
        # Use minimum of per-junction thresholds
        return float(self._fire_min_pressure_m)

    def _read_junction_pressures(self) -> np.ndarray:
        raw = self._read_junction_pressures_raw()
        return self._sanitize_pressures(raw)

    def _read_junction_pressures_raw(self) -> np.ndarray:
        if self._junction_node_idx is None:
            return np.zeros((0,), dtype=np.float32)
        from wntr.epanet.util import EN

        out = np.empty((self._junction_node_idx.shape[0],), dtype=np.float32)
        for i, node_idx in enumerate(self._junction_node_idx):
            out[i] = float(self._tk.ENgetnodevalue(int(node_idx), int(EN.PRESSURE)))
        # EN.PRESSURE is psi under a GPM .inp. This is the ONLY place junction
        # pressure enters the env, so converting here covers every downstream
        # consumer at once: termination (terminate_below_m), the service band
        # (service_pressure_min_m), the reward, and the observation vector --
        # all of which are authored in metres.
        return self._p_to_si(out)

    def _sanitize_pressures(self, pressures: np.ndarray) -> np.ndarray:
        if pressures.size == 0:
            self._reset_pressure_guard()
            return pressures

        raw = pressures.astype(np.float64, copy=False)
        finite_mask = np.isfinite(raw)
        abs_mask = np.abs(raw) > float(self.pressure_hard_invalid_abs)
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

        clip_lo = float(self.pressure_clip_lo)
        clip_hi = float(self.pressure_clip_hi)
        sanitized = np.nan_to_num(raw, nan=clip_lo, neginf=clip_lo, posinf=clip_hi)
        clipped = np.clip(sanitized, clip_lo, clip_hi).astype(np.float32)

        clip_mask = (~finite_mask) | (raw < clip_lo) | (raw > clip_hi)
        self._pressure_clip_count = int(np.count_nonzero(clip_mask))

        return clipped

    def _read_tank_levels(self) -> np.ndarray | None:
        """Read current tank levels from EPANET toolkit.

        NOTE: EN.TANKLEVEL returns the INITIAL level, not the current level during
        extended-period simulation. The correct way to get current water level is:
            level = HEAD - ELEVATION
        where HEAD is the hydraulic head at the tank node.
        """
        if self._tank_node_idx is None or self._tank_node_idx.size == 0:
            return None
        if self._tank_elevations is None:
            return None
        from wntr.epanet.util import EN

        out = np.empty((self._tank_node_idx.shape[0],), dtype=np.float32)
        for i, node_idx in enumerate(self._tank_node_idx):
            try:
                # HEAD - ELEVATION = current water level in tank
                # EN.HEAD is feet under a GPM .inp; _tank_elevations is already
                # SI (converted at cache time), so convert HEAD before subtracting.
                head = self._h_to_si(
                    float(self._tk.ENgetnodevalue(int(node_idx), int(EN.HEAD))))
                elev = float(self._tank_elevations[i])
                out[i] = head - elev
            except Exception:
                out[i] = 0.0
        return out

    def _compute_tank_level_fracs(self, tank_levels: np.ndarray | None) -> np.ndarray | None:
        """Compute tank levels as fraction of usable capacity."""
        if tank_levels is None or self._tank_max_levels is None:
            return None
        # Fraction of usable capacity (max - min)
        usable = self._tank_max_levels - self._tank_min_levels
        current = tank_levels - self._tank_min_levels
        return np.clip(current / np.maximum(usable, 1e-6), 0.0, 1.0)

    def _compute_reward_from_pressures(self, pressures: np.ndarray | None) -> float:
        """WUI-objective reward. THREE terms:

          1. in-band income:  +w_b x fraction of service junctions inside
             [per-junction floor, service_pressure_max_m]
          2. fire income:     +w_f x (delivered / requested) on fire-active steps
          3. the backflow constraint is NOT a graded cost: negative pressure
             terminates the episode (gate in step()) and pays the absorbing
             charge.

        Under the indicator and graded modes live reward is bounded in
        [0, w_b + w_f]; terminal charges are negative.
        """
        if pressures.size == 0:
            return 0.0

        service = self._compute_service_metrics(pressures)
        violation_frac = float(service["service_violation_frac"])  # below floor

        # two-sided band: also count service junctions above the cap
        if self._customer_idx is not None and self._customer_idx.size > 0:
            cust = pressures[self._customer_idx]
        else:
            cust = pressures
        above_cap_frac = (
            float((cust > float(self.service_pressure_max_m)).mean()) if cust.size else 0.0
        )
        # REPORTED band compliance stays the two-sided COUNT FRACTION whatever the
        # reward does, so `band_full`, `band_quiet` and every comparison keep
        # one definition whatever the band_score_mode.
        self.band_fraction = max(0.0, 1.0 - violation_frac - above_cap_frac)
        # The demand-weighted band DEFICIT (metres, >= 0) is computed in every
        # mode: it is the evaluation endpoint, so an evaluator must be able
        # to read it off info regardless of what the reward pays on.
        self.band_deficit_m = self._demand_weighted_deficit(pressures)
        self._rc_in_band = float(self.in_band_bonus_weight) * self._band_score(cust)
        reward = self._rc_in_band

        # fire income: scale-free delivered/requested ratio, fire steps only
        fire_metrics = self._compute_fire_delivery_metrics(pressures, self._step)
        self.fire_req_total_lps = float(fire_metrics.get("fire_req_total_lps", 0.0))
        self.fire_delivery_ratio = float(fire_metrics.get("fire_flow_served_ratio", 0.0))
        self.fire_pressure_min_m = float(fire_metrics.get("fire_pressure_min_m", 0.0))
        self._rc_fire_income = 0.0
        if self.fire_req_total_lps > 0.0 and self.fire_reward_weight != 0.0:
            self._rc_fire_income = float(self.fire_reward_weight) * float(self.fire_delivery_ratio)
        reward += self._rc_fire_income

        # diagnostics kept without a price: negative service pressures
        # (the termination gate + absorbing charge own this constraint)
        self.negative_pressure_count = int((cust < 0.0).sum())

        # tank level fraction: computed unconditionally -- the evaluators read
        # info["tank_min_level_frac"]
        self.tank_min_level_frac = 1.0
        tank_levels = self._read_tank_levels()
        if tank_levels is not None and np.asarray(tank_levels).size > 0:
            tank_fracs = self._compute_tank_level_fracs(tank_levels)
            if tank_fracs is not None and tank_fracs.size > 0:
                self.tank_min_level_frac = float(tank_fracs.min())

        # fire-active flag for info consumers
        fire_by_j = self._fire_request_by_junction(self._step)
        self.fire_active = bool(fire_by_j)

        return float(reward)

    def _compute_service_metrics(self, pressures: np.ndarray) -> Dict[str, float]:
        """Compute service constraint metrics using per-junction thresholds.

        Per-junction thresholds are REQUIRED; ``_load_per_junction_thresholds``
        sets them to the flat ``service_pressure_min_m`` floor.

        Raises:
            RuntimeError: If per-junction thresholds are not loaded.

        Returns:
            Dict with service_min_pressure_m, service_deficit_mean_m,
            service_violation_count, service_violation_frac.
        """
        if self._per_junction_thresholds is None:
            raise RuntimeError(
                "Service pressure thresholds are REQUIRED but not built. "
                "Ensure _load_per_junction_thresholds() runs after junction IDs are known."
            )

        # Select values and corresponding thresholds
        if self._customer_idx is not None and self._customer_idx.size > 0:
            vals = pressures[self._customer_idx]
            thresholds = self._per_junction_thresholds[self._customer_idx]
        else:
            vals = pressures
            thresholds = self._per_junction_thresholds

        if vals.size == 0:
            return {
                "service_min_pressure_m": 0.0,
                "service_deficit_mean_m": 0.0,
                "service_deficit_sum_m": 0.0,
                "service_violation_count": 0.0,
                "service_violation_frac": 0.0,
            }

        # Compute deficits: per-junction thresholds
        deficits = np.maximum(0.0, thresholds - vals.astype(np.float64))
        deficits = np.minimum(deficits, 50.0)  # Cap extreme deficits
        min_p = float(np.min(vals))
        mean_def = float(np.mean(deficits))
        sum_def = float(np.sum(deficits))

        # Count violations: pressure below its junction-specific threshold
        violation_count = int(np.sum(vals < thresholds))
        violation_frac = float(violation_count / max(1, vals.size))

        return {
            "service_min_pressure_m": min_p,
            "service_deficit_mean_m": mean_def,
            "service_deficit_sum_m": sum_def,
            "service_violation_count": float(violation_count),
            "service_violation_frac": violation_frac,
        }


    def _build_info(self, *, obs_pressures: np.ndarray | None) -> Dict[str, Any]:
        pressures = obs_pressures if obs_pressures is not None else self._read_junction_pressures()
        service_metrics = self._compute_service_metrics(pressures)

        info: Dict[str, Any] = {
            "t_sec": int(self._t_sec),
            "junction_pressure_m": pressures,
            **service_metrics,
            "fire_active": bool(getattr(self, "fire_active", False)),
            "fire_req_total_lps": float(self.fire_req_total_lps),
            "fire_flow_served_ratio": float(self.fire_delivery_ratio),
            "fire_pressure_min_m": float(self.fire_pressure_min_m),
            "fire_injected_total_lps": float(self.fire_injected_total_lps),
            # fire.impacts (wds/fire/chain.py); zero for scenarios without them
            "leak_total_lps": float(sum(
                c * np.sqrt(max(float(pressures[self._junction_index[j]]), 0.0))
                for j, c in self._leak_coef_si.items()) * 1000.0),
            "n_pumps_out": len(self._pumps_out),
            # band-deficit endpoint (present on reset info too, so evaluators that score
            # the reset step read a number rather than a default)
            "band_deficit_m": float(getattr(self, "band_deficit_m", 0.0)),
            "hinge_cap_m": float(self.hinge_cap_m),
            # Emergency constraint metrics
            "negative_pressure_count": int(getattr(self, "negative_pressure_count", 0)),
            "tank_min_level_frac": float(getattr(self, "tank_min_level_frac", 1.0)),
        }
        # Add comprehensive tank metrics if tanks exist
        if self._tank_ids:
            tank_levels = self._read_tank_levels()
            if tank_levels is not None:
                info["tank_levels_m"] = tank_levels.copy()
                tank_fracs = self._compute_tank_level_fracs(tank_levels)
                if tank_fracs is not None:
                    info["tank_mean_level_frac"] = float(tank_fracs.mean())
                # Compute total usable volume remaining
                if self._tank_max_levels is not None and self._tank_min_levels is not None:
                    usable_capacity = self._tank_max_levels - self._tank_min_levels
                    current_usable = tank_levels - self._tank_min_levels
                    # Rough volume estimate (assumes cylindrical tanks - actual volume needs diameter)
                    info["tank_total_usable_level_m"] = float(np.sum(np.maximum(0, current_usable)))
                    info["tank_total_max_usable_level_m"] = float(np.sum(usable_capacity))
        info["pressure_clip_count"] = int(self._pressure_clip_count)
        info["pressure_invalid"] = bool(self._pressure_invalid)
        if self._pressure_invalid:
            info["pressure_invalid_reason"] = str(self._pressure_invalid_reason)
            info["pressure_invalid_value_m"] = float(self._pressure_invalid_value)
            if self._pressure_invalid_index is not None and self._pressure_invalid_index < len(self._junction_ids):
                info["pressure_invalid_junction_id"] = str(
                    self._junction_ids[self._pressure_invalid_index]
                )

        if self._current is not None:
            info["scenario_id"] = self._current.scenario_id

        return info

    def _compute_fire_delivery_metrics(
        self, pressures: np.ndarray, step: int
    ) -> Dict[str, float]:
        """Compute fire delivery metrics using proportional attribution.

        Under PDA mode, EPANET curtails demand proportionally at each junction when
        pressure is insufficient. To compute fire delivery, we use proportional
        attribution based on EN.DEMAND (actual delivered):

            total_requested = base_scaled + fire  (where base_scaled = base × pat(t))
            fire_fraction = fire / total_requested
            fire_delivered = actual_demand × fire_fraction

        This correctly models that EPANET has no demand priority - if 60% of total
        requested demand is delivered, then 60% of fire demand is delivered.

        IMPORTANT - Why pressure-based delivery doesn't work under PDA:
            Using post-curtailment pressures to compute delivery is CIRCULAR.
            Under PDA, EPANET curtails demand until pressure stabilizes at ~p_req.
            The resulting pressure reflects equilibrium AFTER curtailment, not the
            delivery fraction. This always yields fire_ratio ≈ 1.0 regardless of
            actual curtailment.

        IMPORTANT - Why subtraction-based attribution doesn't work:
            Computing `fire_delivered = actual - base` assumes base demand has
            priority. But PDA curtails proportionally - when actual < requested,
            BOTH base and fire are reduced. Subtraction can produce negative
            fire delivery when base itself is curtailed.

        Args:
            pressures: Junction pressure array (meters)
            step: Current simulation step

        Returns:
            Dict with keys:
                fire_req_total_lps: Total fire demand requested (L/s)
                fire_flow_served_ratio: Delivery ratio (0.0 to 1.0)
                fire_pressure_min_m: Minimum pressure at fire junctions
        """
        fire_by_j = self._fire_request_by_junction(step)
        if not fire_by_j:
            return {
                "fire_req_total_lps": 0.0,
                "fire_flow_served_ratio": 0.0,
                "fire_pressure_min_m": 0.0,
            }

        fire = dict(self._current.fire or {}) if self._current is not None else {}
        req_total = float(np.sum([float(v) for v in fire_by_j.values()])) if fire_by_j else 0.0
        idx_map = self._junction_index

        # Compute pressure metrics (useful for debugging and reward function)
        min_p = float("inf")
        for jid in fire_by_j.keys():
            idx = idx_map.get(str(jid))
            if idx is None or idx >= pressures.shape[0]:
                continue
            p = float(pressures[idx])
            min_p = min(min_p, p)

        # === PDA MODE: Use actual delivered demand from EPANET ===
        if self.demand_model == "PDA":
            # Under PDA, EPANET curtails demand when pressure is insufficient.
            # EPANET curtails PROPORTIONALLY at the junction level - it has no
            # concept of demand priority (base vs fire). So if 60% of total
            # requested demand is delivered, 60% of fire demand is delivered.
            #
            # Proportional attribution:
            #   delivery_ratio = actual_delivered / total_requested
            #   fire_delivered = fire_requested * delivery_ratio
            #
            # IMPORTANT: Using post-curtailment pressures to re-derive delivery
            # is CIRCULAR and always yields ~1.0 because pressures stabilize
            # after demand curtailment.
            from wntr.epanet.util import EN

            prov_total = 0.0
            for jid, fire_req_lps in fire_by_j.items():
                idx = idx_map.get(str(jid))
                if idx is None or idx >= pressures.shape[0]:
                    continue

                node_idx = int(self._junction_node_idx[idx])

                # Actual delivered demand from EPANET (m³/s → L/s)
                try:
                    actual_demand_m3s = self._q_to_si(
                        float(self._tk.ENgetnodevalue(node_idx, int(EN.DEMAND))))
                except Exception:
                    actual_demand_m3s = 0.0
                actual_demand_lps = actual_demand_m3s * 1000.0
                # EN.DEMAND includes emitter outflow; a chain leak here is not fire flow
                leak_c = self._leak_coef_si.get(str(jid), 0.0)
                if leak_c:
                    actual_demand_lps -= leak_c * float(np.sqrt(max(float(pressures[idx]), 0.0))) * 1000.0

                # Pattern-scaled base demand at THIS timestep.
                # EPANET computes: actual = BASEDEMAND × pattern(t)
                # We cached patterns during _write_modified_inp.
                base_raw_lps = float(self._base_demands_m3s[idx]) * 1000.0
                if self._junction_pattern_mults is not None:
                    pat_mult = float(self._junction_pattern_mults[idx, self._step])
                else:
                    pat_mult = 1.0
                # EPANET's actual base request includes the demand multiplier
                # (fire does not: injection divides it out).
                base_at_time_lps = (base_raw_lps * pat_mult
                                    * float(getattr(self, "_demand_multiplier", 1.0))
                                    * float(self._demand_scale[idx]))

                # Fire demand is absolute (already pattern-compensated in injection)
                fire_at_time_lps = float(fire_req_lps)

                # Total requested at this timestep = scaled_base + fire
                total_requested_lps = base_at_time_lps + fire_at_time_lps

                # Proportional attribution using RUNTIME proportions:
                # if EPANET delivered X% of total, then X% of fire was delivered
                if total_requested_lps > 1e-6:
                    fire_fraction = fire_at_time_lps / total_requested_lps
                    fire_delivered_lps = max(0.0, actual_demand_lps) * fire_fraction
                else:
                    fire_delivered_lps = 0.0

                # Cap at requested (can't deliver more than requested)
                fire_delivered_lps = min(fire_delivered_lps, fire_at_time_lps)
                prov_total += fire_delivered_lps

            eps = 1e-6
            ratio = prov_total / (req_total + eps) if req_total > 0.0 else 0.0
            ratio = float(np.clip(ratio, 0.0, 1.0))

            return {
                "fire_req_total_lps": float(req_total),
                "fire_flow_served_ratio": ratio,
                "fire_pressure_min_m": float(min_p if np.isfinite(min_p) else 0.0),
            }

        # === DDA MODE: pressure-deficit heuristic at the burning junctions ===
        # (the env_hinge_dda.yaml sensitivity arm). Only the "pressure" fire
        # objective is implemented; every shipped scenario carries it.
        objective_type = self._fire_objective_type(fire)

        if objective_type == "pressure":
            active_targets: List[Tuple[List[str], float, float]] = []
            if fire.get("mode") == "bursts":
                for burst in self._fire_active_bursts(step):
                    ids = [str(j) for j in burst.get("junction_ids", []) or []]
                    if not ids:
                        continue
                    obj = burst.get("objective", {}) if isinstance(burst.get("objective"), dict) else {}
                    req_p = float(obj.get("required_pressure_m", self._required_pressure_default(fire)))
                    weight = float(obj.get("weight", 1.0))
                    active_targets.append((ids, req_p, weight))

            sum_weighted_def = 0.0
            weight_sum = 0.0
            req_weighted = 0.0
            for ids, req_p, weight in active_targets:
                if weight <= 0.0 or not ids:
                    continue
                deficits_sum = 0.0
                cnt = 0
                for jid in ids:
                    idx = idx_map.get(str(jid))
                    if idx is None or idx >= pressures.shape[0]:
                        continue
                    p = float(pressures[idx])
                    deficit = max(0.0, req_p - p)
                    deficits_sum += deficit
                    cnt += 1
                if cnt <= 0:
                    continue
                burst_def = deficits_sum / float(cnt)
                sum_weighted_def += weight * burst_def
                weight_sum += weight
                req_weighted += weight * req_p

            req_norm = self._required_pressure_default(fire)
            if weight_sum > 0.0:
                req_norm = req_weighted / weight_sum
            deficit_norm = (
                sum_weighted_def / max(1e-6, float(req_norm)) if req_total > 0.0 else 0.0
            )
            deficit_norm = float(np.clip(deficit_norm, 0.0, 1.0))
            ratio = float(np.clip(1.0 - deficit_norm, 0.0, 1.0))

            return {
                "fire_req_total_lps": float(req_total),
                "fire_flow_served_ratio": ratio,
                "fire_pressure_min_m": float(min_p if np.isfinite(min_p) else 0.0),
            }

        raise ValueError(
            f"Under DDA the fire delivery ratio is implemented for the 'pressure' objective "
            f"only; scenario {getattr(self._current, 'scenario_id', '?')} has {objective_type!r}.")

    def _compute_customer_indices(self) -> np.ndarray | None:
        if not self._customer_ids:
            return None
        idx = self._junction_index
        indices = [idx[j] for j in self._customer_ids if j in idx]
        if not indices:
            return None
        return np.asarray(indices, dtype=int)

    def _band_score(self, cust: "np.ndarray") -> float:
        """The quantity the in-band income term is paid on.

        RANGE IS PER MODE. ``indicator`` and ``graded_quantile`` return [0, 1],
        so live reward stays in [0, w_b + w_f]. ``demand_weighted_hinge`` returns MINUS the
        demand-weighted band deficit in metres, i.e. [-hinge_cap_m, 0] --
        negative, with live reward bounded ABOVE by 0 instead of below. That
        is why an un-charged early exit must be bootstrapped
        (``ppo.bootstrap_truncation``): under a reward bounded above by zero,
        ending the episode is otherwise an attainable optimum.

        ``indicator`` returns :attr:`band_fraction` unchanged. ``graded_quantile``
        returns the ``band_quantile`` order statistic of the per-junction score

            s_j = clip(p_j / band_saturation_m, 0, 1)
                  * clip(1 - (p_j - service_pressure_max_m) / band_over_margin_m, 0, 1)

        which is monotone in pressure up to the saturation margin, falls back to
        zero above the cap, and is bounded in [0, 1] -- so live reward stays in
        [0, w_b + w_f] and surviving still weakly dominates dying for any
        positive absorbing charge.

        A LOW QUANTILE, NOT A MEAN. The demand-weighted mean removes the
        saturation but does not separate steps approaching a collapse from safe
        ones; a mean over all customer junctions washes out a signal carried by
        a handful. The hard minimum separates but takes only a few distinct
        values, which is a max-min objective in disguise. The 5th percentile
        does both: it does not saturate and it separates a pre-collapse window.

        LIMIT: that discrimination is a property of STATES on do-nothing
        trajectories; it does not establish that the score ranks ACTIONS better.
        """
        if self.band_score_mode == "demand_weighted_hinge":
            # negative metres; 0 iff every weighted junction is inside the band
            return -float(self.band_deficit_m)
        if self.band_score_mode != "graded_quantile":
            return float(self.band_fraction)
        if cust is None or np.asarray(cust).size == 0:
            return 0.0
        p = np.asarray(cust, dtype=float)
        m = np.clip(p / max(self.band_saturation_m, 1e-9), 0.0, 1.0)
        k = np.clip(
            1.0 - (p - float(self.service_pressure_max_m)) / max(self.band_over_margin_m, 1e-9),
            0.0, 1.0)
        s = m * k
        q = float(np.clip(self.band_quantile, 0.0, 1.0)) * 100.0
        return float(np.clip(np.percentile(s, q), 0.0, 1.0))

    def _step_weights_lps(self) -> np.ndarray | None:
        """Requested demand at THIS step per junction, L/s: base x pattern x
        multiplier + fire request. ``None`` before the model is open."""
        if self._base_demands_m3s is None or not self._junction_ids:
            return None
        base = np.asarray(self._base_demands_m3s, dtype=np.float64) * 1000.0
        if self._junction_pattern_mults is not None:
            # BY THE CLOCK, NOT THE STEP COUNTER. The pattern cache is indexed by
            # control step, but ENnextH stops at intermediate tank events, so the
            # solved time can be a whole interval behind 300 x step. The weights
            # must describe the demand EPANET actually requested at the time it
            # solved, which is the column at `t_sec`.
            t = int(round(self._t_sec / max(self.dt_minutes * 60.0, 1e-9)))
            t = max(0, min(t, self._junction_pattern_mults.shape[1] - 1))
            base = base * np.asarray(self._junction_pattern_mults[:, t], dtype=np.float64)
        base = base * float(getattr(self, "_demand_multiplier", 1.0))
        w = np.maximum(base, 0.0)
        fire_by_j = self._fire_request_by_junction(self._step)
        if fire_by_j:
            for jid, val in fire_by_j.items():
                idx = self._junction_index.get(str(jid))
                if idx is not None and idx < w.shape[0]:
                    w[idx] += max(0.0, float(val))
        return w

    def _demand_weighted_deficit(self, pressures: np.ndarray) -> float:
        """Demand-weighted two-sided band deficit over customer junctions, metres.

            h(p) = min(cap, max(0, floor - p)) + min(cap, max(0, p - ceiling))
            D    = sum_j w_j h(p_j) / sum_j w_j,   w_j = max(demand_j(t), floor_w)

        Zero iff every customer junction is inside [floor, ceiling]. This is
        the quantity the hinge reward pays on and the evaluation endpoint.
        """
        if pressures is None or pressures.size == 0 or self._customer_idx is None \
                or self._customer_idx.size == 0:
            return 0.0
        cap = float(self.hinge_cap_m)
        floor = float(self.service_pressure_min_m)
        ceil = float(self.service_pressure_max_m)
        p = np.asarray(pressures, dtype=np.float64)[self._customer_idx]
        h = (np.minimum(cap, np.maximum(0.0, floor - p))
             + np.minimum(cap, np.maximum(0.0, p - ceil)))
        w_all = self._step_weights_lps()
        if w_all is None or w_all.shape[0] < int(self._customer_idx.max()) + 1:
            w = np.ones_like(p)
        else:
            w = np.maximum(w_all[self._customer_idx], float(self.hinge_weight_floor_lps))
        den = float(w.sum())
        if den <= 0.0:
            return float(h.mean())
        return float(np.dot(w, h) / den)

    def _assert_absorbing_dominance(self) -> None:
        """Refuse a configuration in which DYING can beat SURVIVING.

        Under the hinge the live reward is bounded below by
        ``-in_band_bonus_weight * hinge_cap_m``,
        itself clipped at ``-step_penalty_clip``; a death costs
        ``absorbing_charge_per_step`` for every remaining step. Dominance
        therefore needs ``charge >= min(clip, w_b * cap)``.

        The shipped values satisfy it only because three knobs happen to line up
        (1.0 x 25 = 25 = the charge, clip 30 inert), and nothing derives the
        charge from the live range: raising ``hinge_cap_m`` or ``in_band_bonus_weight``
        silently makes crashing cheaper than struggling. This is the arithmetic,
        asserted.
        """
        if self.band_score_mode != "demand_weighted_hinge":
            return
        if self.absorbing_charge_per_step is None:
            return
        live_min = float(self.in_band_bonus_weight) * float(self.hinge_cap_m)
        if self.step_penalty_clip is not None:
            live_min = min(live_min, float(self.step_penalty_clip))
        if float(self.absorbing_charge_per_step) + 1e-9 < live_min:
            raise ValueError(
                "absorbing_charge_per_step "
                f"({self.absorbing_charge_per_step}) is below the worst attainable "
                f"live step ({live_min:g} = in_band_bonus_weight {self.in_band_bonus_weight} "
                f"x hinge_cap_m {self.hinge_cap_m}"
                + (f", clipped at step_penalty_clip {self.step_penalty_clip}"
                   if self.step_penalty_clip is not None else "")
                + "), so an early death is CHEAPER than surviving in a degraded "
                  "state and the policy is rewarded for collapsing the network. "
                  "Raise absorbing_charge_per_step to at least that value (and "
                  "keep step_penalty_clip >= it so the live clip stays inert).")

    def _compute_terminate_junction_idx(self) -> np.ndarray | None:
        """Customer junction indices excluding pump/valve I/O infrastructure nodes.

        Pump suction/discharge and valve I/O nodes can have non-physical
        pressures (EPANET solver artifacts), not service failures.  The
        termination check must ignore these to avoid spurious early termination.
        """
        infra = getattr(self, "_infra_node_ids", set())
        if not infra:
            # No infrastructure nodes identified — fall back to full customer set
            return self._customer_idx

        # Start from customer IDs (or all junctions if no customer set)
        source_ids = self._customer_ids if self._customer_ids else self._junction_ids
        idx_map = self._junction_index
        indices = [idx_map[j] for j in source_ids if j in idx_map and j not in infra]
        if not indices:
            return self._customer_idx
        return np.asarray(indices, dtype=int)

    def _reset_pressure_guard(self) -> None:
        self._pressure_invalid = False
        self._pressure_invalid_reason = None
        self._pressure_invalid_index = None
        self._pressure_invalid_value = None
        self._pressure_clip_count = 0

    # ---------------- action + customer file IO ----------------

    def _load_actions(self, path: str) -> List[Dict[str, Any]]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"action_catalog.json not found: {p}")

        payload = json.loads(p.read_text(encoding="utf-8"))
        actions_raw = payload.get("actions")
        if not isinstance(actions_raw, list) or not actions_raw:
            raise ValueError("action_catalog.json missing 'actions' list")

        max_id = max(int(a.get("id", -1)) for a in actions_raw if isinstance(a, dict))
        actions: List[Dict[str, Any]] = [
            {"type": "noop", "target_id": None, "value": None} for _ in range(max_id + 1)
        ]

        for a in actions_raw:
            if not isinstance(a, dict):
                continue
            aid = int(a.get("id", -1))
            at = str(a.get("type", "noop"))
            meta = a.get("meta", {}) if isinstance(a.get("meta"), dict) else {}

            if at == "noop":
                actions[aid] = {"type": "noop", "target_id": None, "value": None}
                continue

            if at == "pump_set":
                target_id = a.get("pump")
                value = a.get("level")
            elif at == "prv_set":
                target_id = a.get("valve")
                value = a.get("setpoint")
                valve_type = meta.get("valve_type")
                if target_id and valve_type:
                    self._valve_type_by_id[str(target_id)] = str(valve_type)
            else:
                target_id = a.get("target")
                value = a.get("value")

            actions[aid] = {
                "type": at,
                "target_id": str(target_id) if target_id else None,
                "value": float(value) if value is not None else None,
            }

        if not actions or actions[0].get("type") != "noop":
            actions[0] = {"type": "noop", "target_id": None, "value": None}
        return actions

    def _load_customer_ids(self, path: str) -> List[str]:
        p = Path(path)
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return []
        jids = data.get("junction_ids") if isinstance(data, dict) else []
        if not isinstance(jids, list):
            return []
        return [str(x) for x in jids]

    def _load_per_junction_thresholds(self) -> None:
        """Build the service-pressure threshold array (flat AWWA floor).

        All customer junctions share the same threshold:
        ``service_pressure_min_m`` (the band floor; AWWA's own recommendation
        for minimum pressure during peak demand or firefighting is 14 m).
        Non-customer junctions (actuator I/O nodes) get ``+inf`` as a sentinel
        so they degrade gracefully through downstream consumers — see
        ``_compute_service_metrics`` for the contract.

        Runs once junction IDs are known; idempotent.
        """
        flat = float(self.service_pressure_min_m)

        if self._junction_ids:
            customer_set = set(self._customer_ids) if self._customer_ids else set()
            thresholds = np.array(
                [
                    flat if jid in customer_set else float("inf")
                    for jid in self._junction_ids
                ],
                dtype=np.float32,
            )
            self._per_junction_thresholds = thresholds
            self._fire_min_pressure_m = flat
        else:
            self._per_junction_thresholds = None
            self._fire_min_pressure_m = flat

# ---------------- helpers ----------------

def make_env(**kwargs) -> EpanetControlEnv:
    return EpanetControlEnv(**kwargs)
