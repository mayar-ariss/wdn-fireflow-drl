"""Continuous (Box) actuator control — the fine-control track.

The agent fine-tunes PUMP SPEEDS to hit exact pressure targets, and PRVs need
a CONTINUOUS space for the fine control the 5 m / 2.5 m lattices cannot
express. This module is that action space.

The parameterisation is a **slew-rate-limited POSITION**, referenced to the
design setpoint::

    a_k in [-1, 1]                              (policy output, one per actuator)
    target_k  = clip(design_k + a_k * scale_k,  lo_k, hi_k)
    current_k = current_k + clip(target_k - current_k, -step_k, +step_k)

with ``scale_k = max(hi_k - design_k, design_k - lo_k)`` (so the whole range is
addressable) and ``step_k`` the per-control-interval movement limit
(``masking.rate_limits``: ``valve_max_delta`` metres for a PRV,
``pump_max_delta`` relative speed for a pump). This is how an operator actually
commands a regulator: you set a target and the device ramps to it.

**It is a position, not a delta.** A rate-limited DELTA action
(``target = current + a * step``) makes every constant policy output an
INTEGRATOR: a small constant bias ramps the actuator across its whole range over
a 288-step episode and can walk the network into collapse. Under the position
form a constant output is a constant POSTURE, and holding requires no active
cancellation.

Three consequences:

* **``a = 0`` is exactly the DESIGN setpoint, and it is a fixed point.** The
  actor's mean head is ``tanh(...)`` initialised near zero, so an untrained
  policy sits ON the verified design posture and STAYS there, with no
  behaviour cloning needed to reach it.
* **The rate limit is enforced by the ENV, not advised by a mask** — so every
  point of ``[lo_k, hi_k]`` is reachable in finitely many steps and nothing is
  walled off (a rate-limit mask over a non-uniform grid strands levels).
* **There is no grid to miss.** A lattice that does not contain the design
  setpoint (so any move destroys the operating point) is structurally
  impossible: the design value is just a point on the interval.

``[lo_k, hi_k]`` is taken from the SCREENED v11 catalog's own valid levels, so
the continuous space inherits every empirical exclusion the discrete one earned
(isolators dropped, viability-screen-lethal levels pruned, open-by-design valves
handled) rather than re-deriving them from grid rules, which do not predict
lethality.

Observation: the wrapper appends its own coordinates — per-actuator
``(current - design) / span`` and a BINARY network fire flag — because a
posture-and-gating policy is a function of exactly those.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from wds.envs.catalog import ACTUATOR_TYPE_PUMP, MultiDiscreteActionCatalog, write_setting

#: A pump is never commanded below this relative speed. 0 (off) is inside the
#: catalog's DEFAULT levels but is lethal on these zoned designs (low pump
#: levels collapse the network); the MD pump grid starts at 0.85. The
#: continuous range is [PUMP_SPEED_MIN, 1.0].
PUMP_SPEED_MIN = 0.80
PUMP_SPEED_MAX = 1.0

#: Observation segments THIS wrapper appends (in this order). Stripped from the
#: map handed to the inner env, which fills only the core segments.
_WRAPPER_SEGMENTS = frozenset({"actuator_delta", "fire_active", "scenario_baseline",
                               "tank_state", "fire_phase", "prv_regime"})

#: Scales for the EXTRA features, chosen so every feature is
#: O(1) without a running normaliser. ``FIRE_DREQ_SCALE_LPS`` covers one hydrant
#: igniting per step; ``PRV_REGIME_SCALE_M`` is the PRV action span.
#:
#: ``FIRE_REQ_SCALE_LPS`` is 400, ABOVE the largest peak draw a corpus can hold
#: (5 burning junctions x 31.5 L/s = 157.7 L/s), because the
#: feature is clipped to [0, 1] and the severest fires must stay distinguishable.
FIRE_REQ_SCALE_LPS = 400.0
FIRE_DREQ_SCALE_LPS = 50.0
PRV_REGIME_SCALE_M = 20.0

#: Smallest setting change that counts as an ACTUATION. Without it the exact
#: float comparison never settles -- a target one ULP from the current setting
#: writes the toolkit every step and reports every actuator as "changed", which
#: is hydraulically a no-op but makes the control-activity statistic (printed by
#: the evaluator) count a holding policy as acting. 1e-6 is far below any
#: physical resolution: 1 micrometre of head, 1e-6 of relative pump speed.
WRITE_EPS = 1e-6


class ContinuousActionSpec:
    """Per-actuator continuous ranges, derived from a screened MD catalog.

    ``lo``/``hi`` are the smallest/largest VALID non-hold level of each head
    (pumps are additionally clamped to ``[PUMP_SPEED_MIN, PUMP_SPEED_MAX]``),
    ``design`` is the setpoint the shipped model ships with, and ``step`` is the
    per-control-interval movement limit.
    """

    def __init__(self, actuator_ids: List[str], actuator_types: np.ndarray,
                 lo: np.ndarray, hi: np.ndarray, design: np.ndarray, step: np.ndarray):
        self.actuator_ids = list(actuator_ids)
        self.actuator_types = np.asarray(actuator_types, dtype=np.int32)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.design = np.clip(np.asarray(design, dtype=np.float64), self.lo, self.hi)
        self.step = np.asarray(step, dtype=np.float64)
        assert len({len(self.actuator_ids), len(self.lo), len(self.hi),
                    len(self.design), len(self.step)}) == 1

    @property
    def n(self) -> int:
        return len(self.actuator_ids)

    @property
    def span(self) -> np.ndarray:
        return np.maximum(self.hi - self.lo, 1e-9)

    @property
    def scale(self) -> np.ndarray:
        """Half-range used to map ``a in [-1, 1]`` onto a target setpoint.

        The LARGER of the two one-sided distances from the design value, so
        ``a = +-1`` can reach whichever end is further away and every point of
        ``[lo, hi]`` is addressable; the clip in :meth:`ContinuousWDSEnv.step`
        handles the shorter side.
        """
        return np.maximum(np.maximum(self.hi - self.design, self.design - self.lo), 1e-9)

    @property
    def is_pump(self) -> np.ndarray:
        return self.actuator_types == ACTUATOR_TYPE_PUMP

    # -- construction ---------------------------------------------------
    @classmethod
    def from_catalog(cls, catalog: MultiDiscreteActionCatalog, inp_path: str | Path,
                     *, valve_step_m: float, pump_step: float) -> "ContinuousActionSpec":
        import wntr

        wn = wntr.network.WaterNetworkModel(str(inp_path))
        lo, hi, design, step = [], [], [], []
        for k in range(catalog.n_actuators):
            aid = str(catalog.actuator_ids[k])
            is_pump = int(catalog.actuator_types[k]) == ACTUATOR_TYPE_PUMP
            vals = [float(catalog.values[k, j]) for j in range(1, catalog.max_levels)
                    if catalog.valid_mask[k, j] and not np.isnan(catalog.values[k, j])]
            link = wn.get_link(aid)
            # a PUMP's design point is its base speed (WNTR leaves
            # `initial_setting` None on pumps); a PRV's is its initial setting
            raw = link.base_speed if is_pump else link.initial_setting
            if raw is None:
                raw = PUMP_SPEED_MAX if is_pump else (float(np.median(vals)) if vals else 20.0)
            d = float(raw)
            if is_pump:
                a = max(min(vals) if vals else PUMP_SPEED_MIN, PUMP_SPEED_MIN)
                b = min(max(vals) if vals else PUMP_SPEED_MAX, PUMP_SPEED_MAX)
                if b <= a:
                    a, b = PUMP_SPEED_MIN, PUMP_SPEED_MAX
                step.append(float(pump_step))
            else:
                # a PRV setting is a pressure in metres; the .inp stores psi and
                # WNTR hands it back in metres already (SI model units)
                a = min(vals) if vals else max(d - 20.0, 2.0)
                b = max(vals) if vals else d + 20.0
                a, b = min(a, d), max(b, d)
                step.append(float(valve_step_m))
            lo.append(a); hi.append(b); design.append(d)
        return cls(list(catalog.actuator_ids), catalog.actuator_types,
                   np.array(lo), np.array(hi), np.array(design), np.array(step))

    def subset(self, keep: np.ndarray) -> "ContinuousActionSpec":
        """A spec over the actuators where ``keep`` is True (order preserved).

        Used by the PRV-only track: the pump dims have ``design == hi == 1.0``
        on the shipped design, so their only authority is DOWNWARD -- cutting
        source flow that surfaces ~100 steps later through storage. Dropping
        them leaves the PRVs, the only lever known to prevent a collapse.
        Actuators outside the spec are never written and stay at their initial
        setting (pumps: 1.0 under ``initial_actuation_mode: max``).
        """
        keep = np.asarray(keep, dtype=bool)
        idx = np.flatnonzero(keep)
        return ContinuousActionSpec([self.actuator_ids[i] for i in idx],
                                    self.actuator_types[idx], self.lo[idx], self.hi[idx],
                                    self.design[idx], self.step[idx])

    def to_json(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "actuator_ids": self.actuator_ids,
            "actuator_types": [int(t) for t in self.actuator_types],
            "lo": [float(x) for x in self.lo],
            "hi": [float(x) for x in self.hi],
            "design": [float(x) for x in self.design],
            "step": [float(x) for x in self.step],
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "ContinuousActionSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["actuator_ids"], np.asarray(d["actuator_types"], dtype=np.int32),
                   np.asarray(d["lo"]), np.asarray(d["hi"]),
                   np.asarray(d["design"]), np.asarray(d["step"]))

    def hash(self) -> str:
        import hashlib
        blob = json.dumps(self.to_json(), sort_keys=True).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()


class ContinuousWDSEnv:
    """Gymnasium-style Box wrapper over a factored :class:`~wds.envs.env.WDSEnv`.

    The action is a POSITION command referenced to the design setpoint (see the
    module docstring); the wrapper slews each actuator toward it at no more than
    ``spec.step`` per control interval. Everything except the action space and
    the appended observation features passes through untouched;
    ``info["action_mask"]`` is REMOVED (there is nothing to mask — the movement
    limit is applied by the wrapper).
    """

    #: appended features, in this order: per-actuator normalised
    #: delta-from-design (K), a binary fire flag (1), and optionally the
    #: scenario-paired do-nothing return (1).

    def __init__(self, inner, spec: ContinuousActionSpec, *, deadband: float = 0.0,
                 scenario_baseline: Dict[str, Any] | None = None,
                 action_cost: float = 0.0,
                 deviation_cost: float = 0.0,
                 extra_features: bool = False):
        self.inner = inner
        self.spec = spec
        self.deadband = float(deadband)
        #: Append the STATE THAT CAUSES COLLAPSE (a tank emptying after
        #: ignition) and the fire PHASE, which the core observation does not
        #: carry in usable form:
        #:   tank_state  (2 x n_tanks): usable fraction, projected time-to-empty
        #:                              at the current drawdown (fraction of horizon)
        #:   fire_phase  (4): steps since first request / 288, total request /
        #:                    FIRE_REQ_SCALE, one-step change / FIRE_DREQ_SCALE, t/288
        #:   prv_regime  (n_prv): (setpoint - downstream pressure) / PRV_REGIME_SCALE,
        #:                        which says whether a PRV dimension is LIVE
        self.extra_features = bool(extra_features)
        self._n_tanks = 0
        self._prv_idx: List[int] = []
        self._prev_tank: np.ndarray | None = None
        self._prev_req = 0.0
        self._onset_step: int | None = None
        self._t = 0
        #: scaled reward charged per ACTUATOR THAT MOVED, per step. Penalises
        #: CHURN. 0.0 = off, which is every shipped config.
        self.action_cost = float(action_cost)
        #: scaled reward charged per step, proportional to the mean absolute
        #: DEVIATION of the commanded posture from the design, in action units.
        #: Penalises BEING off-design. A churn cost does not reach it --
        #: a policy can move once and sit off-design for free. 0.0 = off.
        self.deviation_cost = float(deviation_cost)
        # The per-scenario do-nothing return, as CONDITIONING information. The
        # scenario lottery dwarfs every treatment effect, so a critic that
        # cannot tell an easy scenario from a hard one spends its capacity on
        # the draw instead of on the policy. The feature is independent of the policy, so it is
        # unbiased; it just lets the value function subtract the lottery.
        from wds.envs.env import load_scenario_baseline  # lazy: keeps this module free of gymnasium
        self._sb_enabled = bool(scenario_baseline)
        self._sb_map, self._sb_scale = load_scenario_baseline(scenario_baseline)
        self._sb_value = 0.0
        self._cur = spec.design.astype(np.float64).copy()
        # the wrapper writes through the SAME toolkit helper the MD decoder
        # uses, so PRV/pump write semantics (no STATUS write on a PRV; STATUS
        # before SETTING on a pump; m->psi conversion) cannot drift apart
        self._core = inner.core if hasattr(inner, "core") else inner

    # -- gymnasium surface ------------------------------------------------
    @property
    def action_space(self):
        import gymnasium

        return gymnasium.spaces.Box(-1.0, 1.0, shape=(self.spec.n,), dtype=np.float32)

    @property
    def n_extra_features(self) -> int:
        n = self.spec.n + 1 + (1 if self._sb_enabled else 0)
        if self.extra_features:
            # counts come from the SPEC and the model, not from state that only
            # exists after the first reset -- `observation_space` is read by the
            # trainer before any episode runs, and a wrong width there is a
            # silent contract break rather than an error
            n_tanks = self._n_tanks or len(getattr(self._core, "_tank_ids", []) or [])
            if not n_tanks:
                try:
                    import wntr
                    n_tanks = len(wntr.network.WaterNetworkModel(
                        str(self._core.inp_path)).tank_name_list)
                except Exception:                       # noqa: BLE001
                    n_tanks = 0
            n_prv = len(self._prv_idx) or int((~self.spec.is_pump).sum())
            n += 2 * n_tanks + 4 + n_prv
        return n

    @property
    def observation_space(self):
        import gymnasium

        inner = self.inner.observation_space
        return gymnasium.spaces.Box(
            -np.inf, np.inf, shape=(int(inner.shape[0]) + self.n_extra_features,), dtype=np.float32)

    @property
    def core(self):
        return self._core

    @property
    def current_settings(self) -> np.ndarray:
        return self._cur.copy()

    # -- features ---------------------------------------------------------
    def _features(self, info) -> np.ndarray:
        """The policy's OWN coordinates: where each actuator sits
        relative to its design value, and whether anything is burning."""
        rel = (self._cur - self.spec.design) / self.spec.span
        fire = float(info.get("fire_req_total_lps", 0.0) or 0.0)
        feats = [rel, [1.0 if fire > 0.0 else 0.0]]
        if self._sb_enabled:
            feats.append([self._sb_value])
        if self.extra_features:
            feats.append(self._extra(info, fire))
        return np.concatenate(feats).astype(np.float32)

    def _extra(self, info, fire_req: float) -> np.ndarray:
        """The extra features (see ``__init__``); every entry in [-1, 1]."""
        core = self._core
        horizon = float(max(int(getattr(core, "horizon_steps", 288)), 1))
        out: List[float] = []
        # -- tank_state: usable fraction and projected time-to-empty ----------
        levels = info.get("tank_levels_m")
        if self._n_tanks and levels is not None:
            lv = np.asarray(levels, dtype=np.float64)[: self._n_tanks]
            mins = np.asarray(core._tank_min_levels, dtype=np.float64)[: self._n_tanks]
            maxs = np.asarray(core._tank_max_levels, dtype=np.float64)[: self._n_tanks]
            usable = np.maximum(lv - mins, 0.0)
            frac = np.clip(usable / np.maximum(maxs - mins, 1e-9), 0.0, 1.0)
            if self._prev_tank is None or self._prev_tank.shape != lv.shape:
                draw = np.zeros_like(lv)
            else:
                draw = np.maximum(self._prev_tank - lv, 0.0)
            self._prev_tank = lv.copy()
            with np.errstate(divide="ignore", invalid="ignore"):
                tte = np.where(draw > 1e-9, usable / np.maximum(draw, 1e-9), np.inf)
            tte_f = np.clip(tte / horizon, 0.0, 1.0)      # 1.0 = not draining / > horizon
            out.extend(frac.tolist())
            out.extend(tte_f.tolist())
        elif self._n_tanks:
            out.extend([1.0] * (2 * self._n_tanks))
        # -- fire_phase ----------------------------------------------------------
        if fire_req > 0.0 and self._onset_step is None:
            self._onset_step = self._t
        since = 0.0 if self._onset_step is None else (self._t - self._onset_step) / horizon
        dreq = (fire_req - self._prev_req) / FIRE_DREQ_SCALE_LPS
        self._prev_req = fire_req
        out.extend([float(np.clip(since, 0.0, 1.0)),
                    float(np.clip(fire_req / FIRE_REQ_SCALE_LPS, 0.0, 1.0)),
                    float(np.clip(dreq, -1.0, 1.0)),
                    float(np.clip(self._t / horizon, 0.0, 1.0))])
        # -- prv_regime: setpoint minus downstream pressure, in spans -------------
        if self._prv_idx:
            from wntr.epanet.util import EN
            tk = core._tk
            for k in self._prv_idx:
                aid = str(self.spec.actuator_ids[k])
                val = 0.0
                n2 = self._prv_dn_node.get(aid)
                if n2 is not None and tk is not None:
                    try:
                        p_dn = float(core._p_to_si(float(tk.ENgetnodevalue(int(n2), int(EN.PRESSURE)))))
                        val = (float(self._cur[k]) - p_dn) / PRV_REGIME_SCALE_M
                    except Exception:           # noqa: BLE001
                        val = 0.0
                out.append(float(np.clip(val, -1.0, 1.0)))
        return np.asarray(out, dtype=np.float32)

    def _resolve_prv_nodes(self) -> None:
        """Toolkit node index of each PRV's END (downstream) node, once per
        process. WNTR's ``ENepanet`` exposes no ``ENgetlinknodes``, so the end
        node is read from the model file and resolved by name."""
        if getattr(self, "_prv_dn_node", None):
            return
        self._prv_dn_node: Dict[str, int] = {}
        core = self._core
        tk = core._tk
        if tk is None or not self._prv_idx:
            return
        try:
            import wntr
            wn = wntr.network.WaterNetworkModel(str(core.inp_path))
            for k in self._prv_idx:
                aid = str(self.spec.actuator_ids[k])
                try:
                    end = wn.get_link(aid).end_node_name
                    self._prv_dn_node[aid] = int(tk.ENgetnodeindex(str(end)))
                except Exception:               # noqa: BLE001
                    continue
        except Exception:                       # noqa: BLE001
            self._prv_dn_node = {}
        # A FEATURE THAT SILENTLY BECOMES A CONSTANT IS WORSE THAN NO FEATURE:
        # the policy would see a column of zeros with nothing saying the regime
        # signal is missing. Say it once, loudly.
        _missing = [str(self.spec.actuator_ids[k]) for k in self._prv_idx
                    if str(self.spec.actuator_ids[k]) not in (self._prv_dn_node or {})]
        if _missing:
            import logging
            logging.getLogger("wds.envs.continuous").warning(
                "prv_regime: could not resolve the downstream node of %s -- those "
                "observation columns are a CONSTANT 0.0, not a measurement", _missing)

    def _reset_extra_state(self) -> None:
        core = self._core
        self._n_tanks = len(getattr(core, "_tank_ids", []) or [])
        self._prv_idx = [k for k in range(self.spec.n) if not bool(self.spec.is_pump[k])]
        self._resolve_prv_nodes()
        self._prev_tank = None
        self._prev_req = 0.0
        self._onset_step = None
        self._t = 0

    def _read_settings(self) -> np.ndarray:
        """Actual settings from the toolkit — the env's reset may have restored
        the .inp values, so the wrapper never trusts its own cache across a reset."""
        allv = np.asarray(self.inner._read_current_settings(), dtype=np.float64)
        # The spec may be a SUBSET of the inner catalog (the PRV-only track):
        # select by actuator id, never by position.
        ids = list(self.inner.catalog.actuator_ids)
        idx = [ids.index(str(a)) for a in self.spec.actuator_ids]
        return allv[idx]

    # -- API ---------------------------------------------------------------
    def reset(self, *args, **kwargs):
        obs, info = self.inner.reset(*args, **kwargs)
        self._cur = np.clip(self._read_settings(), self.spec.lo, self.spec.hi)
        if self.extra_features:
            self._reset_extra_state()
        if self._sb_enabled:
            sid = self.inner.get_scenario().scenario_id
            self._sb_value = self._sb_map.get(str(sid), 0.0) / self._sb_scale
            info["scenario_baseline"] = self._sb_value
        info.pop("action_mask", None)
        obs = np.concatenate([np.asarray(obs, dtype=np.float32), self._features(info)])
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if a.shape != (self.spec.n,):
            raise ValueError(f"continuous action must be ({self.spec.n},), got {a.shape}")
        # POSITION command referenced to the design, then slew-rate limited.
        # a = 0 -> target = design, which is a FIXED POINT: a constant policy
        # output is a constant posture, not a ramp (see the module docstring).
        want = np.clip(self.spec.design + a * self.spec.scale, self.spec.lo, self.spec.hi)
        move = np.clip(want - self._cur, -self.spec.step, self.spec.step)
        move = np.where(np.abs(move) < max(self.deadband, WRITE_EPS), 0.0, move)
        target = np.clip(self._cur + move, self.spec.lo, self.spec.hi)

        n_changed = 0
        for k in range(self.spec.n):
            if abs(target[k] - self._cur[k]) < WRITE_EPS:
                continue
            write_setting(self._core, str(self.spec.actuator_ids[k]),
                          int(self.spec.actuator_types[k]), float(target[k]))
            n_changed += 1
        self._cur = target

        # the inner WDSEnv would decode an MD vector; an all-hold vector makes
        # it a pure "advance the simulator" call, leaving the writes above as
        # the only actuation this step
        hold = np.zeros(self.inner.catalog.n_actuators, dtype=np.int32)
        obs, reward, terminated, truncated, info = self.inner.step(hold)
        info.pop("action_mask", None)
        self._t += 1

        # PER-ACTUATOR MOVEMENT COST (opt-in). Charged per actuator
        # that actually moved this step, in SCALED reward units so it is
        # commensurate with what the evaluator reports.
        #
        # A weight on band cannot express a preference over valve SUBSETS. A
        # per-actuator charge makes holding free and each additional valve
        # moved strictly costly, which is a preference over subsets expressible
        # in a scalar reward.
        if self.action_cost or self.deviation_cost:
            _dev = float(np.mean(np.abs((want - self.spec.design) / self.spec.scale)))
            cost = (float(self.action_cost) * float(n_changed)
                    + float(self.deviation_cost) * _dev)
            reward = float(reward) - cost
        info["n_actuators_changed"] = n_changed
        if self._sb_enabled:
            info["scenario_baseline"] = self._sb_value
        obs = np.concatenate([np.asarray(obs, dtype=np.float32), self._features(info)])
        return obs, reward, terminated, truncated, info

    def close(self):
        self.inner.close()


# =============================================================================
# Construction
# =============================================================================

def make_continuous_env(cfg: Dict[str, Any], *, observation_map: Dict[str, Any] | None = None,
                        spec: ContinuousActionSpec | None = None) -> ContinuousWDSEnv:
    """Build a :class:`ContinuousWDSEnv` from a training/eval config.

    Reads ``action_space.continuous_spec`` for the per-actuator ranges and
    movement limits unless ``spec`` is given. Picklable by construction,
    so ``functools.partial(make_continuous_env, cfg)`` is a valid VectorEnv factory.
    """
    from scripts import ROOT
    from wds.envs.env import make_env

    # The wrapper owns its synthetic segments (`actuator_delta`, `fire_active`,
    # ...) and appends them in THAT order, so the inner WDSEnv must see the
    # plain core map (make_env raises on a segment the core does not fill).
    if observation_map is not None:
        feats = [f for f in observation_map.get("features", [])
                 if f.get("meta", {}).get("segment") not in _WRAPPER_SEGMENTS]
        core_map = dict(observation_map)
        core_map["features"] = feats
        core_map["segments"] = [sg for sg in observation_map.get("segments", [])
                                if sg.get("name") not in _WRAPPER_SEGMENTS]
        core_map["obs_dim"] = len(feats)
    else:
        core_map = None
    # scenario_baseline is this wrapper's feature: the inner env must not see it (make_env rejects it).
    inner_env = {k: v for k, v in cfg.get("env", {}).items() if k != "scenario_baseline"}
    inner = make_env({**cfg, "env": inner_env}, observation_map=core_map)
    if spec is None:
        p = Path(cfg["action_space"]["continuous_spec"])
        spec = ContinuousActionSpec.from_json(p if p.is_absolute() else ROOT / p)
    sb_cfg = cfg.get("env", {}).get("scenario_baseline")
    return ContinuousWDSEnv(inner, spec,
                            deadband=float(cfg.get("action_space", {}).get("deadband", 0.0)),
                            scenario_baseline=sb_cfg,
                            action_cost=float(cfg.get("action_space", {})
                                              .get("action_cost", 0.0)),
                            deviation_cost=float(cfg.get("action_space", {})
                                                 .get("deviation_cost", 0.0)),
                            extra_features=bool(cfg.get("action_space", {})
                                                .get("extra_features", False)))
