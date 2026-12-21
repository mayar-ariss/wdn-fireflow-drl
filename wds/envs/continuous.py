"""Continuous (Box) actuator control: the fine-control track.

PRVs and pump speeds need finer control than the 5 m / 2.5 m lattices express.
The action is a slew-rate-limited position, referenced to the design setpoint::

    a_k in [-1, 1]                              (policy output, one per actuator)
    target_k  = clip(design_k + a_k * scale_k,  lo_k, hi_k)
    current_k = current_k + clip(target_k - current_k, -step_k, +step_k)

with ``scale_k = max(hi_k - design_k, design_k - lo_k)`` and ``step_k`` the
per-interval limit from ``masking.rate_limits`` (``valve_max_delta`` metres for
a PRV, ``pump_max_delta`` relative speed for a pump).

It is a position, not a delta: a delta action integrates any constant bias
across the whole range and can walk the network into collapse. So ``a = 0`` is
the design setpoint and a fixed point, and the env (not a mask) enforces the
rate limit, so every point of ``[lo_k, hi_k]`` is reachable.

``[lo_k, hi_k]`` comes from the screened catalog's valid levels, so the
continuous space inherits the discrete one's exclusions. The wrapper appends
per-actuator ``(current - design) / span`` and a binary fire flag to the
observation.
"""
from __future__ import annotations

import hashlib

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from wds.envs.catalog import ACTUATOR_TYPE_PUMP, MultiDiscreteActionCatalog, write_setting

#: Lowest commanded relative pump speed: low pump levels collapse these zoned designs.
PUMP_SPEED_MIN = 0.80
PUMP_SPEED_MAX = 1.0

#: Observation segments this wrapper appends; stripped from the inner env's map.
_WRAPPER_SEGMENTS = frozenset({"actuator_delta", "fire_active",
                               "tank_state", "fire_phase", "prv_regime"})

#: Scales that keep the extra features O(1). ``FIRE_REQ_SCALE_LPS`` sits above the
#: largest corpus peak (157.7 L/s) so severe fires stay distinct after the [0, 1] clip.
FIRE_REQ_SCALE_LPS = 400.0
FIRE_DREQ_SCALE_LPS = 50.0
PRV_REGIME_SCALE_M = 20.0

#: Smallest setting change that counts as an actuation, so a one-ULP move does not
#: count a holding policy as acting. Far below any physical resolution.
WRITE_EPS = 1e-6


class ContinuousActionSpec:
    """Per-actuator continuous ranges, derived from a screened MD catalog.

    ``lo``/``hi`` are the smallest/largest valid non-hold level of each head
    (pumps are additionally clamped to ``[PUMP_SPEED_MIN, PUMP_SPEED_MAX]``),
    ``design`` is the setpoint the model's ``.inp`` carries, and ``step`` is the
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

        The larger one-sided distance from design, so all of ``[lo, hi]`` is
        addressable; the clip in :meth:`ContinuousWDSEnv.step` handles the other side.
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
            # WNTR leaves `initial_setting` None on pumps, so use base speed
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
                # WNTR returns PRV settings in metres already
                a = min(vals) if vals else max(d - 20.0, 2.0)
                b = max(vals) if vals else d + 20.0
                a, b = min(a, d), max(b, d)
                step.append(float(valve_step_m))
            lo.append(a); hi.append(b); design.append(d)
        return cls(list(catalog.actuator_ids), catalog.actuator_types,
                   np.array(lo), np.array(hi), np.array(design), np.array(step))

    def subset(self, keep: np.ndarray) -> "ContinuousActionSpec":
        """A spec over the actuators where ``keep`` is True (order preserved).

        Used by the PRV-only track: pumps sit at ``design == hi``, so they could
        only cut supply. Actuators outside the spec are never written and keep
        their initial setting (pumps: 1.0 under ``initial_actuation_mode: max``).
        """
        keep = np.asarray(keep, dtype=bool)
        idx = np.flatnonzero(keep)
        return ContinuousActionSpec([self.actuator_ids[i] for i in idx],
                                    self.actuator_types[idx], self.lo[idx], self.hi[idx],
                                    self.design[idx], self.step[idx])

    def to_json(self) -> Dict[str, Any]:
        return {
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

    The action is a position command (see the module docstring), slewed at most
    ``spec.step`` per interval. Everything but the action space and appended
    features passes through; ``info["action_mask"]`` is removed.
    """

    #: appended features, in this order: per-actuator normalised
    #: delta-from-design (K), a binary fire flag (1), then the extra features.

    def __init__(self, inner, spec: ContinuousActionSpec, *, deadband: float = 0.0,
                 extra_features: bool = False):
        self.inner = inner
        self.spec = spec
        self.deadband = float(deadband)
        #: Tank drawdown and fire phase, which the core observation lacks:
        #:   tank_state  (2 x n_tanks): usable fraction, projected time-to-empty
        #:                              at the current drawdown (fraction of horizon)
        #:   fire_phase  (4): steps since first request / H, total request /
        #:                    FIRE_REQ_SCALE, one-step change / FIRE_DREQ_SCALE, t/H
        #:   prv_regime  (n_prv): (setpoint - downstream pressure) / PRV_REGIME_SCALE,
        #:                        which says whether a PRV dimension is live
        self.extra_features = bool(extra_features)
        self._n_tanks = 0
        self._prv_idx: List[int] = []
        self._prev_tank: np.ndarray | None = None
        self._prev_req = 0.0
        self._onset_step: int | None = None
        self._t = 0
        self._cur = spec.design.astype(np.float64).copy()
        # writes go through catalog.write_setting, shared with the MD decoder
        self._core = inner.core if hasattr(inner, "core") else inner

    # -- gymnasium surface ------------------------------------------------
    @property
    def action_space(self):
        import gymnasium

        return gymnasium.spaces.Box(-1.0, 1.0, shape=(self.spec.n,), dtype=np.float32)

    @property
    def n_extra_features(self) -> int:
        n = self.spec.n + 1
        if self.extra_features:
            # not from reset state: the trainer reads observation_space before any episode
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
        """Each actuator's offset from design, and whether anything is burning."""
        rel = (self._cur - self.spec.design) / self.spec.span
        fire = float(info.get("fire_req_total_lps", 0.0) or 0.0)
        feats = [rel, [1.0 if fire > 0.0 else 0.0]]
        if self.extra_features:
            feats.append(self._extra(info, fire))
        return np.concatenate(feats).astype(np.float32)

    def _extra(self, info, fire_req: float) -> np.ndarray:
        """The extra features (see ``__init__``); every entry in [-1, 1]."""
        core = self._core
        horizon = float(max(int(core.horizon_steps), 1))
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
        """Toolkit index of each PRV's downstream node, resolved by name from the
        model file (WNTR's ``ENepanet`` has no ``ENgetlinknodes``)."""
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
        # A silently constant feature is worse than none, so warn.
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
        """Settings read from the toolkit, since reset may restore the .inp values."""
        allv = np.asarray(self.inner._read_current_settings(), dtype=np.float64)
        # The spec may be a subset (PRV-only track): select by id, not position.
        ids = list(self.inner.catalog.actuator_ids)
        idx = [ids.index(str(a)) for a in self.spec.actuator_ids]
        return allv[idx]

    # -- API ---------------------------------------------------------------
    def reset(self, *args, **kwargs):
        obs, info = self.inner.reset(*args, **kwargs)
        self._cur = np.clip(self._read_settings(), self.spec.lo, self.spec.hi)
        if self.extra_features:
            self._reset_extra_state()
        info.pop("action_mask", None)
        obs = np.concatenate([np.asarray(obs, dtype=np.float32), self._features(info)])
        return obs, info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if a.shape != (self.spec.n,):
            raise ValueError(f"continuous action must be ({self.spec.n},), got {a.shape}")
        # Position referenced to the design, then slew-limited (see module docstring).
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

        # all-hold: the inner step only advances the simulator
        hold = np.zeros(self.inner.catalog.n_actuators, dtype=np.int32)
        obs, reward, terminated, truncated, info = self.inner.step(hold)
        info.pop("action_mask", None)
        self._t += 1
        info["n_actuators_changed"] = n_changed
        obs = np.concatenate([np.asarray(obs, dtype=np.float32), self._features(info)])
        return obs, reward, terminated, truncated, info

    def close(self):
        self.inner.close()


# =============================================================================
# Construction
# =============================================================================

def continuous_spec_path(cfg: Dict[str, Any]) -> Path:
    """``action_space.continuous_spec``, resolved against the repo root: the file the env loads."""
    from wds.paths import ROOT

    p = Path(cfg["action_space"]["continuous_spec"])
    return p if p.is_absolute() else ROOT / p


def augment_observation_map(base: dict, spec: "ContinuousActionSpec") -> dict:
    """Base map + ``actuator_delta`` (K) + ``fire_active`` (1) + the extra features
    ``tank_state`` (2 x n_tanks), ``fire_phase`` (4), ``prv_regime`` (n_prv),
    in the exact order :class:`~wds.envs.continuous.ContinuousWDSEnv` appends them."""
    actuator_ids = list(spec.actuator_ids)
    prv_ids = [aid for aid, p in zip(spec.actuator_ids, spec.is_pump) if not bool(p)]
    out = dict(base)
    feats = list(base.get("features", []))
    segs = list(base.get("segments", []))
    cursor = int(base["obs_dim"])

    def _seg(name: str, names: list[str], units: str, meta_extra: dict | None = None):
        nonlocal cursor
        for i, nm in enumerate(names):
            feats.append({"index": cursor + i, "name": nm,
                          "meta": {"segment": name, "units": units, "synthetic": True}})
        segs.append({"name": name, "start": cursor, "length": len(names),
                     "meta": {"synthetic": True, **(meta_extra or {})}})
        cursor += len(names)

    _seg("actuator_delta", [f"actuator_delta/{aid}" for aid in actuator_ids],
         "fraction of the actuator's operating span", {"ids": list(actuator_ids)})
    _seg("fire_active", ["fire_active"], "binary")
    # every tank_levels feature is named "tank_level"; the ids live in the segment metadata
    _tseg = next((sg for sg in base.get("segments", []) if sg.get("name") == "tank_levels"), {})
    tank_ids = [str(t) for t in (_tseg.get("meta") or {}).get("ids") or []]
    _seg("tank_state", [f"tank_state/usable_frac/{t}" for t in tank_ids]
         + [f"tank_state/time_to_empty/{t}" for t in tank_ids],
         "usable fraction [0,1]; projected time-to-empty / horizon [0,1]",
         {"tank_ids": tank_ids})
    _seg("fire_phase", ["fire_phase/steps_since_onset", "fire_phase/total_request",
                        "fire_phase/delta_request", "fire_phase/t_frac"],
         "steps/horizon; L/s /400; L/s per step /50; t/horizon")
    _seg("prv_regime", [f"prv_regime/{aid}" for aid in prv_ids],
         "(setpoint - downstream pressure) / 20 m, clipped to [-1, 1]",
         {"ids": list(prv_ids)})
    out["features"] = feats
    out["segments"] = segs
    out["obs_dim"] = cursor
    out["contract_hash"] = "sha256:" + hashlib.sha256(
        json.dumps({"obs_dim": out["obs_dim"],
                    "names": [f["name"] for f in feats]}, sort_keys=True).encode()).hexdigest()
    return out


def make_continuous_env(cfg: Dict[str, Any], *, observation_map: Dict[str, Any] | None = None,
                        spec: ContinuousActionSpec | None = None) -> ContinuousWDSEnv:
    """Build a :class:`ContinuousWDSEnv` from a training/eval config.

    Reads ``action_space.continuous_spec`` for the per-actuator ranges and
    movement limits unless ``spec`` is given. Picklable by construction,
    so ``functools.partial(make_continuous_env, cfg)`` is a valid VectorEnv factory.
    """
    from wds.envs.env import make_env

    # make_env raises on segments the core does not fill, so strip the wrapper's.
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
    inner = make_env(cfg, observation_map=core_map)
    if spec is None:
        spec = ContinuousActionSpec.from_json(continuous_spec_path(cfg))
    return ContinuousWDSEnv(inner, spec,
                            deadband=float(cfg.get("action_space", {}).get("deadband", 0.0)),
                            extra_features=bool(cfg.get("action_space", {})
                                                .get("extra_features", False)))
