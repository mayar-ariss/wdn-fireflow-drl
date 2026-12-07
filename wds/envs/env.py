"""Gymnasium environment for multi-discrete control of an EPANET water network.

``WDSEnv`` is the ONE environment class that training, evaluation and the
baselines build. It composes

* :class:`wds.envs.epanet_control.EpanetControlEnv` -- the hydraulic simulator
  core (per-step EPANET solve, reward, observation, termination guards);
* :class:`wds.envs.catalog.MultiDiscreteActionCatalog` -- the
  ``(n_actuators, max_levels)`` action space and its EPANET decoder;
* :class:`wds.envs.mask.MultiDiscreteMasker` -- per-actuator rate-limit masks;

and the scenario injection, service-floor metrics and reward scaling.

API -- standard Gymnasium::

    env = make_env(cfg)                                   # cfg: a training config dict
    obs, info = env.reset(seed=None, options={"scenario": spec_dict})
    obs, reward, terminated, truncated, info = env.step(action)   # action: (K,) int

``info["action_mask"]`` is the ``(K, L)`` boolean mask of levels the policy may
pick on the NEXT step (hold at index 0 is always valid; padding never is).
``terminated`` is any early exit of the simulator (pressure collapse, PDA
failure, service-floor gate); ``truncated`` is the natural end
of the 24 h horizon.  ``EpanetControlEnv`` keeps its own internal protocol
(``reset -> (obs, mask, info)``, ``step(int) -> (obs, r, done, mask, info)``);
nothing outside this module needs to speak it.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from wds.envs.catalog import ACTUATOR_TYPE_PUMP, MultiDiscreteActionCatalog, decode_and_apply
from wds.envs.epanet_control import EpanetControlEnv
from wds.envs.mask import MultiDiscreteMasker

logger = logging.getLogger(__name__)

#: env.yaml keys that ``make_env`` consumes itself (``scenario_baseline``: read by
#: ``make_continuous_env``); every other key must be an
#: ``EpanetControlEnv`` constructor parameter or it is logged and dropped.
_ENV_KEYS_CONSUMED_HERE = frozenset({"factory", "spec_dir", "action_space", "reward_scale", "reward_clip", "scenario_baseline", "observation_norm"})

#: Termination reasons the simulator core reports as an EARLY exit. Anything
#: else (``"horizon"``) is the natural end of the episode -> ``truncated``.
TERMINAL_REASONS = frozenset(
    {"pressure_invalid", "pda_failure", "terminate_below_m"}
)

#: Observation segments the simulator core fills (``EpanetControlEnv._build_observation``).
_CORE_SEGMENTS = frozenset({"junction_service", "tank_levels", "tank_level_deltas", "time_features", "pump_speeds",
                            "pump_status", "valve_settings", "valve_status", "junction_fire_request"})


def load_scenario_baseline(sb: Optional[Dict[str, Any]]) -> Tuple[Dict[str, float], float]:
    """``(scenario_id -> do-nothing return, scale)`` of an ``env.scenario_baseline`` block; ``({}, 1.0)`` when off."""
    if not sb:
        return {}, 1.0
    from scripts import ROOT

    p = Path(str(sb["path"]))
    p = p if p.is_absolute() else ROOT / p
    return ({str(k): float(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()},
            float(sb.get("scale", 300.0)))


class WDSEnv(gym.Env):
    """Multi-discrete actuator control of a water network under wildfire stress."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        core: EpanetControlEnv,
        catalog: MultiDiscreteActionCatalog,
        *,
        observation_map: Dict[str, Any],
        reward_scale: float = 1.0,
        reward_clip: float | Tuple[float, float] | None = None,
        rate_limits: Optional[Dict[str, Any]] = None,
        observation_norm: Dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.core = core
        self.catalog = catalog
        # The core fills observation segments from this contract (see
        # EpanetControlEnv._build_observation).
        core.observation_map = observation_map
        self.observation_map = observation_map
        self.masker = MultiDiscreteMasker(catalog, rate_limits or {})
        self.reward_scale = float(reward_scale)
        self.reward_clip = reward_clip

        obs_dim = int(observation_map["obs_dim"])
        # Observation conditioning (opt-in; see OBS_SEGMENT_RANGES), built from the core map.
        self._obs_norm_enabled = bool((observation_norm or {}).get("enabled", False))
        self._obs_off = self._obs_scl = None
        if self._obs_norm_enabled:
            self._obs_off, self._obs_scl = build_obs_norm(observation_map)
        self._contract_checked = False

        self.observation_space = spaces.Box(
            -1.0 if self._obs_norm_enabled else -np.inf,
            1.0 if self._obs_norm_enabled else np.inf,
            shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.asarray(catalog.action_nvec, dtype=np.int64))

    def _condition(self, obs: np.ndarray) -> np.ndarray:
        """Apply the opt-in per-segment normalization; identity when disabled."""
        if not self._obs_norm_enabled:
            return np.asarray(obs, dtype=np.float32)
        x = np.asarray(obs, dtype=np.float32) * self._obs_scl + self._obs_off
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ props
    @property
    def n_actuators(self) -> int:
        return self.catalog.n_actuators

    @property
    def max_levels(self) -> int:
        return self.catalog.max_levels

    @property
    def service_pressure_min_m(self) -> float:
        return float(self.core.service_pressure_min_m)

    def get_scenario(self):
        return self.core.get_scenario()

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        """Reset the simulator.

        ``options={"scenario": spec}`` (a ``ScenarioSpec`` or its dict) injects a
        wildfire scenario; the scenario's own seed then drives the episode. With
        no scenario the core keeps its current scenario (or a quiet default) and
        ``seed`` re-seeds its RNG when given.
        """
        super().reset(seed=seed)
        scenario = (options or {}).get("scenario")
        if scenario is not None:
            obs, _, info = self.core.reset_with_scenario(scenario)
        else:
            obs, _, info = self.core.reset(seed=seed)
        info = self._finish_info(info)
        settings = self._read_current_settings()
        self.masker.reset(settings)
        info["action_mask"] = self.masker.apply(settings)
        if not self._contract_checked:
            # Runs at the FIRST reset, not in make_env: the core's id lists are
            # empty until the EPANET model is opened.
            validate_observation_contract(self.core, self.observation_map)
            self._contract_checked = True
        return self._condition(obs), info

    def step(self, action):
        """Apply a ``(K,)`` level-index vector, advance one control interval."""
        action = np.asarray(action, dtype=np.int32)
        # 1. write every actuator command to EPANET (hold = no write);
        # 2. advance the core with its noop action, which runs the hydraulic
        #    solve, the reward and the termination guards (action 0 has no side
        #    effect by construction -- see EpanetControlEnv._apply_action).
        decode_and_apply(action, self.catalog, self.core)
        obs, reward, done, _, info = self.core.step(0)

        raw = float(reward)
        scaled = raw * self.reward_scale
        clip = self.reward_clip
        if clip is not None:
            lo, hi = (float(clip[0]), float(clip[1])) if isinstance(clip, (list, tuple)) else (-float(clip), float(clip))
            scaled = float(np.clip(scaled, lo, hi))
            info.setdefault("reward_clip", [lo, hi] if isinstance(clip, (list, tuple)) else float(clip))
        info.setdefault("reward_raw", raw)
        info["reward_total"] = scaled
        info = self._finish_info(info)

        settings = self._read_current_settings()
        min_p = info.get("service_min_pressure_m")
        emergency = min_p is not None and float(min_p) < self.masker.cfg.emergency_bypass_head_m
        info["action_mask"] = self.masker.apply(settings, emergency=emergency)

        reason = info.get("termination_reason") if done else None
        # `solver_failure_is_truncation`: a numerical failure
        # of the hydraulic solver is reported as a TRUNCATION so the value is
        # bootstrapped and no absorbing charge is paid -- it is not a collapse.
        terminated = (bool(done) and reason in TERMINAL_REASONS
                      and not bool(info.get("solver_failure_truncated", False)))
        truncated = bool(done) and not terminated
        return self._condition(obs), scaled, terminated, truncated, info

    def close(self) -> None:
        self.core.close()

    # ------------------------------------------------------------- internals
    def _finish_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """Service-floor bookkeeping the core does not stamp itself."""
        info = dict(info or {})
        info.setdefault("service_threshold_m", self.service_pressure_min_m)
        return info

    def _read_current_settings(self) -> np.ndarray:
        """Current actuator settings in the catalog's units (SI for PRVs)."""
        from wntr.epanet.util import EN

        core = self.core
        settings = np.zeros(self.catalog.n_actuators, dtype=np.float64)
        for k, aid in enumerate(self.catalog.actuator_ids):
            link_idx = core._link_index.get(aid)
            if link_idx is None:
                link_idx = int(core._tk.ENgetlinkindex(str(aid)))
                core._link_index[str(aid)] = link_idx
            raw = float(core._tk.ENgetlinkvalue(link_idx, int(EN.SETTING)))
            # Catalog levels are authored in SI (metres for a PRV setpoint) so the
            # raw native-unit read has to be converted; a pump SETTING is a
            # dimensionless relative speed and passes through untouched.
            if int(self.catalog.actuator_types[k]) == ACTUATOR_TYPE_PUMP:
                settings[k] = raw
            else:
                settings[k] = core._valve_setting_to_si(aid, raw)
        return settings



# =============================================================================
# Observation conditioning (opt-in)
# =============================================================================

#: Physical range per observation segment, used ONLY when
#: ``env.observation_norm.enabled`` is true. Each entry maps its segment
#: affinely onto [-1, 1] and then clips.
#:
#: WHY THIS EXISTS. The package ships no observation normalizer of any kind
#: (no VecNormalize, no running obs_rms anywhere in rl/, scripts/ or wds/),
#: and only ONE segment is scaled at source (``valve_settings``, against
#: ``prv_obs_range``). Without it, ``junction_service`` arrives in raw metres
#: and ``junction_fire_request`` in raw L/s and both feed a ReLU MLP directly.
#:
#: WHY IT IS OFF BY DEFAULT. Turning it on CHANGES THE MDP the policy sees, so
#: a normalized run must not be compared with an unnormalized one. The setting is
#: stamped into ``run_spec.json`` via ``observation_norm_fingerprint`` so the
#: two cannot be paired silently -- the same discipline as
#: ``reward_fingerprint`` and ``design_fingerprint``.
#:
#: The ranges are engineering choices, not measurements. They are deliberately
#: WIDER than observed data so a collapse or an overshoot stays representable
#: rather than saturating: pressure covers deep negative excursions, fire covers
#: one hydrant's 31.5 L/s draw with headroom.
OBS_SEGMENT_RANGES: Dict[str, tuple] = {
    # BAND-ANCHORED. Maps the floor (25 m) to 0.0 and the cap
    # (55 m) to +1.0, so the feature IS the band margin; -5 m saturates at -1,
    # which is deeper than any pressure an episode survives (the gate is 0 m).
    # A wider range would squeeze the 30 m band into a small slice of the
    # feature and spend the rest on states that end the episode.
    "junction_service":      (-5.0, 55.0),     # m, band-anchored (see above)
    "junction_fire_request": (0.0, 120.0),     # L/s, per-node draw is 31.5
    "tank_levels":           (0.0, 60.0),      # m
    "tank_level_deltas":     (-3.0, 3.0),      # m per control interval
    "pump_speeds":           (0.0, 1.5),       # relative speed
    "pump_status":           (0.0, 1.0),
    "valve_settings":        (-1.0, 1.0),      # already normalized at source
    "valve_status":          (0.0, 1.0),
    "time_features":         (-1.0, 1.0),      # already sin/cos
    "scenario_baseline":     (-1.0, 1.0),      # already divided by its scale
    "fire_active":           (0.0, 1.0),
    "actuator_delta":        (-1.0, 1.0),
    "macro_state":           (-1.0, 1.0),
}


def build_obs_norm(observation_map: Dict[str, Any]) -> tuple:
    """Per-feature ``(offset, scale)`` mapping each segment onto [-1, 1].

    Returns ``(offset, scale)`` float32 arrays of length ``obs_dim`` such that
    ``clip(x * scale + offset, -1, 1)`` is the conditioned observation. A
    segment with no entry in :data:`OBS_SEGMENT_RANGES` is passed through.
    """
    feats = observation_map.get("features", [])
    n = int(observation_map["obs_dim"])
    offset = np.zeros(n, dtype=np.float32)
    scale = np.ones(n, dtype=np.float32)
    for i, f in enumerate(feats[:n]):
        seg = (f.get("meta") or {}).get("segment", "")
        rng = OBS_SEGMENT_RANGES.get(seg)
        if rng is None:
            continue
        lo, hi = float(rng[0]), float(rng[1])
        if hi <= lo:
            continue
        scale[i] = 2.0 / (hi - lo)
        offset[i] = -1.0 - 2.0 * lo / (hi - lo)
    return offset, scale


def observation_norm_fingerprint(enabled: bool, observation_map: Dict[str, Any]) -> str:
    """Stable hash of the conditioning actually applied, for ``run_spec.json``.

    ``"none"`` when disabled, so an unnormalized run keeps a distinguishable
    stamp rather than an absent one -- absent is not the same as matching.
    """
    import hashlib

    if not enabled:
        return "none"
    payload = json.dumps(
        {"ranges": {k: list(v) for k, v in sorted(OBS_SEGMENT_RANGES.items())},
         "obs_dim": int(observation_map["obs_dim"])},
        sort_keys=True)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:32]


def validate_observation_contract(core, observation_map: Dict[str, Any]) -> None:
    """Raise when the observation map does not describe the loaded model.

    Every fill site in ``EpanetControlEnv`` writes ``take = min(length, actual)``
    and pads the rest, so a map built for a DIFFERENT design loads silently and
    the policy reads wrong columns: commanded actuators go unobserved and
    junctions become invisible, with no warning anywhere.
    """
    counts = {
        "junction_service": len(core._junction_ids or []),
        "junction_fire_request": len(core._junction_ids or []),
        "tank_levels": len(core._tank_ids or []),
        "tank_level_deltas": len(core._tank_ids or []),
        "pump_speeds": len(core._pump_ids or []),
        "pump_status": len(core._pump_ids or []),
        "valve_settings": len(core._valve_ids or []),
        "valve_status": len(core._valve_ids or []),
    }
    declared: Dict[str, int] = {}
    for f in observation_map.get("features", []):
        seg = (f.get("meta") or {}).get("segment", "")
        declared[seg] = declared.get(seg, 0) + 1
    bad = [(seg, declared.get(seg, 0), n)
           for seg, n in counts.items()
           if n > 0 and declared.get(seg, 0) != n]
    if bad:
        detail = "; ".join(f"{seg}: map declares {d}, model has {a}" for seg, d, a in bad)
        raise ValueError(
            "observation map does not describe the loaded network model -- "
            f"{detail}. The fill sites truncate with min(length, actual), so this "
            "would load SILENTLY and the policy would read wrong columns. "
            "Regenerate the spec directory for this model (onboard_network.py) "
            "or point env.spec_dir at the matching specs.")

# =============================================================================
# Construction from a training / evaluation config
# =============================================================================


def make_env(
    cfg: Dict[str, Any],
    *,
    observation_map: Dict[str, Any] | None = None,
    catalog: MultiDiscreteActionCatalog | None = None,
) -> WDSEnv:
    """Build a :class:`WDSEnv` from a full training/eval config dict.

    Reads ``cfg["env"]`` (or ``cfg["evaluation"]["env"]`` when present) for the
    simulator parameters, ``cfg["env"]["spec_dir"]`` for the observation and
    action contracts, and ``cfg["masking"]["rate_limits"]`` for the masker.
    Picklable by construction (module-level function + plain dicts), so
    ``functools.partial(make_env, cfg)`` is a valid :class:`VectorEnv` factory.
    """
    import inspect

    from scripts.common import _guard_network_path, resolve_spec_dir

    env_cfg = dict(cfg.get("evaluation", {}).get("env") or cfg.get("env", {}))
    spec_dir = resolve_spec_dir(cfg)

    if observation_map is None:
        observation_map = json.loads((spec_dir / "observation_map.json").read_text(encoding="utf-8"))
    # Any segment the core does not fill would be a silent constant-0.0 column.
    extra = sorted({(f.get("meta") or {}).get("segment", "") for f in observation_map.get("features", [])}
                   - _CORE_SEGMENTS)
    if extra or cfg.get("action_abstraction") is not None:
        raise ValueError(
            f"observation map declares segments the simulator core does not fill ({extra}) or the config sets "
            "action_abstraction; the multi-discrete env supports neither. Use the canonical specs/ map; "
            "a continuous spec map goes through make_continuous_env, which appends its own features.")
    if env_cfg.get("scenario_baseline"):
        raise ValueError("env.scenario_baseline is a continuous-track feature (make_continuous_env appends it); "
                         "the multi-discrete WDSEnv would silently drop it.")
    if catalog is None:
        catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(cfg)))

    # Only constructor parameters of the core reach it; the remaining env.yaml
    # keys (factory, spec_dir, action_space, reward_scale, ...) are consumed here.
    ctor = set(inspect.signature(EpanetControlEnv.__init__).parameters) - {"self"}
    core_kwargs = {k: v for k, v in env_cfg.items() if k in ctor}
    dropped = sorted(set(env_cfg) - ctor - _ENV_KEYS_CONSUMED_HERE)
    if dropped:
        logger.warning("env config keys ignored (not EpanetControlEnv parameters): %s", dropped)
    for key in ("inp_path", "action_catalog_path", "customer_junctions_path"):
        if key in core_kwargs:
            _guard_network_path(Path(str(core_kwargs[key])), f"env.{key}")
    core = EpanetControlEnv(**core_kwargs)

    return WDSEnv(
        core,
        catalog,
        observation_map=observation_map,
        reward_scale=float(env_cfg.get("reward_scale", 1.0)),
        reward_clip=env_cfg.get("reward_clip"),
        rate_limits=cfg.get("masking", {}).get("rate_limits", {}),
        observation_norm=env_cfg.get("observation_norm"),
    )


def catalog_path_from_config(cfg: Dict[str, Any]) -> Path:
    """``action_space.catalog_path`` if set, else ``<spec_dir>/multi_discrete/action_catalog_md.json``."""
    from scripts import ROOT
    from scripts.common import _guard_network_path, resolve_spec_dir

    p = cfg.get("action_space", {}).get("catalog_path")
    path = Path(p) if p else resolve_spec_dir(cfg) / "multi_discrete" / "action_catalog_md.json"
    if not path.is_absolute():
        path = ROOT / path
    _guard_network_path(path, "action_space.catalog_path")
    return path


# =============================================================================
# Small helpers shared by the trainer, the evaluator and the baselines
# =============================================================================


def stack_action_masks(infos) -> np.ndarray:
    """``(N, K, L)`` bool array from a list of per-env info dicts."""
    return np.stack([np.asarray(i["action_mask"], dtype=bool) for i in infos])


def sample_valid_action(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform random level per actuator among the levels ``mask`` allows."""
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(mask.shape[0], dtype=np.int32)
    for k in range(mask.shape[0]):
        valid = np.flatnonzero(mask[k])
        out[k] = int(rng.choice(valid)) if valid.size else 0
    return out


def unwrap_to_epanet(env: Any) -> EpanetControlEnv:
    """Return the :class:`EpanetControlEnv` inside ``env`` (a ``WDSEnv`` or any wrapper)."""
    seen: set[int] = set()
    cur = env
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, EpanetControlEnv):
            return cur
        seen.add(id(cur))
        nxt = None
        for attr in ("core", "env", "_env"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and nxt is not cur:
                break
        cur = nxt
    raise ValueError("Could not find EpanetControlEnv in wrapper chain.")
