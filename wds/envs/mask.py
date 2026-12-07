"""Per-actuator rate-limit masking for multi-discrete actions.

Operates natively on the per-actuator ``(n_actuators, max_levels)`` structure of
:mod:`wds.envs.catalog`: a level is valid when it is a real catalog level AND it
respects the per-actuator delta / dwell limits since the last change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from wds.envs.catalog import (
    ACTUATOR_TYPE_PUMP,
    MultiDiscreteActionCatalog,
)


@dataclass
class MultiDiscreteRateLimitConfig:
    """Rate limit configuration for multi-discrete masking."""

    enabled: bool = False
    pump_max_delta: float = 0.0
    valve_max_delta: float = 0.0
    pump_dwell_steps: int = 0
    valve_dwell_steps: int = 0
    emergency_bypass_head_m: float = 0.0
    emergency_delta_multiplier: float = 1.0
    epsilon: float = 1e-6


class MultiDiscreteMasker:
    """Per-actuator rate-limit masking for multi-discrete actions.

    Produces a shape ``(n_actuators, max_levels)`` boolean mask where
    ``True`` means the level is valid. Hold (index 0) is always valid.
    Padding slots are always invalid.

    Rate limits are applied per-actuator:
      - Delta constraint: mask levels whose ``|value - current| > max_delta``.
      - Dwell constraint: if actuator changed fewer than ``dwell_steps`` ago,
        mask all non-hold levels.
      - Emergency bypass: when ``service_min_pressure_m < emergency_bypass_head_m``,
        delta limits are multiplied by ``emergency_delta_multiplier``.

    Attributes:
        catalog: The multi-discrete action catalog.
        cfg: Rate limit configuration.
    """

    def __init__(
        self,
        catalog: MultiDiscreteActionCatalog,
        rate_limit_config: Dict[str, Any],
    ) -> None:
        self.catalog = catalog
        self.cfg = _build_config(rate_limit_config)
        self._prev_settings: Optional[np.ndarray] = None
        self._steps_since_change: Optional[np.ndarray] = None

    def reset(self, current_settings: np.ndarray) -> None:
        """Reset internal state at episode start.

        Args:
            current_settings: Shape ``(n_actuators,)`` float — current actuator values.
        """
        self._prev_settings = np.asarray(current_settings, dtype=np.float64).copy()
        # Start with full dwell elapsed so all actions are available on first step
        self._steps_since_change = np.where(
            self.catalog.actuator_types == ACTUATOR_TYPE_PUMP,
            self.cfg.pump_dwell_steps, self.cfg.valve_dwell_steps).astype(np.int32)

    def apply(
        self,
        current_settings: np.ndarray,
        *,
        emergency: bool = False,
    ) -> np.ndarray:
        """Compute dynamic rate-limit mask.

        Args:
            current_settings: Shape ``(n_actuators,)`` float — current actuator values.
            emergency: If ``True``, delta limits are relaxed by
                ``emergency_delta_multiplier``.

        Returns:
            Shape ``(n_actuators, max_levels)`` bool mask (already ANDed with
            the static valid mask from the catalog).
        """
        current_settings = np.asarray(current_settings, dtype=np.float64)

        if not self.cfg.enabled:
            return self.catalog.static_valid_mask()

        # Update dwell tracking
        self._update_dwell(current_settings)

        # Start with static mask
        mask = self.catalog.static_valid_mask()

        pump_delta_limit = self.cfg.pump_max_delta
        valve_delta_limit = self.cfg.valve_max_delta
        if emergency and self.cfg.emergency_delta_multiplier > 0:
            pump_delta_limit *= self.cfg.emergency_delta_multiplier
            valve_delta_limit *= self.cfg.emergency_delta_multiplier

        is_pump = self.catalog.actuator_types == ACTUATOR_TYPE_PUMP
        limit = np.where(is_pump, pump_delta_limit, valve_delta_limit)[:, None]
        dwell = np.where(is_pump, self.cfg.pump_dwell_steps, self.cfg.valve_dwell_steps)[:, None]
        delta = np.abs(self.catalog.values - current_settings[:, None])
        # within epsilon of current: always valid; `~(<=)`, not `>`, so a NaN delta counts as moved
        moved = ~(delta <= self.cfg.epsilon)

        # Delta constraint. 0.0 means FREEZE (only hold / the current
        # value pass the epsilon test above); a NEGATIVE limit disables
        # the constraint. The test must be `>= 0`, not `> 0`, or a 0.0
        # limit silently DISABLES the constraint instead of freezing.
        # Dwell constraint (skip during emergency).
        blocked = moved & (((limit >= 0.0) & (delta > limit))
                           | ((not emergency) & (dwell > 0) & (self._steps_since_change[:, None] < dwell)))
        blocked[:, 0] = False  # hold is always valid (its NaN value would otherwise read as moved)
        mask &= ~blocked  # padding stays False via the static mask

        return mask

    def _update_dwell(self, current_settings: np.ndarray) -> None:
        """Update steps-since-change tracking."""
        if self._prev_settings is None:
            self.reset(current_settings)
            return

        diff = np.abs(current_settings - self._prev_settings)
        changed = diff > self.cfg.epsilon

        self._steps_since_change = np.where(
            changed, 0, self._steps_since_change + 1
        )
        self._prev_settings = current_settings.copy()


def _build_config(raw: Dict[str, Any]) -> MultiDiscreteRateLimitConfig:
    """Build config from dict."""
    return MultiDiscreteRateLimitConfig(
        enabled=bool(raw.get("enabled", False)),
        pump_max_delta=float(raw.get("pump_max_delta", 0.0)),
        valve_max_delta=float(raw.get("valve_max_delta", 0.0)),
        pump_dwell_steps=int(raw.get("pump_dwell_steps", 0)),
        valve_dwell_steps=int(raw.get("valve_dwell_steps", 0)),
        emergency_bypass_head_m=float(raw.get("emergency_bypass_head_m", 0.0)),
        emergency_delta_multiplier=float(raw.get("emergency_delta_multiplier", 1.0)),
        epsilon=float(raw.get("epsilon", 1e-6)),
    )
