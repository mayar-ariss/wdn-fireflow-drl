"""Scoring for ``EpanetControlEnv``: the hinge reward, service and fire-delivery
metrics, the info dict and the absorbing-state dominance check.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class ScoringMixin:
    """Mixin of :class:`wds.envs.epanet_control.EpanetControlEnv`; reads and writes its state."""

    def _compute_reward_from_pressures(self, pressures: np.ndarray | None) -> float:
        """Live reward: ``-w_b x`` the demand-weighted band deficit (metres), in
        ``[-w_b x hinge_cap_m, 0]``. Negative pressure is not a graded cost: it
        terminates the episode (gate in step()) and pays the absorbing charge.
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
        # Reported band compliance: the two-sided count fraction (a diagnostic)
        self.band_fraction = max(0.0, 1.0 - violation_frac - above_cap_frac)
        # the demand-weighted band DEFICIT (metres, >= 0): the reward and the
        # evaluation endpoint
        self.band_deficit_m = self._demand_weighted_deficit(pressures)
        self._rc_in_band = -float(self.in_band_bonus_weight) * float(self.band_deficit_m)
        reward = self._rc_in_band

        # fire delivery diagnostics (not paid: the fire enters through the hinge weights)
        fire_metrics = self._compute_fire_delivery_metrics(pressures, self._step)
        self.fire_req_total_lps = float(fire_metrics.get("fire_req_total_lps", 0.0))
        self.fire_delivery_ratio = float(fire_metrics.get("fire_flow_served_ratio", 0.0))
        self.fire_pressure_min_m = float(fire_metrics.get("fire_pressure_min_m", 0.0))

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

        Per-junction thresholds are required; ``_load_per_junction_thresholds``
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
        """Compute fire delivery metrics by proportional attribution.

        PDA curtails base and fire demand alike, so the fire delivered is
        EN.DEMAND x fire / (base x pat(t) + fire). Post-curtailment pressure
        cannot measure delivery (it settles near p_req and reads ~1.0), and
        ``actual - base`` goes negative when the base is curtailed.

        Args:
            pressures: Junction pressure array (m).
            step: Current simulation step.

        Returns:
            Dict with fire_req_total_lps (L/s), fire_flow_served_ratio (0 to 1)
            and fire_pressure_min_m (minimum pressure at fire junctions, m).
        """
        fire_by_j = self._fire_request_by_junction(step)
        if not fire_by_j:
            return {
                "fire_req_total_lps": 0.0,
                "fire_flow_served_ratio": 0.0,
                "fire_pressure_min_m": 0.0,
            }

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

            # Pattern-scaled base demand at this timestep.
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

    def _compute_customer_indices(self) -> np.ndarray | None:
        if not self._customer_ids:
            return None
        idx = self._junction_index
        indices = [idx[j] for j in self._customer_ids if j in idx]
        if not indices:
            return None
        return np.asarray(indices, dtype=int)

    def _step_weights_lps(self) -> np.ndarray | None:
        """Requested demand at THIS step per junction, L/s: base x pattern x
        multiplier + fire request. ``None`` before the model is open."""
        if self._base_demands_m3s is None or not self._junction_ids:
            return None
        base = np.asarray(self._base_demands_m3s, dtype=np.float64) * 1000.0
        if self._junction_pattern_mults is not None:
            # Index by the clock, not the step counter: ENnextH stops at tank events, so
            # the solved time can lag 300 x step, and the weights must match that solve.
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
        """Raise ValueError if dying can beat surviving.

        The live reward is bounded below by ``-in_band_bonus_weight * hinge_cap_m``,
        clipped at ``-step_penalty_clip``; a death costs ``absorbing_charge_per_step``
        per remaining step, so dominance needs ``charge >= min(clip, w_b * cap)``.
        Nothing derives the charge from the live range, so raising the cap or the
        weight alone would make crashing cheaper.
        """
        live_min = min(float(self.in_band_bonus_weight) * float(self.hinge_cap_m),
                       float(self.step_penalty_clip))
        if float(self.absorbing_charge_per_step) + 1e-9 < live_min:
            raise ValueError(
                "absorbing_charge_per_step "
                f"({self.absorbing_charge_per_step}) is below the worst attainable "
                f"live step ({live_min:g} = in_band_bonus_weight {self.in_band_bonus_weight} "
                f"x hinge_cap_m {self.hinge_cap_m}, clipped at step_penalty_clip "
                f"{self.step_penalty_clip}), so an early death is CHEAPER than surviving in a degraded "
                  "state and the policy is rewarded for collapsing the network. "
                  "Raise absorbing_charge_per_step to at least that value (and "
                  "keep step_penalty_clip >= it so the live clip stays inert).")

    def _compute_terminate_junction_idx(self) -> np.ndarray | None:
        """Customer junction indices excluding pump/valve I/O infrastructure nodes.

        Those nodes' pressures are solver artifacts, so termination ignores them.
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

    # ---------------- action + customer file IO ----------------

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
        """Build the service-pressure threshold array (flat floor).

        Customer junctions get ``service_pressure_min_m``; non-customer junctions
        (actuator I/O nodes) get ``+inf`` as a sentinel. Runs once junction IDs
        are known; idempotent.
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
