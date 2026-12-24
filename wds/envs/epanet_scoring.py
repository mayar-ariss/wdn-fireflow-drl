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

        cust = pressures[self._customer_idx]
        violation_frac = float((cust < self.service_pressure_min_m).mean())
        above_cap_frac = float((cust > self.service_pressure_max_m).mean())
        # Reported band compliance: the two-sided count fraction (a diagnostic)
        self.band_fraction = max(0.0, 1.0 - violation_frac - above_cap_frac)
        # the demand-weighted band DEFICIT (metres, >= 0): the reward and the
        # evaluation endpoint
        self.band_deficit_m = self._demand_weighted_deficit(pressures)
        self._rc_in_band = -float(self.in_band_bonus_weight) * float(self.band_deficit_m)
        reward = self._rc_in_band

        # not paid: the fire enters through the hinge weights
        self.fire_delivery_ratio = self._fire_delivery_ratio(pressures, self._step)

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

    def _build_info(self, pressures: np.ndarray) -> Dict[str, Any]:
        cust = pressures[self._customer_idx].astype(np.float64)
        floor = self.service_pressure_min_m
        return {
            "junction_pressure_m": pressures,
            # the scored junctions against the service floor; a deficit counts for at most 50 m
            "service_min_pressure_m": float(cust.min()),
            "service_deficit_sum_m": float(np.clip(floor - cust, 0.0, 50.0).sum()),
            "service_violation_count": float((cust < floor).sum()),
            "fire_active": self.fire_active,
            "fire_flow_served_ratio": self.fire_delivery_ratio,
            "fire_injected_total_lps": float(self.fire_injected_total_lps),
            # band-deficit endpoint (present on reset info too, so evaluators that score
            # the reset step read a number rather than a default)
            "band_deficit_m": float(self.band_deficit_m),
            "hinge_cap_m": self.hinge_cap_m,
            "tank_min_level_frac": self.tank_min_level_frac,
            "scenario_id": self._current.scenario_id,
        }

    def _fire_delivery_ratio(self, pressures: np.ndarray, step: int) -> float:
        """Share of this step's fire request that is delivered, 0 to 1 (0 without a fire).

        PDA curtails base and fire demand alike, so the fire delivered is
        EN.DEMAND x fire / (base x pat(t) + fire). Post-curtailment pressure
        cannot measure delivery (it settles near p_req and reads ~1.0), and
        ``actual - base`` goes negative when the base is curtailed.
        """
        fire_by_j = self._fire_request_by_junction(step)
        if not fire_by_j:
            return 0.0

        req_total = float(np.sum([float(v) for v in fire_by_j.values()]))
        idx_map = self._junction_index

        from wntr.epanet.util import EN

        prov_total = 0.0
        for jid, fire_req_lps in fire_by_j.items():
            idx = idx_map.get(str(jid))
            if idx is None or idx >= pressures.shape[0]:
                continue

            node_idx = int(self._junction_node_idx[idx])

            # Actual delivered demand from EPANET (m³/s → L/s)
            actual_demand_lps = self._q_to_si(float(self._tk.ENgetnodevalue(node_idx, int(EN.DEMAND)))) * 1000.0
            # EN.DEMAND includes emitter outflow; a chain leak here is not fire flow
            leak_c = self._leak_coef_si.get(str(jid), 0.0)
            if leak_c:
                actual_demand_lps -= leak_c * float(np.sqrt(max(float(pressures[idx]), 0.0))) * 1000.0

            # Pattern-scaled base demand at this timestep.
            base_raw_lps = float(self._base_demands_m3s[idx]) * 1000.0
            if self._junction_pattern_mults is not None:
                pat_mult = float(self._junction_pattern_mults[idx, self._pattern_column(self._t_sec)])
            else:
                pat_mult = 1.0
            # EPANET's actual base request includes the demand multiplier
            # (fire does not: injection divides it out).
            base_at_time_lps = (base_raw_lps * pat_mult
                                * float(self._demand_multiplier)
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
        return float(np.clip(ratio, 0.0, 1.0))

    def _compute_customer_indices(self) -> np.ndarray:
        idx = self._junction_index
        missing = [j for j in self._customer_ids if j not in idx]
        if missing:     # left out, they would score as in band
            raise ValueError(f"{self._customer_junctions_path} names {len(missing)} junctions that are not in "
                             f"{self.inp_path}: {missing[:5]}")
        return np.asarray([idx[j] for j in self._customer_ids], dtype=int)

    def _step_weights_lps(self) -> np.ndarray | None:
        """Requested demand at THIS step per junction, L/s: base x pattern x multiplier,
        less the share of burned services, + fire request. ``None`` before the model is open."""
        if self._base_demands_m3s is None or not self._junction_ids:
            return None
        base = np.asarray(self._base_demands_m3s, dtype=np.float64) * 1000.0
        if self._junction_pattern_mults is not None:
            base = base * self._junction_pattern_mults[:, self._pattern_column(self._t_sec)]
        base = base * float(self._demand_multiplier) * self._demand_scale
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
        # A missing or malformed file must fail here: an empty list scores a zero reward.
        try:
            ids = [str(x) for x in json.loads(Path(path).read_text(encoding="utf-8"))["junction_ids"]]
            if not ids:
                raise ValueError("it is empty")
            return ids
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"customer_junctions_path {path}: cannot read its 'junction_ids' list ({exc!r})") from exc
