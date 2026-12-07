"""The fire propagation scenario model.

The model: ONE consumer junction ignites, a circular front expands from it at
``spread_rate_m_per_h``, and every consumer junction the front reaches draws the
SAME ``fire_flow_per_node_lps`` (default 500 US gpm = 31.5451 L/s). The peak is
``n_burning x per-node flow`` -- determined by the spread, not fitted to a
target.

Spread is GEOGRAPHIC, over node coordinates, not over the pipe graph, because
hop count correlates poorly with euclidean distance in these networks.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import numpy as np
import pytest

from scripts.data.generate_scenarios import (
    FIRE_FLOW_500GPM_LPS,
    NetworkProfile,
    _build_scenarios,
)

PER_NODE = FIRE_FLOW_500GPM_LPS


def _grid_network_data(n_side: int = 8, *, spacing_m: float = 100.0) -> Dict[str, Any]:
    """Synthetic network on a regular grid, so geometry is exactly known.

    Coordinates are supplied already in METRES (``_load_network_data`` converts
    from feet; this fixture bypasses WNTR entirely).
    """
    junction_ids = [f"J-{i}" for i in range(n_side * n_side)]
    coordinates = {
        f"J-{r * n_side + c}": (c * spacing_m, r * spacing_m)
        for r in range(n_side)
        for c in range(n_side)
    }
    n = len(junction_ids)
    profile = NetworkProfile(
        n_junctions=n, n_pumps=1, n_tanks=0, n_reservoirs=1,
        total_base_demand=float(n), mean_base_demand=1.0,
        fire_headroom=150.0,
        baseline_demand_at_t0=float(n),
    )
    return {
        "profile": profile,
        "junction_ids": junction_ids,
        "coordinates": coordinates,
        "baseline_demand_lps": float(n),
        "fire_headroom_lps": 150.0,
        # every junction is a consumer on this fixture
        "hydrant_caps": {jid: 45.0 for jid in junction_ids},
    }


BASE_CFG: Dict[str, Any] = {
    "model": "propagation",
    "fire_flow_per_node_lps": PER_NODE,
    "spread_rate_m_per_h": 150.0,
    "max_affected_nodes": 8,
    "tier_distribution": [1.0],
    "tier_overrides": {1: {"n_events_range": [1, 1], "max_affected_nodes": 8}},
    "duration_hours": [6, 6],
    "start_hours": [1, 2],
}


def _build(cfg_over: Dict[str, Any] | None = None, count: int = 40, seed: int = 3):
    cfg = {**BASE_CFG, **(cfg_over or {})}
    specs, _manifest, _events, _lines = _build_scenarios(
        split="test",
        count=count,
        base_seed=seed,
        dt_minutes=5,
        horizon_steps=288,
        network_data=_grid_network_data(),
        fire_config=cfg,
        disable_controls=True,
        log_overrides=False,
        debug=False,
        workers=1,
    )
    return specs


def _events(spec) -> List[Dict[str, Any]]:
    return spec.fire["metadata"]["events"]


def test_single_ignition_point_per_event() -> None:
    """A fire starts at exactly ONE consumer junction."""
    for spec in _build():
        for ev in _events(spec):
            assert ev["ignition_junction"].startswith("J-")
            # the ignition node is always burning
            assert ev["ignition_junction"] in ev["ignition_step_by_j"]


def test_every_burning_node_draws_exactly_the_configured_flow() -> None:
    """500 gpm uniformly, at every burning node -- the defining property."""
    for spec in _build():
        for burst in spec.fire["bursts"]:
            vals = list((burst.get("requested_lps_by_junction") or {}).values())
            assert vals
            assert np.allclose(vals, PER_NODE), f"non-uniform draw: {set(vals)}"


def test_peak_is_n_burning_times_per_node_flow() -> None:
    """No rescale, no target: the peak follows from the physics."""
    for spec in _build():
        meta = spec.fire["metadata"]
        expected = meta["n_burning_junctions"] * PER_NODE
        assert meta["peak_fire_demand_lps"] == pytest.approx(expected, rel=1e-6)


def test_cluster_grows_monotonically_over_time() -> None:
    """The burning set only ever grows while the fire is alive.

    The affected node set must expand step by step, not switch on at once.
    """
    saw_growth = False
    for spec in _build():
        for burst in spec.fire["bursts"]:
            # Step keys are ints in memory and strings after a JSON round
            # trip; normalise so this holds for both.
            per_step = {
                int(k): v for k, v in burst["per_step_requested_lps"].items()
            }
            steps = sorted(per_step)
            counts = [
                sum(1 for v in per_step[s].values() if float(v) > 1e-9)
                for s in steps
            ]
            live = [c for c in counts if c > 0]
            if len(set(live)) > 1:
                saw_growth = True
            # never shrinks before the knockdown tail begins
            peak_at = counts.index(max(counts))
            assert counts[:peak_at + 1] == sorted(counts[:peak_at + 1]), (
                f"burning set shrank before peak: {counts[:peak_at + 1]}"
            )
    assert saw_growth, "no scenario showed a growing cluster"


def test_spread_is_geographic_farther_nodes_ignite_later() -> None:
    """Ignition order must follow euclidean distance from the ignition point."""
    coords = _grid_network_data()["coordinates"]
    for spec in _build():
        for ev in _events(spec):
            ox, oy = coords[ev["ignition_junction"]]
            pairs = [
                (float(np.hypot(coords[j][0] - ox, coords[j][1] - oy)), int(step))
                for j, step in ev["ignition_step_by_j"].items()
            ]
            pairs.sort()
            steps = [s for _, s in pairs]
            assert steps == sorted(steps), (
                f"ignition order not monotone in distance: {pairs}"
            )


def test_spread_rate_controls_how_far_the_fire_gets() -> None:
    """A faster front reaches more nodes in the same time."""
    slow = _build({"spread_rate_m_per_h": 20.0, "max_affected_nodes": 30})
    fast = _build({"spread_rate_m_per_h": 400.0, "max_affected_nodes": 30})
    n_slow = np.mean([s.fire["metadata"]["n_burning_junctions"] for s in slow])
    n_fast = np.mean([s.fire["metadata"]["n_burning_junctions"] for s in fast])
    assert n_fast > n_slow, f"rate had no effect: slow={n_slow}, fast={n_fast}"


def test_max_affected_nodes_is_respected() -> None:
    for cap in (1, 3, 10):
        specs = _build({
            "spread_rate_m_per_h": 5000.0,   # front outruns everything
            "tier_overrides": {1: {"n_events_range": [1, 1], "max_affected_nodes": cap}},
        })
        for spec in specs:
            for ev in _events(spec):
                assert ev["n_burning_junctions"] <= cap


def test_tier_scales_fire_size_not_fire_count() -> None:
    """Severity means a BIGGER fire, not more simultaneous fires."""
    specs = _build({
        "tier_distribution": [0.34, 0.33, 0.33],
        "tier_overrides": {
            1: {"n_events_range": [1, 1], "max_affected_nodes": 2},
            2: {"n_events_range": [1, 1], "max_affected_nodes": 6},
            3: {"n_events_range": [1, 1], "max_affected_nodes": 12},
        },
        "spread_rate_m_per_h": 5000.0,
    }, count=90)
    by_tier: Dict[int, List[int]] = {}
    for spec in specs:
        meta = spec.fire["metadata"]
        assert meta["n_events"] == 1, "a scenario must be a single ignition"
        by_tier.setdefault(meta["tier"], []).append(meta["n_burning_junctions"])
    assert set(by_tier) == {1, 2, 3}
    means = {t: float(np.mean(v)) for t, v in by_tier.items()}
    assert means[1] < means[2] < means[3], means


def test_leakage_is_off() -> None:
    """Leakage is not modelled, so "500 gpm per node" is literally the whole request."""
    for spec in _build():
        for ev in _events(spec):
            assert ev["peak_leakage_demand_lps"] == pytest.approx(0.0)


def test_ignition_point_sampling_is_approximately_uniform() -> None:
    """Catches a grossly biased sampler."""
    specs = _build(count=800, seed=42)
    n_j = len(_grid_network_data()["junction_ids"])
    counts = Counter(
        ev["ignition_junction"] for spec in specs for ev in _events(spec)
    )
    expected = sum(counts.values()) / n_j
    assert max(counts.values()) <= 5 * expected, (
        f"max {max(counts.values())} exceeds 5x expected {expected:.1f}"
    )
    assert len(counts) / n_j >= 0.6, f"only {len(counts)}/{n_j} junctions ever ignited"


def test_determinism_same_seed_same_scenarios() -> None:
    a = _build(count=15, seed=99)
    b = _build(count=15, seed=99)
    assert [s.fire["metadata"]["events"][0]["ignition_junction"] for s in a] == \
           [s.fire["metadata"]["events"][0]["ignition_junction"] for s in b]
    assert [s.fire["metadata"]["peak_fire_demand_lps"] for s in a] == \
           [s.fire["metadata"]["peak_fire_demand_lps"] for s in b]


def test_no_target_fitting_metadata_remains() -> None:
    """There is no tier x headroom rescale; its metadata must not appear."""
    spec = _build(count=1)[0]
    meta = spec.fire["metadata"]
    for dead in (
        "target_fire_ratio",
        "target_peak_fire_flow_lps",
        "growth_triggered_by_hydrant_capacity",
        "hydrant_caps_binding_count",
    ):
        assert dead not in meta, f"{dead} is target-fitting metadata"
    assert meta["fire_model"] == "propagation"
    assert meta["scaling_method"] == "propagation"
