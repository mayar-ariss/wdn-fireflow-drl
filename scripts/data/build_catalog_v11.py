"""Build the v11 MD action catalogs: uniform grids + screen + BFS + dead-head removal.

The grids must be uniform at a step no wider than the rate limit: the mask
(valve_max_delta 2.6) cannot cross a wider inter-level gap, so every level
beyond such a gap is stranded. The screen and the mask compound, so they must be read
together per head: the screen alone misses levels the mask then strands, and a
reachability check alone misses heads the screen already collapsed.

Rules, applied in order:

  1. GRID: every PRV gets a UNIFORM 2.5 m ladder, design +- 20 m, clipped to
     [2, 60] -- every inter-level gap 2.5 <= valve_max_delta 2.6, so all
     levels are mask-adjacent by construction. Pumps keep [0.85..1.0].
  2. EXCLUDED OUTRIGHT: isolators (sentinel/role/known list) AND
     open-by-design valves (design setpoint > 60 m) -- an engagement ladder on
     an open-by-design main can sever the network or be fully mask-stranded,
     so they are treated like isolators.
  3. SCREEN (mandatory, empirical): every (head, level) applied ALONE from
     the design state, one step, no fire; terminate or min service pressure
     < 10 m prunes the level (valid_mask).
  4. BFS JOIN: reachability from the design
     setpoint over SURVIVING levels under the rate limits; a head with no
     reachable non-design level is DEAD and is REMOVED from the catalog
     (test is <=1 REACHABLE level, not <=1 valid level).
  5. Output: data/networks/<net>/specs/multi_discrete_v11/ -- specs/multi_discrete/
     is untouched (configs that use this catalog point here explicitly).

Every stage's numbers land in build_report.json next to the catalog.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import wntr  # noqa: E402
import yaml  # noqa: E402

from wds.envs.catalog import MultiDiscreteActionCatalog  # noqa: E402

# rebuild_md_catalogs.py and screen_catalog_viability.py import these constants
# and helpers, so re-tuning one here also changes the specs/multi_discrete/ catalog and its hash.
PUMP_LEVELS = [0.85, 0.90, 0.95, 1.0]
GRID_STEP_M = 2.5
GRID_SPAN_M = 20.0
SETPOINT_MIN_M = 2.0    # never offer the backflow edge (0 m outlet)
SETPOINT_MAX_M = 60.0   # cap + 5
ISOLATOR_SENTINEL_M = 200.0  # any design setpoint above this is an inert isolator
OPEN_BY_DESIGN_M = 60.0
MIN_SAFE_M = 10.0
VALVE_DELTA = 2.6
PUMP_DELTA = 0.06

# Isolators are identified by role where the spec records one; these are the
# known isolators whose spec entries carry no role field.
KNOWN_ISOLATORS = {
    "morganfield": ["PRV_P-341", "PRV_P-342"],
}

NETWORKS = ("morganfield",)


def design_setpoints(net: str) -> dict[str, float]:
    wn = wntr.network.WaterNetworkModel(str(ROOT / "data/networks" / net / f"{net}.inp"))
    out = {}
    for vn in wn.valve_name_list:
        v = wn.get_link(vn)
        if str(getattr(v, "valve_type", "")).upper() == "PRV":
            out[vn] = float(v.initial_setting)
    return out


def make_grids(net: str) -> tuple[dict[str, list[float]], list[str], dict]:
    design = design_setpoints(net)
    spec_path = ROOT / "data/networks" / net / "actuator_spec.yaml"
    roles: dict[str, str] = {}
    open_at_design: set[str] = set()
    if spec_path.exists():
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        for a in spec.get("actuators", []):
            if isinstance(a, dict):
                roles[str(a.get("id"))] = str(a.get("role", ""))
                if a.get("open_at_design"):
                    open_at_design.add(str(a.get("id")))

    grids: dict[str, list[float]] = {}
    excluded: dict[str, str] = {}
    for vid, d in design.items():
        if d > ISOLATOR_SENTINEL_M or "isolat" in roles.get(vid, "").lower() \
                or vid in KNOWN_ISOLATORS.get(net, []):
            excluded[vid] = f"isolator (design {d:.0f} m)"
            continue
        if d > OPEN_BY_DESIGN_M:
            excluded[vid] = f"open-by-design (design {d:.0f} m); engagement ladders sever the network"
            continue
        n = int(round(GRID_SPAN_M / GRID_STEP_M))
        # an OPEN-at-design valve (roles critical_bridge / fire_risk): its
        # design value is the top of its grid -- every level above it is the same
        # open valve, so only the downward ladder is offered
        ks = range(-n, 1) if vid in open_at_design else range(-n, n + 1)
        grid = sorted({round(min(max(d + k * GRID_STEP_M, SETPOINT_MIN_M), SETPOINT_MAX_M), 3)
                       for k in ks})
        assert any(abs(g - round(d, 3)) < 1e-6 for g in grid), (vid, d, grid)
        grids[vid] = grid
    return grids, list(excluded), {"design": design, "excluded": excluded}


def build_catalog(net: str, grids: dict[str, list[float]], exclude: list[str]) -> MultiDiscreteActionCatalog:
    inp = ROOT / "data/networks" / net / f"{net}.inp"
    return MultiDiscreteActionCatalog.build(
        str(inp), pump_levels=list(PUMP_LEVELS),
        prv_setpoints_by_id=grids, exclude_ids=list(exclude))


def screen(net: str, catalog: MultiDiscreteActionCatalog) -> list[tuple[str, float, float]]:
    """One-step solo probe of every non-hold valid level; returns lethal list."""
    from scripts.common import load_config
    from wds.envs.env import make_env

    cfg = load_config(f"data/networks/{net}/configs/1_mlp_ppo_small_md.yaml")
    env = make_env(cfg, catalog=catalog)
    scenario = {"scenario_id": f"screen_v11_{net}", "seed": 0, "dt_minutes": 5,
                "horizon_steps": 288, "demand": {"type": "none"},
                "controls": {}, "fire": {}}

    def one_step(action):
        env.reset(options={"scenario": scenario})
        _, _, term, _, info = env.step(action)
        return bool(term), float(info.get("service_min_pressure_m", 0.0))

    hold = np.zeros(catalog.n_actuators, dtype=int)
    t, p = one_step(hold)
    assert not t and p >= MIN_SAFE_M, f"{net}: HOLD fails the screen ({t}, {p:.2f})"

    lethal = []
    for k in range(catalog.n_actuators):
        for j in range(1, catalog.max_levels):
            if not catalog.valid_mask[k, j]:
                continue
            a = hold.copy(); a[k] = j
            term, minp = one_step(a)
            if term or minp < MIN_SAFE_M:
                lethal.append((str(catalog.actuator_ids[k]), float(catalog.values[k, j]), minp))
    env.close()
    return lethal


def apply_lethal(catalog: MultiDiscreteActionCatalog, lethal) -> int:
    kill = {(aid, round(val, 6)) for aid, val, _ in lethal}
    n = 0
    for k in range(catalog.n_actuators):
        aid = str(catalog.actuator_ids[k])
        for j in range(1, catalog.max_levels):
            v = float(catalog.values[k, j])
            if catalog.valid_mask[k, j] and (aid, round(v, 6)) in kill:
                catalog.valid_mask[k, j] = False
                n += 1
    return n


def reachability(catalog: MultiDiscreteActionCatalog, design: dict[str, float]):
    """Per-head BFS from the design value over valid levels; returns dead ids + stats."""
    dead, stats = [], {}
    for k in range(catalog.n_actuators):
        aid = str(catalog.actuator_ids[k])
        is_pump = aid.startswith("PU")
        lim = PUMP_DELTA if is_pump else VALVE_DELTA
        start = 1.0 if is_pump else design.get(aid)
        levels = [(j, float(catalog.values[k, j])) for j in range(catalog.max_levels)
                  if catalog.valid_mask[k, j] and not np.isnan(float(catalog.values[k, j]))]
        reach = {j for j, v in levels if abs(v - start) < 1e-6}
        q = deque(reach)
        while q:
            i = q.popleft()
            for j, v in levels:
                if j not in reach and abs(v - float(catalog.values[k, i])) <= lim + 1e-9:
                    reach.add(j); q.append(j)
        n_nondesign = sum(1 for j, v in levels if abs(v - start) >= 1e-6)
        n_reach_nd = sum(1 for j in reach if abs(float(catalog.values[k, j]) - start) >= 1e-6)
        # strand any valid-but-unreachable stragglers (clipping can still create
        # a duplicate-free but gapped edge case near the [2, 60] boundary)
        for j, v in levels:
            if j not in reach:
                catalog.valid_mask[k, j] = False
        stats[aid] = {"valid_nondesign": n_nondesign, "reachable_nondesign": n_reach_nd}
        if n_reach_nd == 0:
            dead.append(aid)
    return dead, stats


def build(net: str) -> dict:
    grids, excluded, meta = make_grids(net)
    catalog = build_catalog(net, grids, excluded)
    lethal = screen(net, catalog)
    n_pruned = apply_lethal(catalog, lethal)
    dead, stats = reachability(catalog, meta["design"])
    if dead:
        # rebuild without the dead heads, re-apply the same screen verdicts
        catalog = build_catalog(net, {k: v for k, v in grids.items() if k not in dead},
                                excluded + [d for d in dead if d in grids])
        apply_lethal(catalog, lethal)
        dead2, stats = reachability(catalog, meta["design"])
        assert not dead2, f"{net}: dead heads after removal pass: {dead2}"

    out_dir = ROOT / "data/networks" / net / "specs" / "multi_discrete_v11"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "action_catalog_md.json").write_text(
        json.dumps(catalog.to_catalog_json(), indent=2, sort_keys=True))

    n_valid = int(catalog.valid_mask[:, 1:].sum())
    report = {
        "network": net, "n_heads": int(catalog.n_actuators),
        "n_valid_nonhold_levels": n_valid,
        "excluded": meta["excluded"],
        "screen_lethal": [(a, v, round(p, 2)) for a, v, p in lethal],
        "dead_heads_removed": dead,
        "reachability": stats,
        "grid": {"step_m": GRID_STEP_M, "span_m": GRID_SPAN_M,
                 "clip": [SETPOINT_MIN_M, SETPOINT_MAX_M]},
        "catalog_hash": catalog.to_catalog_json().get("catalog_hash"),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2))
    print(f"{net}: {catalog.n_actuators} heads, {n_valid} valid non-hold levels, "
          f"{n_pruned} screen-pruned, dead removed: {dead or 'none'}, "
          f"excluded: {list(meta['excluded']) or 'none'}")
    return report


if __name__ == "__main__":
    nets = sys.argv[1:] or NETWORKS
    for net in nets:
        build(net)
    print("V11 CATALOGS OK")
