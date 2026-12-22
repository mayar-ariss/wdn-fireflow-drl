"""Build the MD action catalogs: uniform grids + screen + BFS + dead-head removal.

  1. Grid: each PRV gets a uniform 2.5 m ladder, design +- 20 m, clipped to
     [2, 60]. The step must not exceed valve_max_delta (2.6), or the mask
     strands every level past the gap. Pumps keep [0.85..1.0].
  2. Excluded: isolators and open-by-design valves (design > 60 m); a ladder
     on an open main can sever the network.
  3. Screen: each (head, level) alone from design, one step, no fire;
     an early end or min service pressure < 10 m prunes the level.
  4. BFS: a head with no reachable non-design level over the surviving
     levels is removed.

The model, step length and horizon are the config's. Writes the catalog where the config reads
it (``action_space.catalog_path``, or the network's specs/multi_discrete/) and build_report.json beside it.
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

from scripts.common import load_config  # noqa: E402
from wds.envs.catalog import ACTUATOR_TYPE_PUMP, MultiDiscreteActionCatalog  # noqa: E402
from wds.envs.env import catalog_path_from_config  # noqa: E402
from wds.paths import network_name_from_config  # noqa: E402

PUMP_LEVELS = [0.85, 0.90, 0.95, 1.0]
GRID_STEP_M = 2.5
GRID_SPAN_M = 20.0
SETPOINT_MIN_M = 2.0    # never offer the backflow edge (0 m outlet)
SETPOINT_MAX_M = 60.0   # cap + 5
ISOLATOR_SENTINEL_M = 200.0  # any design setpoint above this is an inert isolator
OPEN_BY_DESIGN_M = 60.0
MIN_SAFE_M = 10.0


def design_setpoints(inp: Path) -> dict[str, float]:
    wn = wntr.network.WaterNetworkModel(str(inp))
    out = {}
    for vn in wn.valve_name_list:
        v = wn.get_link(vn)
        if str(getattr(v, "valve_type", "")).upper() == "PRV":
            out[vn] = float(v.initial_setting)
    return out


def make_grids(inp: Path) -> tuple[dict[str, list[float]], list[str], dict]:
    design = design_setpoints(inp)
    spec_path = inp.with_name("actuator_spec.yaml")
    roles: dict[str, str] = {}
    if spec_path.exists():
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        for a in spec.get("actuators", []):
            if isinstance(a, dict):
                roles[str(a.get("id"))] = str(a.get("role", ""))

    grids: dict[str, list[float]] = {}
    excluded: dict[str, str] = {}
    for vid, d in design.items():
        if d > ISOLATOR_SENTINEL_M or "isolat" in roles.get(vid, "").lower():
            excluded[vid] = f"isolator (design {d:.0f} m)"
            continue
        if d > OPEN_BY_DESIGN_M:
            excluded[vid] = f"open-by-design (design {d:.0f} m); engagement ladders sever the network"
            continue
        n = int(round(GRID_SPAN_M / GRID_STEP_M))
        grid = sorted({round(min(max(d + k * GRID_STEP_M, SETPOINT_MIN_M), SETPOINT_MAX_M), 3)
                       for k in range(-n, n + 1)})
        assert any(abs(g - round(d, 3)) < 1e-6 for g in grid), (vid, d, grid)
        grids[vid] = grid
    return grids, list(excluded), {"design": design, "excluded": excluded}


def build_catalog(inp: Path, grids: dict[str, list[float]], exclude: list[str]) -> MultiDiscreteActionCatalog:
    return MultiDiscreteActionCatalog.build(
        str(inp), pump_levels=list(PUMP_LEVELS),
        prv_setpoints_by_id=grids, exclude_ids=list(exclude))


def screen(net: str, catalog: MultiDiscreteActionCatalog, cfg: dict) -> list[tuple[str, float, float]]:
    """One-step solo probe of every non-hold valid level; returns lethal list."""
    from wds.envs.env import make_env

    env = make_env(cfg, catalog=catalog)
    scenario = {"scenario_id": f"screen_{net}", "seed": 0, "dt_minutes": cfg["env"]["dt_minutes"],
                "horizon_steps": cfg["env"]["horizon_steps"], "demand": {"type": "none"},
                "controls": {}, "fire": {}}

    def one_step(action):
        env.reset(options={"scenario": scenario})
        _, _, term, trunc, info = env.step(action)     # truncated here = the solver failed
        return bool(term or trunc), float(info.get("service_min_pressure_m", 0.0))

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


def reachability(catalog: MultiDiscreteActionCatalog, design: dict[str, float], limits: dict):
    """Per-head BFS from the design value over valid levels; returns dead ids + stats."""
    dead, stats = [], {}
    for k in range(catalog.n_actuators):
        aid = str(catalog.actuator_ids[k])
        is_pump = catalog.actuator_types[k] == ACTUATOR_TYPE_PUMP
        lim = limits["pump_max_delta"] if is_pump else limits["valve_max_delta"]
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
        # clipping near [2, 60] can still leave a gap; strand unreachable levels
        for j, v in levels:
            if j not in reach:
                catalog.valid_mask[k, j] = False
        stats[aid] = {"valid_nondesign": n_nondesign, "reachable_nondesign": n_reach_nd}
        if n_reach_nd == 0:
            dead.append(aid)
    return dead, stats


def build(config: str) -> dict:
    # the MD mask's per-step deltas, so every grid level stays reachable from design
    cfg = load_config(config)
    net = network_name_from_config(cfg)
    limits = cfg["masking"]["rate_limits"]
    assert GRID_STEP_M <= limits["valve_max_delta"], (GRID_STEP_M, limits["valve_max_delta"])
    inp = ROOT / cfg["env"]["inp_path"]
    grids, excluded, meta = make_grids(inp)
    catalog = build_catalog(inp, grids, excluded)
    lethal = screen(net, catalog, cfg)
    n_pruned = apply_lethal(catalog, lethal)
    dead, stats = reachability(catalog, meta["design"], limits)
    if dead:
        # rebuild without the dead heads, re-apply the same screen verdicts
        catalog = build_catalog(inp, {k: v for k, v in grids.items() if k not in dead},
                                excluded + [d for d in dead if d in grids])
        apply_lethal(catalog, lethal)
        dead2, stats = reachability(catalog, meta["design"], limits)
        assert not dead2, f"{net}: dead heads after removal pass: {dead2}"

    out = catalog_path_from_config(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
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
    out.with_name("build_report.json").write_text(json.dumps(report, indent=2))
    print(f"{net}: {catalog.n_actuators} heads, {n_valid} valid non-hold levels, "
          f"{n_pruned} screen-pruned, dead removed: {dead or 'none'}, "
          f"excluded: {list(meta['excluded']) or 'none'}")
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: build_catalog.py <training config> [<training config> ...]")
    for config in sys.argv[1:]:
        build(config)
    print("CATALOGS OK")
