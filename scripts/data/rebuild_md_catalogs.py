"""Rebuild the multi-discrete action catalogs around the SHIPPED designs.

Grid rules:

  1. PUMPS: [0.85, 0.9, 0.95, 1.0] -- low speeds are lethal and the grid needs
     resolution in the viable window; pump moves are limited by masking
     pump_max_delta ~0.06.
  2. PRVs: the design setpoint EXACTLY, +-2.5, +-5, +-10 m, and +20 m (opening
     headroom), clipped to [2, 60] m -- a lattice that omits the design
     setpoint makes the verified operating point unreachable after any move.
  3. ISOLATORS: excluded from the action space (sentinel setpoints ~500 m; any
     grid action is a drastic irreversible engagement).

Design setpoints are read from the shipped .inp via WNTR (initial_setting, SI).
The existing catalog is backed up next to the rewritten one as *.pre_v8grid.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from scripts.data.build_catalog_v11 import (  # noqa: E402
    ISOLATOR_SENTINEL_M,
    KNOWN_ISOLATORS,
    NETWORKS,
    OPEN_BY_DESIGN_M,
    SETPOINT_MAX_M,
    SETPOINT_MIN_M,
    build_catalog,
    design_setpoints,
)
from wds.envs.catalog import ACTUATOR_TYPE_PRV, ACTUATOR_TYPE_PUMP  # noqa: E402

GRID_OFFSETS = [-10.0, -5.0, -2.5, 0.0, 2.5, 5.0, 10.0, 20.0]
# OPEN_BY_DESIGN_M: a design setpoint above it = valve left open by the design;
# grid = {design (exact, returnable)} + engagement levels, so engaging is reversible
ENGAGE_LEVELS = [30.0, 40.0, 50.0, 60.0]


def rebuild(net: str) -> None:
    out_dir = ROOT / "data" / "networks" / net / "specs" / "multi_discrete"

    spec_path = ROOT / "data" / "networks" / net / "actuator_spec.yaml"
    roles: dict[str, str] = {}
    if spec_path.exists():
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        for a in spec.get("actuators", []):
            if isinstance(a, dict):
                roles[str(a.get("id"))] = str(a.get("role", ""))

    grids: dict[str, list[float]] = {}
    exclude: list[str] = []
    for vid, d in design_setpoints(net).items():  # WNTR stores SI (metres for PRV)
        if (d > ISOLATOR_SENTINEL_M
                or "isolat" in roles.get(vid, "").lower()
                or vid in KNOWN_ISOLATORS.get(net, [])):
            exclude.append(vid)
            continue
        if d > OPEN_BY_DESIGN_M:
            # open-by-design zone valve: the design point itself (exact, so
            # disengaging is always reachable) plus a reversible engagement
            # ladder inside the band's working range
            grid = sorted(set(ENGAGE_LEVELS) | {round(d, 3)})
        else:
            grid = sorted({round(min(max(d + o, SETPOINT_MIN_M), SETPOINT_MAX_M), 3)
                           for o in GRID_OFFSETS})
        assert any(abs(g - round(d, 3)) < 1e-6 for g in grid), (vid, d, grid)
        grids[vid] = grid

    catalog = build_catalog(net, grids, exclude)

    path = out_dir / "action_catalog_md.json"
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".pre_v8grid"))
    path.write_text(json.dumps(catalog.to_catalog_json(), indent=2, sort_keys=True))

    print(f"{net}: {catalog.n_actuators} heads "
          f"({int((catalog.actuator_types == ACTUATOR_TYPE_PUMP).sum())} pump / "
          f"{int((catalog.actuator_types == ACTUATOR_TYPE_PRV).sum())} prv), "
          f"excluded isolators: {exclude or 'none'}")
    for vid, g in list(grids.items())[:3]:
        print(f"  {vid}: {g}")


if __name__ == "__main__":
    for net in NETWORKS:
        rebuild(net)
    print("OK")
