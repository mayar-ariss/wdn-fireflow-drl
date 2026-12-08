"""Compute and cache the series the corpus figure's hydraulics row draws.

``figures/fig3/make_fig3.py`` reads this cache, so that figure never runs EPANET.
One block per network (``morganfield``):

  col_a  WHERE THE SHIPPED ACTUATORS SIT — the midpoint of each pump's and PRV's
         host edge, in the model's own EPSG:3089 coordinates (US survey feet;
         reproject with ``figures.common.to_web_mercator``), with their link ids.
  col_c  ONE EVAL FIRE ON THE SHIPPED DESIGN, actuators held at their design
         setpoints (no agent). The scenario is the tier-3 scenario that
         ``make_fig3.select_row`` picks from the eval corpus in its default
         (shared-ignition) mode, so the hydraulics row shows the fire drawn in the
         tier-3 panel beside it. If that selection raises, the scenario is the eval
         record with the largest peak fire request, ties to the lowest
         ``scenario_id``. The fire injection path of ``figures/fig2/make_fig2.py``
         is imported, not re-implemented: it divides the injected flow by the
         demand pattern AND the model's DEMAND MULTIPLIER, so EPANET applies the
         scenario's absolute fire flow, and it takes the service band and the PDA
         law from the network's ``configs/env.yaml``.

Outputs (both rewritten atomically):

  figures/fig_panel/fig1_data.npz    every array, keys ``<network>/<col>/<name>``
  figures/fig_panel/fig1_data.json   every scalar, id and string, plus ``array_schema``
                              (shape / dtype / units / description per npz key)

Usage:
    python figures/fig_panel/compute_panel_data.py            # recompute if stale
    python figures/fig_panel/compute_panel_data.py --refresh  # always recompute

Run it with the ``wdsrl`` conda python and ``PYTHONIOENCODING=utf-8 PYTHONUTF8=1``.
"""
from __future__ import annotations

# --- repo-root bootstrap -------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
# -------------------------------------------------------------------------

import argparse
import importlib.util
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = _REPO_ROOT
OUT_DIR = ROOT / "figures" / "fig_panel"
NPZ_PATH = OUT_DIR / "fig1_data.npz"
JSON_PATH = OUT_DIR / "fig1_data.json"

from scripts.common import NETWORKS as _NETWORKS  # noqa: E402
NETWORKS = sorted(_NETWORKS)     # morganfield only


# =========================================================================
# small helpers
# =========================================================================

class Store:
    """Array bag that records a schema entry for every array it holds."""

    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self.schema: dict[str, dict] = {}

    def put(self, key: str, arr, units: str, desc: str, dtype="float64") -> np.ndarray:
        a = np.asarray(arr)
        if dtype is not None:
            a = a.astype(dtype)
        self.arrays[key] = a
        self.schema[key] = dict(shape=list(a.shape), dtype=str(a.dtype),
                                units=units, description=desc)
        return a


def _jsonify(o):
    if isinstance(o, dict):
        return {str(k): _jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonify(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonify(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def _load_fig2():
    """Import ``figures/fig2/make_fig2.py`` by path (that dir has no __init__)."""
    path = ROOT / "figures" / "fig2" / "make_fig2.py"
    spec = importlib.util.spec_from_file_location("_panel_make_fig2", path)
    mod = importlib.util.module_from_spec(spec)
    _sys.modules["_panel_make_fig2"] = mod
    spec.loader.exec_module(mod)
    return mod


# =========================================================================
# staleness
# =========================================================================

def input_paths() -> list[Path]:
    """Every file whose change should invalidate the cache."""
    paths = [Path(__file__).resolve(),
             ROOT / "figures" / "fig2" / "make_fig2.py",
             ROOT / "figures" / "fig3" / "make_fig3.py",   # col_c's scenario pick
             ROOT / "scripts" / "eps.py"]
    for net in NETWORKS:
        nd = ROOT / "data" / "networks" / net
        paths += [nd / f"{net}.inp", nd / "actuator_spec.yaml",
                  nd / "configs" / "env.yaml",
                  nd / "scenarios" / "eval" / "scenarios.jsonl",
                  ROOT / "data" / "inp" / f"{net}.inp"]
    return [p for p in paths if p.is_file()]


def is_fresh() -> bool:
    if not (NPZ_PATH.is_file() and JSON_PATH.is_file()):
        return False
    out_m = min(NPZ_PATH.stat().st_mtime, JSON_PATH.stat().st_mtime)
    newest = max((p.stat().st_mtime for p in input_paths()), default=0.0)
    return out_m >= newest


# =========================================================================
# col_a — where the shipped actuators sit
# =========================================================================

def col_a(net: str, store: Store) -> dict:
    import wntr
    import yaml

    K = f"{net}/col_a"
    inp = ROOT / "data" / "networks" / net / f"{net}.inp"
    wn = wntr.network.WaterNetworkModel(str(inp))

    coords = {n: np.asarray(wn.get_node(n).coordinates, dtype=float)
              for n in wn.node_name_list}

    spec = yaml.safe_load((ROOT / "data" / "networks" / net /
                           "actuator_spec.yaml").read_text(encoding="utf-8"))
    acts = spec["actuators"]

    def link_mid(link_name):
        lk = wn.get_link(link_name)
        a, b = coords[lk.start_node_name], coords[lk.end_node_name]
        return 0.5 * (np.asarray(a, float) + np.asarray(b, float))

    # HOST-EDGE MIDPOINT: a device is plotted at the middle of its respective
    # edge. The installer splits a host pipe into
    # <host>_A, the 0.2-7 m device link between its MA_/MB_ flanges, and
    # <host>_B, so the device link's own midpoint is the SPLIT POINT along the
    # pipe (the riser PRVs sit at 95 %), not the pipe's middle. Resolve the host
    # from the device id (PU_P-151 -> P-151, PRV_P-127_B -> P-127) against the
    # published WDSRD model, whose pipes are the unsplit edges, and take the
    # midpoint of that edge's original endpoints. Every such endpoint still
    # exists in the shipped model, so the coordinate table is the same one.
    raw_wn = wntr.network.WaterNetworkModel(
        str(ROOT / "data" / "inp" / f"{net}.inp"))

    def host_mid(link_name):
        host = link_name.split("_", 1)[1] if "_" in link_name else link_name
        cands = [host]
        while "_" in cands[-1]:
            cands.append(cands[-1].rsplit("_", 1)[0])
        for h in cands:
            if h in raw_wn.pipe_name_list:
                lk = raw_wn.get_link(h)
                a, b = coords.get(lk.start_node_name), coords.get(lk.end_node_name)
                if a is not None and b is not None:
                    return 0.5 * (np.asarray(a, float) + np.asarray(b, float))
        print(f"    WARNING {net}/{link_name}: host pipe not in the published model, "
              "falling back to the device link's own midpoint")
        return link_mid(link_name)

    pump_xy, pump_ids = [], []
    prv_xy, prv_ids = [], []
    iso_xy, iso_ids = [], []
    missing = []
    for a in acts:
        aid = str(a["id"])
        if aid not in wn.link_name_list:
            missing.append(aid)
            continue
        mid = host_mid(aid)
        if a["type"] == "pump":
            pump_xy.append(mid)
            pump_ids.append(aid)
        else:
            role = str(a.get("role", "")).lower()
            setting = a.get("setpoint_m", a.get("initial_setting_m"))
            if setting is None:
                setting = wn.get_link(aid).initial_setting
            setting = float(setting)
            if ("isolat" in role) or (setting > 200.0):
                iso_xy.append(mid)
                iso_ids.append(aid)
            else:
                prv_xy.append(mid)
                prv_ids.append(aid)
    if missing:
        print(f"    WARNING {net}: actuator id(s) absent from the .inp: {missing}")

    def _arr(rows):
        return np.asarray(rows, dtype=float).reshape(-1, 2) if rows else np.zeros((0, 2))

    store.put(f"{K}/pump_xy", _arr(pump_xy), "EPSG:3089 US survey feet",
              "midpoint of each PUMP's HOST EDGE (the unsplit published-model pipe)")
    store.put(f"{K}/prv_xy", _arr(prv_xy), "EPSG:3089 US survey feet",
              "midpoint of each ZONE PRV's host edge (isolating PRVs excluded)")
    store.put(f"{K}/isolator_xy", _arr(iso_xy), "EPSG:3089 US survey feet",
              "midpoint of each ISOLATING PRV's host edge (role contains 'isolat' or "
              "setpoint > 200 m)")
    store.put(f"{K}/pump_ids", np.asarray(pump_ids, dtype="U"), "id",
              "pump link names, row-aligned with pump_xy", dtype=None)
    store.put(f"{K}/prv_ids", np.asarray(prv_ids, dtype="U"), "id",
              "zone-PRV link names, row-aligned with prv_xy", dtype=None)
    store.put(f"{K}/isolator_ids", np.asarray(iso_ids, dtype="U"), "id",
              "isolating-PRV link names, row-aligned with isolator_xy", dtype=None)

    return dict(n_pumps=len(pump_ids), n_prvs=len(prv_ids), n_isolators=len(iso_ids))


# =========================================================================
# col_c — one eval fire on the shipped design, actuators held fixed
# =========================================================================

def col_c(net: str, store: Store, f2) -> dict:
    from scripts.eps import BAND_TOL_M, real_junctions

    K = f"{net}/col_c"
    floor, cap = float(f2.FLOOR_M), float(f2.CAP_M)
    STEPS = int(f2.STEPS)

    # THE SCENARIO MUST BE THE ONE THE CORPUS FIGURE DRAWS. A reader takes the
    # hydraulics row to be the consequence of the tier-3 fire beside it, so it
    # has to BE that fire. The selection is imported rather than reimplemented,
    # so the two cannot drift.
    want_id = None
    try:
        from figures.fig3.make_fig3 import load_corpus, select_row, load_network
        _wn, _W, _M, _js, _aw = load_network(net)
        _ign, _trio = select_row(load_corpus(net, "eval"), _M, _js)
        want_id = str(_trio[max(_trio)].scenario_id)
        print(f"  col_c follows the corpus figure's tier-{max(_trio)} pick: {want_id}")
    except Exception as _e:                      # fall back to the largest peak
        print(f"  col_c could not read the corpus figure's pick ({_e}); "
              f"falling back to the largest peak")

    # Largest peak fire request; ties broken on the LOWEST scenario_id.
    best, best_peak, best_id = None, -1.0, None
    with open(ROOT / "data" / "networks" / net / "scenarios" / "eval" /
              "scenarios.jsonl", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            b = (r.get("fire", {}).get("bursts") or [{}])[0]
            ps = b.get("per_step_requested_lps") or {}
            peak = max((sum(v.values()) for v in ps.values()), default=0.0)
            sid = str(r.get("scenario_id", ""))
            if want_id is not None:
                if sid == want_id:
                    best, best_peak, best_id = r, peak, sid
                continue
            if peak > best_peak + 1e-9 or (abs(peak - best_peak) <= 1e-9
                                           and best_id is not None and sid < best_id):
                best, best_peak, best_id = r, peak, sid
    if best is None:
        raise SystemExit(f"col_c: scenario {want_id!r} not in {net}'s eval corpus")
    scn = best

    req, total_req, _ignition = f2.fire_series(scn)
    wn, res, mult = f2.simulate(net, req)            # verbatim fig2 injection path
    delivered = f2.delivered_series(wn, res, req, mult)

    rj = real_junctions(wn)
    coords = {n: np.asarray(wn.get_node(n).coordinates, dtype=float)
              for n in wn.node_name_list}
    P = res.node["pressure"][rj].values[:STEPS]
    t_h = np.arange(STEPS) * f2.DT_SECONDS / 3600.0

    store.put(f"{K}/t_hours", t_h, "h", "hour of day at each of the 288 steps")
    store.put(f"{K}/fire_requested_lps", total_req[:STEPS], "L/s",
              "total fire flow REQUESTED by the scenario at each step")
    store.put(f"{K}/fire_delivered_lps", delivered[:STEPS], "L/s",
              "total fire flow DELIVERED — proportional PDA attribution, capped "
              "at the per-junction request (make_fig2.delivered_series)")
    store.put(f"{K}/p_min", P.min(axis=1), "m",
              "per-step MINIMUM pressure over scored J-* under the fire")
    store.put(f"{K}/p_p50", np.median(P, axis=1), "m",
              "per-step MEDIAN pressure over scored J-* under the fire")

    # A PRESSURE SNAPSHOT AT THE WORST STEP, so the corpus figure can draw the
    # map of where the design fails without running hydraulics of its own.
    # The request is flat across its maximum for many steps, so an argmax of the
    # request lands on the FIRST of them and can return a mild moment inside the
    # plateau; the snapshot is taken where the minimum pressure is lowest.
    _pk = int(np.argmin(P.min(axis=1)))
    _jxy = np.asarray([coords[j] for j in rj], dtype=float)
    store.put(f"{K}/j_xy", _jxy, "ft",
              "EPSG:3089 coordinates of the scored J-* junctions, row-aligned "
              "with j_pressure_at_worst")
    store.put(f"{K}/j_pressure_at_worst", P[_pk], "m",
              "pressure at every scored J-* at the worst step of the fire")

    # burning junctions, ordered by the step at which they first draw
    rows = []
    for jid, series in req.items():
        s = np.asarray(series, dtype=float)
        if s.max() <= 0 or jid not in coords:
            continue
        rows.append((int(np.argmax(s > 0)), str(jid)))
    rows.sort()
    burn_ids = [j for _, j in rows]
    burn_xy = (np.asarray([coords[j] for j in burn_ids], dtype=float)
               if burn_ids else np.zeros((0, 2)))
    arrival = np.asarray([f * f2.DT_SECONDS / 3600.0 for f, _ in rows], dtype=float)
    store.put(f"{K}/burning_xy", burn_xy, "EPSG:3089 US survey feet",
              "coordinates of the burning junctions, ordered by fire-front arrival")
    store.put(f"{K}/burning_arrival_h", arrival, "h",
              "hour at which each burning junction first draws fire flow")

    active = np.where(total_req[:STEPS] > 0)[0]
    meta = (scn["fire"].get("metadata") or {})
    return dict(
        scenario_id=str(scn.get("scenario_id")),
        tier=int(meta.get("tier", 0)),
        n_burning=int(len(burn_ids)),
        peak_fire_lps=float(total_req.max()),
        floor_m=floor, cap_m=cap,
        pct_nodesteps_below_floor_while_burning=(
            100.0 * float((P[active] < floor - BAND_TOL_M).mean())
            if active.size else 0.0),
        pct_fire_volume_delivered=100.0 * float(
            delivered.sum() / max(total_req.sum(), 1e-9)),
    )


# =========================================================================
# driver
# =========================================================================

def compute() -> tuple[Store, dict]:
    store = Store()
    meta: dict = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "networks": list(NETWORKS),
        "npz_path": str(NPZ_PATH.relative_to(ROOT)).replace("\\", "/"),
        "notes": {
            "coordinates": "All *_xy arrays are in the model's own "
                           "EPSG:3089 (Kentucky Single Zone, US survey feet). "
                           "Reproject with figures.common.to_web_mercator.",
            "scored_nodes": "Every pressure statistic is over real J-* service "
                            "junctions only (scripts.eps.real_junctions); every "
                            "other junction is an assembly flange or an installer "
                            "split node (MA_/MB_).",
            "col_c": "PDA and the service band from configs/env.yaml "
                     "(make_fig2.PDA, FLOOR_M, CAP_M); fire injected at the "
                     "scenario's ABSOLUTE L/s through make_fig2.simulate, which "
                     "divides the pattern by the DEMAND MULTIPLIER. 288 steps.",
        },
    }
    f2 = _load_fig2()

    for net in NETWORKS:
        print(f"  {net}")
        print("    col_a: shipped actuator positions")
        a = col_a(net, store)
        print("    col_c: the corpus figure's tier-3 eval fire")
        c = col_c(net, store, f2)
        print(f"           {c['scenario_id']} tier {c['tier']}, "
              f"{c['n_burning']} burning, peak {c['peak_fire_lps']:.1f} L/s")
        meta[net] = {"col_a": a, "col_c": c}

    meta["array_schema"] = store.schema
    return store, meta


def write(store: Store, meta: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # np.savez_compressed APPENDS ".npz" unless the name already ends in it, so
    # the temp name keeps that suffix or the replace misses the file.
    tmp_npz = NPZ_PATH.with_name(NPZ_PATH.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **store.arrays)
    os.replace(tmp_npz, NPZ_PATH)
    tmp_json = JSON_PATH.with_name(JSON_PATH.stem + ".tmp.json")
    tmp_json.write_text(json.dumps(_jsonify(meta), indent=1), encoding="utf-8")
    os.replace(tmp_json, JSON_PATH)


def summarise(meta: dict, store: Store) -> None:
    line = "=" * 92
    print()
    print(line)
    print(f"{'network':<14}{'pumps':>6}{'PRVs':>6}{'iso':>5}{'scenario':>12}"
          f"{'tier':>5}{'burn':>6}{'peak L/s':>10}{'% vol served':>14}"
          f"{'% <floor burning':>18}")
    print("-" * 92)
    for net in NETWORKS:
        a, c = meta[net]["col_a"], meta[net]["col_c"]
        print(f"{net:<14}{a['n_pumps']:>6}{a['n_prvs']:>6}{a['n_isolators']:>5}"
              f"{c['scenario_id']:>12}{c['tier']:>5}{c['n_burning']:>6}"
              f"{c['peak_fire_lps']:>10.1f}"
              f"{c['pct_fire_volume_delivered']:>14.1f}"
              f"{c['pct_nodesteps_below_floor_while_burning']:>18.2f}")
    print(line)
    n_el = sum(int(a.size) for a in store.arrays.values())
    print("%d arrays (%s elements) -> %s (%.0f KiB)"
          % (len(store.arrays), f"{n_el:,}", NPZ_PATH.relative_to(ROOT),
             NPZ_PATH.stat().st_size / 1024))
    print("scalars / ids / array_schema -> %s (%.0f KiB)"
          % (JSON_PATH.relative_to(ROOT), JSON_PATH.stat().st_size / 1024))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true",
                    help="recompute even if the cache is newer than every input")
    args = ap.parse_args()

    if not args.refresh and is_fresh():
        print("%s is newer than every input — nothing to do (use --refresh to force)."
              % NPZ_PATH.relative_to(ROOT))
        return 0

    print("computing panel data")
    store, meta = compute()
    write(store, meta)
    summarise(meta, store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
