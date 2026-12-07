"""Build the BARE SKELETON networks with their synthetic demand baked in.

For each shipped network this takes the published WDSRD ``.inp`` in ``data/inp/``
and writes ``data/inp/<name>_bare.inp`` -- the model stripped of every
pre-existing actuator, carrying the salhab_tunable demand. That file is what the
whole downstream pipeline reads (``figures/fig1``,
``figures/fig_panel/compute_panel_data.py``). ``--keep-actuators`` writes the published
model unmodified as ``<name>_demand.inp``, for comparison only.

The strip is ``netprep.passive_model`` (the salhab_tunable "actuator-free initial
state") and it runs in BOTH halves of this script, which is the point -- the array
``Network`` that DEFINES the demand realization is built on the reduced node set,
and so is the written model, so the demand maps on with nothing to reconcile. Every
pump and valve goes regardless of status: a collocated flange pair is CONTRACTED to
one junction, a genuinely separated one is BRIDGED as open pipe, so no junction
that carried demand is ever deleted and the system total is conserved. Controls go.
TANKS STAY, as tanks (``keep_tanks=True``) -- a tank is not an actuator, and
freezing it to fixed head makes it an infinite source that never draws down.

The transform must keep node coordinates, leave no dangling [ENERGY] pattern
reference, supply a default demand pattern and keep the storage tanks; each is
pinned by a regression test in ``tests/test_netprep.py``. Opening the isolation
valves is deliberate: the shipped actuated model carries its own isolators.

  1. **Reallocate** -- ``netprep.reallocate_demand_by_length``: spread the system
     demand over EVERY junction by connected pipe length, conserving the total
     (the corpus ``demand.allocate_all_junctions: true`` setting).
  2. **Generate** -- ``netprep.generate_demand``: the salhab_tunable synthetic
     per-node 5-min diurnal series (288 steps x 24 h, seed 0), keyed to the
     network's salhab_tunable id so the realization reproduces that corpus
     bit-for-bit.
  3. **Bake** -- ``netprep.write_epanet(write_base=True)``: per-junction
     ``d_<node>`` patterns (daily mean 1) AND the reallocated base demands, with
     the source model's patterns dropped and the EPS timesteps set to 5 min.

Baking into the ``.inp`` is deliberate: the RL environment reads its nominal
demand entirely from ``[JUNCTIONS]`` base demands x ``[PATTERNS]``, so the
``.inp`` is the single injection point and no env change is needed.

Every write is verified by reloading the file through WNTR and checking that
``base x pattern`` reproduces the generated series at every node and step.

Usage:
    python scripts/data/build_network_demand.py                    # all networks
    python scripts/data/build_network_demand.py morganfield        # one network
    python scripts/data/build_network_demand.py --keep-actuators   # unstripped
    python scripts/data/build_network_demand.py --seed 1 --out-suffix _bare_s1

Exit codes: 0 all networks written and verified; 1 a verification failed.
"""
from __future__ import annotations

# --- repo-root bootstrap -------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# -------------------------------------------------------------------------

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import netprep
from scripts import ROOT

# The corpus demand convention, identical across every salhab_tunable
# config_ky*.yaml: 288 steps of 5 min over 24 h, seed 0, all junctions loaded.
DT_SECONDS = 300.0
DURATION_HOURS = 24.0
DEMAND_SEED = 0
CATEGORY_SEED = 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_one(name: str, *, seed: int, category_seed: int, out_suffix: str,
              strip: bool = True, category_map: dict | None = None) -> dict:
    """Clean one network, bake its synthetic demand, verify, return provenance."""
    meta = netprep.NETWORKS[name]
    tid = netprep.tunable_id(name)
    raw = netprep.inp_path(name)
    out = ROOT / "data" / "inp" / f"{name}{out_suffix}.inp"

    print(f"\n=== {name}  ({meta['town']}, {meta['county']} Co.; "
          f"{meta['wdsrd']} / {tid}) ===")
    print(f"  raw: {raw.relative_to(ROOT)}  sha256 {_sha256(raw)[:16]}")

    # 1-2. array model + pipe-length reallocation. The Network is named by the
    # salhab_tunable id: the demand realization is keyed to that string.
    # The array Network is built on the salhab_tunable reduced node set --
    # that is what the demand realization is keyed to. It never reaches the .inp.
    net = netprep.load(name)
    assert net.name == tid, (net.name, tid)
    raw_nodes = int((np.asarray(net.base_demand) > 0).sum())
    raw_total = float(np.asarray(net.base_demand).sum())
    net = netprep.reallocate_demand_by_length(net)
    new_nodes = int((np.asarray(net.base_demand) > 0).sum())
    new_total = float(np.asarray(net.base_demand).sum())
    print(f"  demand node set: {net.n_nodes} nodes, {net.n_edges} edges "
          f"(salhab_tunable reduced set; the written model keeps all raw nodes)")
    print(f"  reallocation: {raw_nodes} -> {new_nodes} demand nodes; "
          f"total {raw_total*1000:.4f} -> {new_total*1000:.4f} L/s")
    if not np.isclose(raw_total, new_total, rtol=1e-12, atol=0.0):
        raise ValueError(f"{name}: reallocation did not conserve total demand")

    # 3. synthetic demand
    cats = netprep.assign_categories(net, seed=category_seed)
    if category_map is not None:
        # CAPACITY-BASED CLASSIFICATION: categories come
        # from theoretical fire-flow capacity (<1500 gpm residential,
        # 1500-3000 commercial, >3000 industrial; data/fireflow/theory_*),
        # not the seeded Dirichlet draw. Nodes absent from the map (assembly
        # flanges and split pseudo-nodes) default to residential. The 80 %
        # residential floor does not apply on this assignment path. Category
        # sets SHAPE ONLY -- preserve_daily_mean keeps magnitudes.
        cats = {k: category_map.get(k, "residential") for k in cats}
    ds = netprep.generate_demand(net, dt_seconds=DT_SECONDS,
                                 duration_hours=DURATION_HOURS,
                                 categories=cats, seed=seed)
    from collections import Counter
    mix = Counter(ds.categories)
    tot = ds.demand.mean(axis=1).sum()
    print(f"  demand: {ds.n_nodes} nodes x {ds.n_steps} steps @ {DT_SECONDS:.0f}s "
          f"(seed {seed}, cat-seed {category_seed})")
    print("  category mix: " + ", ".join(
        f"{c} {mix.get(c,0)}" for c in ("residential", "commercial", "industrial")))
    print(f"  daily-mean total {tot*1000:.4f} L/s; "
          f"cycle peak {ds.demand.sum(axis=0).max()*1000:.4f} L/s; "
          f"trough {ds.demand.sum(axis=0).min()*1000:.4f} L/s")

    # 4. bake into the written .inp
    # Default: BARE SKELETON -- strip every pump and valve, keep storage.
    # keep_tanks=True because a tank is not an actuator: freezing it to fixed head
    # would make it an infinite source that never draws down, which is exactly the
    # dynamic we want to observe on a bare network.
    netprep.write_epanet(ds, raw, out, passive=strip, write_base=True,
                         drop_unused_patterns=True, keep_tanks=True)
    print(f"  wrote: {out.relative_to(ROOT)}  sha256 {_sha256(out)[:16]}")

    # --- verification: reload and reproduce base x pattern ------------------
    import warnings

    import wntr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(out))

    # The comparison is RELATIVE, not absolute: an .inp is a text format, and
    # WNTR writes pattern multipliers at ~7 significant figures (base demands get
    # ~12). The round trip therefore costs ~5e-7 relative on every node no matter
    # how exact the generator was -- an absolute threshold would just be measuring
    # node size. Tolerances are set an order of magnitude above the observed
    # text-precision floor, tight enough that any real indexing or scaling bug
    # (which would be O(1) relative) still trips them.
    REL_TOL_NODE = 1e-5      # per-node, vs that node's daily mean
    REL_TOL_TOTAL = 1e-9     # system daily-mean total
    present = {nid: i for i, nid in enumerate(ds.node_ids)}
    max_rel = 0.0
    max_abs = 0.0
    stray = []
    checked = 0
    for jid in wn.junction_name_list:
        node = wn.get_node(jid)
        ts = node.demand_timeseries_list[0]
        base = float(ts.base_value or 0.0)
        if jid not in present:
            if abs(base) > 0.0:
                stray.append((jid, base))
            continue
        pat = wn.get_pattern(ts.pattern_name) if ts.pattern_name else None
        if pat is None:
            raise ValueError(f"{name}: junction {jid} has no pattern after write")
        mult = np.asarray(pat.multipliers, dtype=float)
        if mult.size != ds.n_steps:
            raise ValueError(
                f"{name}: junction {jid} pattern has {mult.size} points, "
                f"expected {ds.n_steps}")
        want = np.asarray(ds.demand[present[jid]], dtype=float)
        err = float(np.max(np.abs(base * mult - want)))
        max_abs = max(max_abs, err)
        max_rel = max(max_rel, err / max(float(want.mean()), 1e-30))
        checked += 1

    if stray:
        raise ValueError(
            f"{name}: {len(stray)} junction(s) carry demand but are absent from the "
            f"series, e.g. {stray[:3]}")

    expected = sum(1 for n in ds.node_ids if n in set(wn.junction_name_list))
    want_total = float(ds.demand.mean(axis=1).sum())
    got_total = sum(float(wn.get_node(j).demand_timeseries_list[0].base_value or 0.0)
                    for j in wn.junction_name_list)
    rel_total = abs(got_total - want_total) / max(want_total, 1e-30)

    ok = (max_rel < REL_TOL_NODE and rel_total < REL_TOL_TOTAL
          and checked == expected)
    print(f"  VERIFY: {checked}/{expected} junctions reproduce base x pattern; "
          f"max rel err {max_rel:.2e} (abs {max_abs:.2e} m^3/s), "
          f"total rel err {rel_total:.2e} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise ValueError(
            f"{name}: written .inp does not reproduce the demand series "
            f"(max rel {max_rel:.3e} vs tol {REL_TOL_NODE}, total rel {rel_total:.3e} "
            f"vs tol {REL_TOL_TOTAL}, checked {checked}/{expected})")

    pt = wn.options.time.pattern_timestep
    if int(pt) != int(DT_SECONDS):
        raise ValueError(f"{name}: pattern_timestep {pt} != {DT_SECONDS}")

    return {
        "network": name,
        "tunable_id": tid,
        "wdsrd_id": meta["wdsrd"],
        "town": meta["town"],
        "county": meta["county"],
        "system": meta["system"],
        "pwsid": meta["pwsid"],
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_inp": str(raw.relative_to(ROOT)).replace("\\", "/"),
        "raw_inp_sha256": _sha256(raw),
        "demand_inp": str(out.relative_to(ROOT)).replace("\\", "/"),
        "demand_inp_sha256": _sha256(out),
        "structural_transform": ("bare skeleton: all pumps and valves stripped "
                                 "(collocated flanges contracted, separated ones bridged "
                                 "as open pipe), controls removed, TANKS PRESERVED"
                                 if strip else
                                 "none -- published WDSRD model written unmodified"),
        "demand": {
            "generator": "netprep.demand.generate_demand (port of "
                         "salhab_tunable/src/cl_wdn/demand.py, RNG byte-preserved)",
            "keyed_to": tid,
            "seed": seed,
            "category_seed": category_seed,
            "dt_seconds": DT_SECONDS,
            "duration_hours": DURATION_HOURS,
            "n_steps": int(ds.n_steps),
            "n_demand_nodes": int(ds.n_nodes),
            "allocate_all_junctions": True,
            "category_mix": {c: int(mix.get(c, 0))
                             for c in ("residential", "commercial", "industrial")},
            "daily_mean_total_lps": float(tot * 1000.0),
            "cycle_peak_total_lps": float(ds.demand.sum(axis=0).max() * 1000.0),
            "cycle_trough_total_lps": float(ds.demand.sum(axis=0).min() * 1000.0),
            "raw_inp_total_lps": float(raw_total * 1000.0),
            "raw_inp_demand_nodes": raw_nodes,
            "demand_sha256": hashlib.sha256(
                np.ascontiguousarray(ds.demand)).hexdigest(),
            "categories": {nid: c for nid, c in zip(ds.node_ids, ds.categories)},
        },
        "verification": {
            "junctions_checked": checked,
            "max_rel_error": max_rel,
            "max_abs_error_m3s": max_abs,
            "total_rel_error": rel_total,
            "pattern_timestep_s": int(pt),
            "note": ("relative tolerances; the ~5e-7 floor is WNTR's ~7-sig-fig "
                     "pattern-multiplier text precision, not generator error"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("networks", nargs="*", default=None,
                    help=f"networks to build (default: all of {sorted(netprep.NETWORKS)})")
    ap.add_argument("--seed", type=int, default=DEMAND_SEED,
                    help="demand realization seed (default 0 = the corpus seed)")
    ap.add_argument("--category-seed", type=int, default=CATEGORY_SEED,
                    help="demand-category assignment seed (default 0)")
    ap.add_argument("--keep-actuators", action="store_true",
                    help="write the published model unmodified instead of the bare skeleton")
    ap.add_argument("--category-map-dir", default=None,
                    help="directory holding classes_<net>.json (junction -> category); overrides the Dirichlet assignment")
    ap.add_argument("--out-suffix", default=None,
                    help="suffix for the written .inp stem (default '_bare', or '_demand' with --keep-actuators)")
    args = ap.parse_args(argv)

    strip = not args.keep_actuators
    suffix = args.out_suffix or ('_bare' if strip else '_demand')
    names = args.networks or sorted(netprep.NETWORKS)
    unknown = [n for n in names if n not in netprep.NETWORKS]
    if unknown:
        print(f"unknown network(s) {unknown}; known: {sorted(netprep.NETWORKS)}")
        return 1

    records = []
    for name in names:
        cmap = None
        if args.category_map_dir:
            _p = ROOT / args.category_map_dir / f"classes_{name}.json"
            cmap = json.loads(_p.read_text(encoding="utf-8"))
            print(f"  category map: {_p.relative_to(ROOT)} ({len(cmap)} junctions)")
        rec = build_one(name, seed=args.seed, category_seed=args.category_seed,
                        out_suffix=suffix, strip=strip, category_map=cmap)
        net_dir = ROOT / "data" / "networks" / name
        net_dir.mkdir(parents=True, exist_ok=True)
        side = net_dir / "network_provenance.json"
        side.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"  provenance: {side.relative_to(ROOT)}")
        records.append(rec)

    print("\n" + "=" * 78)
    print(f"{len(records)} network(s) written with demand baked in and verified:")
    for r in records:
        d = r["demand"]
        print(f"  {r['network']:<13s} {r['town']:<14s} "
              f"{d['n_demand_nodes']:>4d} nodes x {d['n_steps']} steps  "
              f"mean {d['daily_mean_total_lps']:8.3f} L/s  "
              f"peak {d['cycle_peak_total_lps']:8.3f} L/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
