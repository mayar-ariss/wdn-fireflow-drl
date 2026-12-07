"""Build the CONTINUOUS action contract for a network.

Writes ``data/networks/<net>/specs/continuous/``:

``action_spec_cont.json``
    per-actuator ``lo`` / ``hi`` / ``design`` / ``step``, derived from the
    SCREENED v11 multi-discrete catalog so the continuous space inherits every
    empirical exclusion the discrete one earned (isolators dropped, viability-
    screen-lethal levels pruned, dead heads removed) instead of re-deriving them
    from rules, which do not predict lethality.
``observation_map.json``
    the base map plus the two SYNTHETIC segments
    :class:`~wds.envs.continuous.ContinuousWDSEnv` appends -- ``actuator_delta``
    (K features, each actuator's normalised distance from its design setpoint)
    and ``fire_active`` (1 binary feature). Both exist because the target
    policies are functions of exactly those two quantities and neither is
    recoverable from the raw hydraulic features.
``graph_spec.json``
    copied verbatim from ``specs/`` -- it is purely topological, so a GNN trunk
    reads it unchanged; the appended features land in the global (non-node)
    concat.

Usage::

    python scripts/data/build_continuous_spec.py                 # all networks
    python scripts/data/build_continuous_spec.py -n morganfield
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
import json
import shutil
import warnings

warnings.filterwarnings("ignore")

from scripts.common import NETWORKS, _assert_pinned_network  # noqa: E402

ROOT = _Path(_REPO_ROOT)
V11_CATALOG = "specs/multi_discrete_v11/action_catalog_md.json"
OUT_DIR = "specs/continuous"


def _augment_obs_map(base: dict, actuator_ids: list[str], scenario_baseline: bool = False,
                     extra_features: bool = False, prv_ids: list[str] | None = None) -> dict:
    """Base map + ``actuator_delta`` (K) + ``fire_active`` (1) [+ ``scenario_baseline`` (1)]
    [+ the extra features ``tank_state`` (2 x n_tanks), ``fire_phase`` (4), ``prv_regime`` (n_prv)],
    in EXACTLY the order :class:`~wds.envs.continuous.ContinuousWDSEnv` appends them."""
    out = dict(base)
    feats = list(base.get("features", []))
    segs = list(base.get("segments", []))
    cursor = int(base["obs_dim"])

    def _seg(name: str, names: list[str], units: str, meta_extra: dict | None = None):
        nonlocal cursor
        for i, nm in enumerate(names):
            feats.append({"index": cursor + i, "name": nm,
                          "meta": {"segment": name, "units": units, "synthetic": True}})
        segs.append({"name": name, "start": cursor, "length": len(names),
                     "meta": {"synthetic": True, **(meta_extra or {})}})
        cursor += len(names)

    _seg("actuator_delta", [f"actuator_delta/{aid}" for aid in actuator_ids],
         "fraction of the actuator's operating span", {"ids": list(actuator_ids)})
    _seg("fire_active", ["fire_active"], "binary")
    if scenario_baseline:
        _seg("scenario_baseline", ["scenario_baseline"], "do-nothing episode return / scale")
    if extra_features:
        # the base map names every tank_levels feature "tank_level", so the ids
        # come from the SEGMENT's own metadata
        _tseg = next((sg for sg in base.get("segments", []) if sg.get("name") == "tank_levels"), {})
        tank_ids = [str(t) for t in (_tseg.get("meta") or {}).get("ids") or []]
        _seg("tank_state", [f"tank_state/usable_frac/{t}" for t in tank_ids]
             + [f"tank_state/time_to_empty/{t}" for t in tank_ids],
             "usable fraction [0,1]; projected time-to-empty / horizon [0,1]",
             {"tank_ids": tank_ids})
        _seg("fire_phase", ["fire_phase/steps_since_onset", "fire_phase/total_request",
                            "fire_phase/delta_request", "fire_phase/t_frac"],
             "steps/288; L/s /400; L/s per step /50; t/288")
        _seg("prv_regime", [f"prv_regime/{aid}" for aid in (prv_ids or [])],
             "(setpoint - downstream pressure) / 20 m, clipped to [-1, 1]",
             {"ids": list(prv_ids or [])})
    out["features"] = feats
    out["segments"] = segs
    out["obs_dim"] = cursor
    import hashlib
    out["contract_hash"] = "sha256:" + hashlib.sha256(
        json.dumps({"obs_dim": out["obs_dim"],
                    "names": [f["name"] for f in feats]}, sort_keys=True).encode()).hexdigest()
    return out


def build(net: str, scenario_baseline: bool = False, prv_only: bool = False,
          extra_features: bool = False, out_dir: str | None = None) -> dict:
    _assert_pinned_network(net, "build_continuous_spec")
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.continuous import ContinuousActionSpec

    ndir = ROOT / "data" / "networks" / net
    cat_path = ndir / V11_CATALOG
    if not cat_path.exists():
        raise FileNotFoundError(f"{cat_path} — run scripts/data/build_catalog_v11.py first")
    catalog = MultiDiscreteActionCatalog.from_json(str(cat_path))

    # movement limits: the SAME per-step deltas the MD mask enforces, so the two
    # tracks are actuation-comparable and the realism trade is unchanged
    from scripts.common import load_config
    train_cfg = load_config(ndir / "configs" / "1_mlp_ppo_small_md.yaml")
    limits = (train_cfg.get("masking", {}) or {}).get("rate_limits", {}) or {}
    valve_step = float(limits.get("valve_max_delta", 2.5))
    pump_step = float(limits.get("pump_max_delta", 0.05))

    spec = ContinuousActionSpec.from_catalog(
        catalog, ndir / f"{net}.inp", valve_step_m=valve_step, pump_step=pump_step)
    if prv_only:
        # drop the pump dims -- design == hi == 1.0 on the shipped design, so
        # they carry only downward (storage-draining) authority
        spec = spec.subset(~spec.is_pump)

    if out_dir:
        out = ndir / out_dir
    elif prv_only and extra_features and not scenario_baseline:
        # `--prv-only --extra-features` is the invocation the continuous_v2
        # configs point at, so it must land where they look; a derived name
        # (`continuous_prv_x`) would leave `continuous_v2` silently stale after a
        # catalog rebuild while a fresh map appeared where nothing reads it.
        out = ndir / "specs" / "continuous_v2"
    else:
        out = ndir / (OUT_DIR + ("_sb" if scenario_baseline else "")
                      + ("_prv" if prv_only else "") + ("_x" if extra_features else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "action_spec_cont.json").write_text(json.dumps(spec.to_json(), indent=1), encoding="utf-8")

    base_map = json.loads((ndir / "specs" / "observation_map.json").read_text(encoding="utf-8"))
    prv_ids = [aid for aid, p in zip(spec.actuator_ids, spec.is_pump) if not bool(p)]
    obs_map = _augment_obs_map(base_map, spec.actuator_ids, scenario_baseline,
                               extra_features=extra_features, prv_ids=prv_ids)
    (out / "observation_map.json").write_text(json.dumps(obs_map, indent=1), encoding="utf-8")

    gs = ndir / "specs" / "graph_spec.json"
    if gs.exists():
        shutil.copy2(gs, out / "graph_spec.json")
    # The scored set travels with the spec. In the continuous_v2 (PRV-only + extras)
    # directory that is the ALL-J-* file the contract is stated on, not the
    # 249-junction "peak_demand > 0" file -- copying the latter beside a 259-set
    # env is a wrong-column hazard waiting for a config that resolves specs
    # relative to spec_dir.
    cj = ndir / "specs" / "customer_junctions.json"
    cj_all = ndir / "specs" / "customer_junctions_all_j.json"
    if prv_only and extra_features and cj_all.exists():
        shutil.copy2(cj_all, out / "customer_junctions.json")
        shutil.copy2(cj_all, out / "customer_junctions_all_j.json")
    elif cj.exists():
        shutil.copy2(cj, out / "customer_junctions.json")
    # the flat catalog the CORE uses to discover its actuators is unchanged
    fc = ndir / "specs" / "action_catalog.json"
    if fc.exists():
        shutil.copy2(fc, out / "action_catalog.json")
    shutil.copy2(cat_path, out / "action_catalog_md.json")

    n_pump = int((spec.actuator_types == 1).sum())
    return {
        "network": net, "n_actions": spec.n, "n_pumps": n_pump, "n_prvs": spec.n - n_pump,
        "obs_dim_base": int(base_map["obs_dim"]), "obs_dim": int(obs_map["obs_dim"]),
        "valve_step_m": valve_step, "pump_step": pump_step,
        "spec_hash": spec.hash(),
        "ranges": {aid: [round(float(a), 3), round(float(b), 3), round(float(d), 3)]
                   for aid, a, b, d in zip(spec.actuator_ids, spec.lo, spec.hi, spec.design)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", "--network", action="append", choices=sorted(NETWORKS))
    ap.add_argument("--scenario-baseline", action="store_true",
                    help="also declare the scenario-paired do-nothing feature "
                         "(writes specs/continuous_sb/)")
    ap.add_argument("--prv-only", action="store_true",
                    help="drop the pump dims (design == hi == 1.0; downward-only authority)")
    ap.add_argument("--extra-features", action="store_true",
                    help="declare tank_state / fire_phase / prv_regime segments "
                         "(action_space.extra_features: true in the training config)")
    ap.add_argument("--out-dir", default=None,
                    help="output dir relative to data/networks/<net>/ (default derived from flags)")
    args = ap.parse_args()
    for net in (args.network or sorted(NETWORKS)):
        rep = build(net, scenario_baseline=args.scenario_baseline, prv_only=args.prv_only,
                    extra_features=args.extra_features, out_dir=args.out_dir)
        print(f"{rep['network']}: {rep['n_actions']} continuous dims "
              f"({rep['n_pumps']} pump / {rep['n_prvs']} PRV), obs_dim "
              f"{rep['obs_dim_base']} -> {rep['obs_dim']}, steps "
              f"{rep['pump_step']}/{rep['valve_step_m']} m")
        for aid, (a, b, d) in rep["ranges"].items():
            print(f"    {aid:14s} [{a:7.3f}, {b:7.3f}]  design {d:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
