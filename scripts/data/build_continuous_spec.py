"""Build the CONTINUOUS action contract for a network.

Writes ``data/networks/<net>/specs/continuous/``:

``action_spec_cont.json``
    per-PRV ``lo`` / ``hi`` / ``design`` / ``step``, derived from the screened
    multi-discrete catalog so the continuous space inherits its empirical
    exclusions; rules do not predict lethality. Pumps are dropped: at design
    ``design == hi == 1.0``, so they could only drain storage.
``observation_map.json``
    the base map plus the synthetic segments ContinuousWDSEnv appends:
    ``actuator_delta`` (K), ``fire_active`` (1), then ``tank_state``,
    ``fire_phase`` and ``prv_regime`` (``action_space.extra_features: true``).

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
import warnings

warnings.filterwarnings("ignore")

from wds.paths import NETWORKS, _assert_pinned_network

ROOT = _Path(_REPO_ROOT)
CATALOG = "specs/multi_discrete/action_catalog_md.json"
OUT_DIR = "specs/continuous"


def _augment_obs_map(base: dict, actuator_ids: list[str], prv_ids: list[str]) -> dict:
    """Base map + ``actuator_delta`` (K) + ``fire_active`` (1) + the extra features
    ``tank_state`` (2 x n_tanks), ``fire_phase`` (4), ``prv_regime`` (n_prv),
    in the exact order :class:`~wds.envs.continuous.ContinuousWDSEnv` appends them."""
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
    # every tank_levels feature is named "tank_level"; the ids live in the segment metadata
    _tseg = next((sg for sg in base.get("segments", []) if sg.get("name") == "tank_levels"), {})
    tank_ids = [str(t) for t in (_tseg.get("meta") or {}).get("ids") or []]
    _seg("tank_state", [f"tank_state/usable_frac/{t}" for t in tank_ids]
         + [f"tank_state/time_to_empty/{t}" for t in tank_ids],
         "usable fraction [0,1]; projected time-to-empty / horizon [0,1]",
         {"tank_ids": tank_ids})
    _seg("fire_phase", ["fire_phase/steps_since_onset", "fire_phase/total_request",
                        "fire_phase/delta_request", "fire_phase/t_frac"],
         "steps/288; L/s /400; L/s per step /50; t/288")
    _seg("prv_regime", [f"prv_regime/{aid}" for aid in prv_ids],
         "(setpoint - downstream pressure) / 20 m, clipped to [-1, 1]",
         {"ids": list(prv_ids)})
    out["features"] = feats
    out["segments"] = segs
    out["obs_dim"] = cursor
    import hashlib
    out["contract_hash"] = "sha256:" + hashlib.sha256(
        json.dumps({"obs_dim": out["obs_dim"],
                    "names": [f["name"] for f in feats]}, sort_keys=True).encode()).hexdigest()
    return out


def build(net: str, out_dir: str | None = None) -> dict:
    _assert_pinned_network(net, "build_continuous_spec")
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.continuous import ContinuousActionSpec

    ndir = ROOT / "data" / "networks" / net
    cat_path = ndir / CATALOG
    if not cat_path.exists():
        raise FileNotFoundError(f"{cat_path} — run scripts/data/build_catalog.py first")
    catalog = MultiDiscreteActionCatalog.from_json(str(cat_path))

    # same per-step deltas as the MD mask, so the two tracks are actuation-comparable
    from scripts.common import load_config
    train_cfg = load_config(ndir / "configs" / "h1_bar.yaml")
    limits = (train_cfg.get("masking", {}) or {}).get("rate_limits", {}) or {}
    valve_step = float(limits.get("valve_max_delta", 2.5))
    pump_step = float(limits.get("pump_max_delta", 0.05))

    spec = ContinuousActionSpec.from_catalog(
        catalog, ndir / f"{net}.inp", valve_step_m=valve_step, pump_step=pump_step)
    spec = spec.subset(~spec.is_pump)

    out = ndir / (out_dir or OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / "action_spec_cont.json").write_text(json.dumps(spec.to_json(), indent=1),
                                               encoding="utf-8")

    base_map = json.loads((ndir / "specs" / "observation_map.json").read_text(encoding="utf-8"))
    prv_ids = [aid for aid, p in zip(spec.actuator_ids, spec.is_pump) if not bool(p)]
    obs_map = _augment_obs_map(base_map, spec.actuator_ids, prv_ids)
    (out / "observation_map.json").write_text(json.dumps(obs_map, indent=1), encoding="utf-8")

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
    ap.add_argument("--out-dir", default=None,
                    help=f"output dir relative to data/networks/<net>/ (default {OUT_DIR})")
    args = ap.parse_args()
    for net in (args.network or sorted(NETWORKS)):
        rep = build(net, out_dir=args.out_dir)
        print(f"{rep['network']}: {rep['n_actions']} continuous dims "
              f"({rep['n_pumps']} pump / {rep['n_prvs']} PRV), obs_dim "
              f"{rep['obs_dim_base']} -> {rep['obs_dim']}, steps "
              f"{rep['pump_step']}/{rep['valve_step_m']} m")
        for aid, (a, b, d) in rep["ranges"].items():
            print(f"    {aid:14s} [{a:7.3f}, {b:7.3f}]  design {d:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
