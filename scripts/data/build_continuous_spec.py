"""Build the CONTINUOUS action contract for a network.

Writes ``data/networks/<net>/specs/continuous/``:

``action_spec_cont.json``
    per-PRV ``lo`` / ``hi`` / ``design`` / ``step``, derived from the screened
    multi-discrete catalog so the continuous space inherits its empirical
    exclusions; rules do not predict lethality. Pumps are dropped: at design
    ``design == hi == 1.0``, so they could only drain storage.

The trainer builds the observation map from the model and this spec
(``wds.envs.continuous.augment_observation_map``).

Usage::

    python scripts/data/build_continuous_spec.py -c data/networks/<net>/configs/<run>.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

from wds.paths import ROOT

CATALOG = "specs/multi_discrete/action_catalog_md.json"
OUT_DIR = "specs/continuous"


def build(config: str) -> dict:
    from scripts.common import load_config
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.continuous import ContinuousActionSpec
    from wds.paths import network_name_from_config

    train_cfg = load_config(config)
    net = network_name_from_config(train_cfg)

    ndir = ROOT / "data" / "networks" / net
    cat_path = ndir / CATALOG
    if not cat_path.exists():
        raise FileNotFoundError(f"{cat_path} — run scripts/data/build_catalog.py first")
    catalog = MultiDiscreteActionCatalog.from_json(str(cat_path))

    # same per-step deltas as the MD mask, so the two tracks are actuation-comparable
    limits = train_cfg["masking"]["rate_limits"]
    valve_step = float(limits["valve_max_delta"])
    pump_step = float(limits["pump_max_delta"])

    spec = ContinuousActionSpec.from_catalog(
        catalog, ndir / f"{net}.inp", valve_step_m=valve_step, pump_step=pump_step)
    spec = spec.subset(~spec.is_pump)

    out = ndir / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "action_spec_cont.json").write_text(json.dumps(spec.to_json(), indent=1),
                                               encoding="utf-8")

    n_pump = int((spec.actuator_types == 1).sum())
    return {
        "network": net, "n_actions": spec.n, "n_pumps": n_pump, "n_prvs": spec.n - n_pump,
        "valve_step_m": valve_step, "pump_step": pump_step,
        "spec_hash": spec.hash(),
        "ranges": {aid: [round(float(a), 3), round(float(b), 3), round(float(d), 3)]
                   for aid, a, b, d in zip(spec.actuator_ids, spec.lo, spec.hi, spec.design)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-c", "--config", action="append", required=True,
                    help="a network's training config; repeat for several networks")
    args = ap.parse_args()
    for config in args.config:
        rep = build(config)
        print(f"{rep['network']}: {rep['n_actions']} continuous dims "
              f"({rep['n_pumps']} pump / {rep['n_prvs']} PRV), steps "
              f"{rep['pump_step']}/{rep['valve_step_m']} m")
        for aid, (a, b, d) in rep["ranges"].items():
            print(f"    {aid:14s} [{a:7.3f}, {b:7.3f}]  design {d:7.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
