#!/usr/bin/env python3
"""Which static posture direction is best, decided on the TRAIN corpus ALONE.

Closes a selection leak. The continuous track's warm start
(``ppo.warm_start.prv_delta_m``) initialises the policy at a static posture.
Choosing that posture's direction from ``posture_arm.py`` runs over the EVAL
corpus would choose a training hyperparameter with eval-set measurements, a
leak however small; this script derives the direction from the TRAIN corpus
only, so the warm start can be justified without touching held-out data.

Method: over the training scenarios where DO-NOTHING died, run each candidate
posture and count how many of those deaths it converts into full-horizon
survivals ("rescues") and how many do-nothing survivals it kills ("harms").
Reuses ``compute_scenario_baselines.sweep`` verbatim, so it is the same
measurement the labels are built from -- but it WRITES NOTHING, which
matters because ``compute_scenario_baselines.main`` overwrites
``scenario_labels.json`` in place and the live labels are the ones training
reads.

Usage::

    python scripts/analysis/posture_direction_train.py --network morganfield \\
        --deltas -10 -5 5 10 --workers 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", required=True)
    ap.add_argument("--deltas", type=float, nargs="+", default=[-10.0, -5.0, 5.0, 10.0])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the death set (0 = all); the full set is the honest number")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from compute_scenario_baselines import sweep

    net = args.network
    root = ROOT / "data" / "networks" / net / "scenarios"
    scenarios = [json.loads(l) for l in
                 open(root / "train" / "scenarios.jsonl", encoding="utf-8")]

    # do-nothing over the whole train corpus (this is exactly what the live
    # scenario_baselines.json holds, so reuse it when present rather than
    # re-running 5000 episodes)
    bl_path = root / "train" / "scenario_baselines.json"
    if bl_path.exists():
        dn_ret = json.loads(bl_path.read_text(encoding="utf-8"))
        labels = json.loads((root / "train" / "scenario_labels.json").read_text(encoding="utf-8"))
        dn = {sid: {"return": dn_ret[sid], "died": bool(labels[sid]["died"]),
                    "steps": int(labels[sid]["dn_steps"])}
              for sid in dn_ret if sid in labels}
        print(f"{net}: reusing stored do-nothing baselines ({len(dn)} scenarios)")
    else:
        dn = sweep(net, "do_nothing", 0.0, scenarios, args.workers)

    deaths = [s for s in scenarios if dn.get(s["scenario_id"], {}).get("died")]
    alive = [s for s in scenarios if s["scenario_id"] in dn and not dn[s["scenario_id"]]["died"]]
    if args.limit:
        deaths = deaths[: args.limit]
        alive = alive[: args.limit]
    print(f"{net}: {len(deaths)} do-nothing deaths, {len(alive)} survivals "
          f"(TRAIN corpus, {len(scenarios)} scenarios)")

    rows = []
    for d in args.deltas:
        res_d = sweep(net, "posture", d, deaths, args.workers)
        rescues = sum(1 for s in deaths
                      if not res_d[s["scenario_id"]]["died"])
        # harms: do-nothing survivals the posture kills. Sampled on a
        # subset when --limit is given; otherwise the whole survival set.
        res_a = sweep(net, "posture", d, alive, args.workers)
        harms = sum(1 for s in alive if res_a[s["scenario_id"]]["died"])
        row = {"delta_m": d, "n_deaths": len(deaths), "rescues": rescues,
               "rescue_rate": rescues / max(len(deaths), 1),
               "n_alive": len(alive), "harms": harms,
               "harm_rate": harms / max(len(alive), 1),
               "net_survivals": rescues - harms}
        rows.append(row)
        print(f"  delta {d:+6.1f}: rescues {rescues:5d}/{len(deaths)} "
              f"({100*row['rescue_rate']:5.1f} %)   harms {harms:5d}/{len(alive)} "
              f"({100*row['harm_rate']:4.1f} %)   NET {row['net_survivals']:+6d}")

    best = max(rows, key=lambda r: r["net_survivals"])
    print(f"\nTRAIN-ONLY verdict for {net}: best static posture is "
          f"{best['delta_m']:+.1f} m (net {best['net_survivals']:+d} survivals)")
    out = args.out or str(ROOT / "results" / f"posture_direction_train_{net}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(
        {"network": net, "corpus": "train", "rows": rows, "best_delta_m": best["delta_m"]},
        indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
