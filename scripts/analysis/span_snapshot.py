#!/usr/bin/env python3
"""Reachable pressure span at a fire peak, for any actuated design (WNTR snapshot).

It needs only the ``.inp`` and its ``actuator_spec.yaml`` -- no RL environment and
no observation contract -- so it can score a design that has not been onboarded.

It sidesteps the two write traps by construction rather than by care: settings
are set on the WNTR model (``link.initial_setting``, SI metres -- WNTR converts
to the file's native units on write) and every posture is a FRESH simulation, so
there is no ``ENinitH`` ordering to get wrong and no hand-rolled unit conversion.

Fire is injected as an absolute overlay:
the burning junctions' requested flow is added as base demand with no pattern,
and the ``[OPTIONS] DEMAND MULTIPLIER`` is divided out so the delivered flow is
the scenario's ABSOLUTE request.

Usage::

    python scripts/analysis/span_snapshot.py --network morganfield \\
        --inp data/networks/morganfield/morganfield.inp --label shipped \\
        --scenario-ids rescued_ids.json

``--baseline <do-nothing baseline_results_md_full.json>`` replaces
``--scenario-ids`` to probe the worst-return do-nothing deaths instead.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import wntr  # noqa: E402
import yaml  # noqa: E402

from scripts.eps import STEP_SECONDS, real_junctions, run as eps_run  # noqa: E402

PRV_SPAN_M = 20.0
PRV_MIN_M, PRV_MAX_M = 2.0, 60.0
PUMP_LO, PUMP_HI = 0.85, 1.0


def devices_from_spec(spec_path: Path):
    """``[(id, kind, design, lo, hi)]`` from an ``actuator_spec.yaml``.

    Ranges follow ``build_catalog_v11``'s rule (design +-20 m clipped to
    [2, 60] for a PRV, [0.85, 1.0] for a pump). Isolators are EXCLUDED -- they
    are not in the agent's action space and closing a source tie is not a
    control move.
    """
    out = []
    for a in yaml.safe_load(spec_path.read_text(encoding="utf-8"))["actuators"]:
        if "isolat" in str(a.get("role", "")).lower():
            continue
        if a["type"] == "pump":
            out.append((a["id"], "pump", 1.0, PUMP_LO, PUMP_HI))
        else:
            d = float(a.get("initial_setting_m", a.get("setpoint_m", 20.0)))
            if d > PRV_MAX_M:          # open-by-design sentinel, not controllable
                continue
            out.append((a["id"], "prv", d,
                        max(d - PRV_SPAN_M, PRV_MIN_M), min(d + PRV_SPAN_M, PRV_MAX_M)))
    return out


def scenarios(network: str, n: int, only: list[str] | None = None,
              baseline: Path | None = None):
    """Death scenarios to probe, worst return first, or an EXPLICIT id list.

    THE WORST-RETURN RULE IS BIASED AND THE BIAS MATTERS. Ranking deaths by return
    selects the severest fires, which on a conveyance-limited network are the
    ones no device configuration can serve, so the worst-return sample lands
    almost entirely in the infeasible tail and reads ~0 span on EVERY design.
    A null from this sample is not evidence about controllability. Pass
    ``only`` with the scenarios a reference posture actually rescues to measure
    where a prize can exist.

    ``baseline`` is a do-nothing ``baseline_results_md_full.json``; it ranks the
    deaths and is read only when ``only`` is not given.
    """
    keep = set(only) if only else None
    dn = {}
    if keep is None:
        if baseline is None:
            raise ValueError("pass --scenario-ids, or --baseline (a do-nothing "
                             "baseline_results_md_full.json) to rank deaths by return")
        full = json.loads(Path(baseline).read_text(encoding="utf-8"))
        dn = {e["scenario_id"]: e for e in full["policies"]["do_nothing"]["episode_details"]}
    specs = {}
    with (ROOT / "data" / "networks" / network / "scenarios" / "eval" /
          "scenarios.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            sid = s["scenario_id"]
            if keep is not None:
                if sid in keep:
                    specs[sid] = s
            elif sid in dn and dn[sid]["early_termination"]:
                specs[sid] = s
    if keep is not None:
        return [specs[sid] for sid in sorted(specs)]
    order = sorted(specs, key=lambda sid: dn[sid]["episode_return"])
    return [specs[sid] for sid in order[:n]]


def peak_request(spec: dict):
    """``(step, {junction: L/s})`` of the largest total fire request."""
    tot, per_step = {}, {}
    for b in (spec.get("fire") or {}).get("bursts", []):
        for t, per_j in (b.get("per_step_requested_lps") or {}).items():
            t = int(t)
            per_step.setdefault(t, {})
            for j, v in per_j.items():
                per_step[t][j] = per_step[t].get(j, 0.0) + float(v)
                tot[t] = tot.get(t, 0.0) + float(v)
    if not tot:
        return 0, {}
    t = max(tot, key=tot.get)
    return t, per_step[t]


def snapshot(inp: Path, fire: dict, peak_step: int, settings: dict[str, float]) -> float:
    """Min pressure over real J-* one step into a fire at ``peak_step``."""
    wn = wntr.network.WaterNetworkModel(str(inp))
    wn.options.hydraulic.demand_model = "DD"
    mult = float(wn.options.hydraulic.demand_multiplier or 1.0)
    for t in wn.tank_name_list:
        tk = wn.get_node(t)
        tk.init_level = float(tk.max_level)
    for lid, val in settings.items():
        lk = wn.get_link(lid)
        if lk.link_type == "Pump":
            lk.base_speed = float(val)
        else:
            lk.initial_setting = float(val)
    wn.options.time.pattern_start = int(peak_step) * STEP_SECONDS
    for j, lps in fire.items():
        if j in wn.junction_name_list:
            # absolute request: EPANET multiplies base demand by the model's
            # DEMAND MULTIPLIER, so divide it out
            wn.get_node(j).add_demand(base=(lps / 1000.0) / mult, pattern_name=None)
    res = eps_run(wn, hours=STEP_SECONDS / 3600.0)
    return float(res.node["pressure"].loc[:, real_junctions(wn)].values.min())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--actuator-spec", default=None)
    ap.add_argument("--label", default="design")
    ap.add_argument("--n-scenarios", type=int, default=4)
    ap.add_argument("--scenario-ids", default=None,
                    help="comma-separated ids, or a path to a JSON list. Use the scenarios a reference posture RESCUES -- the worst-return rule (--baseline) samples the conveyance-limited tail (see scenarios()).")
    ap.add_argument("--baseline", default=None,
                    help="do-nothing baseline_results_md_full.json used to rank deaths by "
                         "return; required when --scenario-ids is not given, ignored otherwise")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.scenario_ids and not args.baseline:
        ap.error("pass --scenario-ids, or --baseline to rank do-nothing deaths by return")

    inp = Path(args.inp)
    if not inp.is_absolute():
        inp = ROOT / inp
    aspec = Path(args.actuator_spec) if args.actuator_spec else inp.parent / "actuator_spec.yaml"
    devs = devices_from_spec(aspec)
    print(f"{args.network} [{args.label}]: {len(devs)} controllable devices "
          f"({sum(1 for d in devs if d[1]=='pump')} pump / {sum(1 for d in devs if d[1]=='prv')} PRV)")

    postures = {"design": {d[0]: d[2] for d in devs},
                "ALL->hi": {d[0]: d[4] for d in devs},
                "ALL->lo": {d[0]: d[3] for d in devs},
                "PRV->hi": {d[0]: (d[4] if d[1] == "prv" else d[2]) for d in devs},
                "PRV->lo": {d[0]: (d[3] if d[1] == "prv" else d[2]) for d in devs}}

    rows = []
    only = None
    if args.scenario_ids:
        q = Path(args.scenario_ids)
        only = (json.loads(q.read_text(encoding="utf-8")) if q.is_file()
                else [x.strip() for x in args.scenario_ids.split(",") if x.strip()])
        print(f"  sampling {len(only)} NAMED scenarios (not the worst-return rule)")
    baseline = None
    if args.baseline and not only:
        baseline = Path(args.baseline)
        if not baseline.is_absolute():
            baseline = ROOT / baseline
    for s in scenarios(args.network, args.n_scenarios, only, baseline):
        step, fire = peak_request(s)
        vals = {k: snapshot(inp, fire, step, st) for k, st in postures.items()}
        base = vals["design"]
        best_name = max(vals, key=lambda k: vals[k])
        rows.append({"scenario_id": s["scenario_id"], "peak_step": step,
                     "design_min_m": base, "best_min_m": vals[best_name],
                     "gain_m": vals[best_name] - base, "best_posture": best_name,
                     "all": {k: round(v, 4) for k, v in vals.items()}})
        print(f"  {s['scenario_id']}  peak@{step:3d}  design {base:9.3f} -> "
              f"best {vals[best_name]:9.3f}   gain {vals[best_name]-base:+7.3f}  ({best_name})")

    g = [r["gain_m"] for r in rows]
    print(f"\n  REACHABLE GAIN at the failing nodes: min {min(g):+.3f} / "
          f"median {float(np.median(g)):+.3f} / max {max(g):+.3f} m")
    out = args.out or str(ROOT / "results" / f"span_snapshot_{args.network}_{args.label}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"network": args.network, "label": args.label,
                                     "inp": str(inp), "rows": rows}, indent=1), encoding="utf-8")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
