"""Headroom a candidate design buys, as a function of the scoring floor.

Headroom is the fraction of junction-steps a controller could move into band on a
day that ALREADY SURVIVES. It is the quantity that decides whether a band-
compliance experiment is worth running.

Run this on a candidate .inp BEFORE training anything on it. Two minutes of EPS
answers a question that otherwise costs a training campaign.

    python scripts/analysis/headroom_curve.py -n morganfield --floor 25

THE OBSERVATION MAP MUST COME FROM THE DESIGN UNDER TEST. A design change can
change the MA_*/MB_* split junctions, so junction_service changes LENGTH and index
alignment while the J-* count stays put. The env truncates with min(length,
actual) instead of raising, so a stale map reads the WRONG COLUMNS and reports a
plausible number. Defaults therefore point at the network's canonical
freshly-onboarded specs, never at a run dir, and the alignment is asserted
rather than trusted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

FLOORS = (14, 20, 25, 28, 30, 32, 35, 40)


def measure(net: str, cfg_path: Path, obs_map_p: Path, spec_p: Path,
            corpus: Path, n: int) -> dict:
    import wntr
    from wds.envs.continuous import ContinuousActionSpec, make_continuous_env

    from scripts.common import load_config
    cfg = load_config(cfg_path)   # a LIVE training config, not a frozen run_spec
    # Point the env at the design under test, not at whatever the run trained on.
    cfg.setdefault("action_space", {})["continuous_spec"] = str(spec_p)
    aspec = ContinuousActionSpec.from_json(spec_p)
    om = json.loads(obs_map_p.read_text(encoding="utf-8"))

    seg = next(s for s in om["segments"] if s["name"] == "junction_service")
    ids = seg["meta"]["ids"]
    wn = wntr.network.WaterNetworkModel(str(_ROOT / "data" / "networks" / net / f"{net}.inp"))
    model_j = {x for x in wn.junction_name_list if x.startswith("J-")}
    map_j = {x for x in ids if x.startswith("J-")}
    assert map_j == model_j, (
        f"observation map is not the design's: {len(map_j)} J-* mapped vs "
        f"{len(model_j)} in the model, {len(model_j - map_j)} missing")

    cols = np.array([seg["start"] + k for k, j in enumerate(ids) if j.startswith("J-")])
    env = make_continuous_env(cfg, observation_map=om, spec=aspec)

    scen = []
    for line in corpus.open(encoding="utf-8"):
        scen.append(json.loads(line))
        if len(scen) >= n:
            break

    hold = np.zeros(aspec.n)
    survived, died = [], 0
    for sc in scen:
        obs, info = env.reset(options={"scenario": sc})
        rows, done, t = [], False, 0
        while not done and t < 288:
            obs, r, term, trunc, info = env.step(hold)
            rows.append(np.asarray(obs)[cols])
            t += 1
            done = bool(term or trunc)
        if t >= 288:
            survived.append(np.array(rows))
        else:
            died += 1
    env.close()

    if not survived:
        return {"error": "no scenario survived; the design cannot be scored for headroom"}
    A = np.concatenate(survived, axis=0)
    return {
        "network": net, "n_scenarios": len(scen), "actuators": int(aspec.n),
        "surviving_days": len(survived), "collapsed_days": died,
        "junction_steps": int(A.size), "min_seen_m": float(A.min()),
        "headroom": {str(f): float((A < f).mean()) for f in FLOORS},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", "--network", default="morganfield")
    ap.add_argument("--config",
                    default="data/networks/morganfield/configs/c6_mlp_cont_ws.yaml",
                    help="LIVE training config: supplies the band and reward contract")
    ap.add_argument("--obs-map", default=None, help="default: the network's canonical spec")
    ap.add_argument("--spec", default=None, help="default: the network's canonical spec")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--floor", type=float, default=25.0, help="this design's own floor")
    ap.add_argument("--count", type=int, default=40, help="scenarios to sample")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    base = _ROOT / "data" / "networks" / a.network
    obs_map = Path(a.obs_map) if a.obs_map else base / "specs" / "observation_map.json"
    spec = Path(a.spec) if a.spec else base / "specs" / "continuous" / "action_spec_cont.json"
    corpus = Path(a.corpus) if a.corpus else base / "scenarios" / "eval" / "scenarios.jsonl"

    out = measure(a.network, _ROOT / a.config, obs_map, spec, corpus, a.count)
    if "error" in out:
        print("  " + out["error"])
        return 1
    print(f"{a.network}: {out['actuators']} commandable actuators, "
          f"{out['n_scenarios']} scenarios")
    print(f"do-nothing, {out['surviving_days']} surviving days "
          f"({out['collapsed_days']} collapsed), {out['junction_steps']:,} junction-steps")
    print(f"  lowest pressure seen on a surviving day: {out['min_seen_m']:.2f} m")
    print()
    print(f"  {'scoring floor':>14}{'junction-steps below':>22}{'headroom':>11}")
    for f in FLOORS:
        h = out["headroom"][str(f)]
        mark = "   <-- this design's floor" if abs(f - a.floor) < 1e-9 else ""
        print(f"  {f:>11} m {100 * h:>19.3f}% {h:>10.4f}{mark}")
    print()
    print("  Gate: headroom at the design's own floor must reach 0.010 for a")
    print("  band-compliance difference to show.")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  wrote {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
