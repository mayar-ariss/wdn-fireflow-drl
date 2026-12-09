"""Per-scenario do-nothing baselines + rescuable labels over a train corpus.

  1. Do-nothing over every train scenario -> ``dn_return``.
  2. A static posture arm (PRVs at design+delta, pumps 1.0, one write at t=0)
     over the do-nothing deaths -> ``rescuable`` (do-nothing died and the
     posture ran the full horizon), used for the trainers' oversampling.

Writes ``<root>/train/scenario_labels.json`` next to the corpus so they travel
together, stamped with the corpus hash: the trainers refuse labels of another
corpus. Roughly an hour per network at 4 workers; run once per corpus.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_POSTURE_DELTA = {"morganfield": -5.0}


def _load_cfg(network: str):
    from config_loader import load_config
    return load_config(f"data/networks/{network}/configs/h1_bar.yaml")


def _posture_action(catalog, network: str, delta: float):
    import numpy as np
    import wntr

    from wds.envs.catalog import ACTUATOR_TYPE_PUMP

    wn = wntr.network.WaterNetworkModel(str(ROOT / "data/networks" / network / f"{network}.inp"))
    action = np.zeros(catalog.n_actuators, dtype=np.int64)
    for k in range(catalog.n_actuators):
        vals = [(j, float(catalog.values[k, j])) for j in range(1, catalog.max_levels)
                if catalog.valid_mask[k, j] and not math.isnan(float(catalog.values[k, j]))]
        if not vals:
            continue
        if int(catalog.actuator_types[k]) == ACTUATOR_TYPE_PUMP:
            action[k] = max(vals, key=lambda t: t[1])[0]
        else:
            d = float(wn.get_link(str(catalog.actuator_ids[k])).initial_setting)
            tgt = min(max(d + delta, 2.0), 60.0)
            action[k] = min(vals, key=lambda t: abs(t[1] - tgt))[0]
    return action


def _worker(args):
    network, arm, delta, chunk = args
    import numpy as np

    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import make_env

    cfg = _load_cfg(network)
    catalog = MultiDiscreteActionCatalog.from_json(
        str(ROOT / "data/networks" / network / "specs/multi_discrete/action_catalog_md.json"))
    env = make_env(cfg, catalog=catalog)
    action = (np.zeros(catalog.n_actuators, dtype=np.int64) if arm == "do_nothing"
              else _posture_action(catalog, network, delta))
    out = []
    for spec in chunk:
        obs, info = env.reset(options={"scenario": spec})
        ret, steps = 0.0, 0
        horizon = int(spec.get("horizon_steps", 288))
        for _ in range(horizon):
            obs, r, term, trunc, info = env.step(action)
            ret += float(r); steps += 1
            if term or trunc:
                break
        out.append({"scenario_id": spec["scenario_id"], "return": ret,
                    "steps": steps, "died": steps < horizon})
    env.close()
    return out


def sweep(network: str, arm: str, delta: float, scenarios, workers: int):
    chunks = [scenarios[i::workers] for i in range(workers)] if workers > 1 else [scenarios]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    if len(chunks) == 1:
        results = _worker((network, arm, delta, chunks[0]))
    else:
        results = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker, [(network, arm, delta, c) for c in chunks]):
                results.extend(part)
    print(f"  {arm}: {len(results)} episodes in {time.time()-t0:.0f}s")
    return {r["scenario_id"]: r for r in results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--scenarios-root", default=None,
                    help="default data/networks/<net>/scenarios")
    ap.add_argument("--posture-delta", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    net = args.network
    root = Path(args.scenarios_root or (ROOT / "data/networks" / net / "scenarios"))
    if not root.is_absolute():
        root = ROOT / root
    delta = args.posture_delta if args.posture_delta is not None else DEFAULT_POSTURE_DELTA[net]

    scenarios = [json.loads(l) for l in open(root / "train" / "scenarios.jsonl", encoding="utf-8")]
    tiers = {s["scenario_id"]: int(((s.get("fire") or {}).get("metadata") or {}).get("tier", 0))
             for s in scenarios}

    print(f"{net}: {len(scenarios)} train scenarios, posture delta {delta:+.1f} m, root {root}")
    dn = sweep(net, "do_nothing", 0.0, scenarios, args.workers)
    deaths = [s for s in scenarios if dn[s["scenario_id"]]["died"]]
    print(f"  do-nothing deaths: {len(deaths)}")
    posture = sweep(net, "posture", delta, deaths, args.workers) if deaths else {}

    labels = {}
    for s in scenarios:
        sid = s["scenario_id"]
        p = posture.get(sid)
        labels[sid] = {
            "tier": tiers.get(sid, 0),
            "dn_return": dn[sid]["return"],
            "dn_steps": dn[sid]["steps"],
            "died": dn[sid]["died"],
            "rescuable": bool(p and not p["died"]),
            "posture_return": p["return"] if p else None,
        }
    from wds.scenarios.library import scenario_list_hash
    (root / "train" / "scenario_labels.json").write_text(
        json.dumps({"corpus_hash": scenario_list_hash(scenarios), "scenarios": labels}))
    n_resc = sum(1 for v in labels.values() if v["rescuable"])
    n_t3 = sum(1 for v in labels.values() if v["tier"] == 3)
    print(f"  labels: {len(deaths)} deaths, {n_resc} rescuable at {delta:+.1f} m, {n_t3} tier-3")
    print(f"OK {net}: wrote scenario_labels.json under {root/'train'}")


if __name__ == "__main__":
    main()
