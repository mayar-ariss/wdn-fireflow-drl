"""Per-scenario do-nothing baselines + rescuable labels over a train corpus.

  1. Do-nothing over every train scenario -> ``dn_return``.
  2. A static posture arm (PRVs at design+delta, pumps 1.0, one write at t=0)
     over the do-nothing deaths -> ``rescuable`` (do-nothing died and the
     posture ran the full horizon), used for the trainers' oversampling. A PDA
     solver failure is undecidable: neither a death nor a rescue.

Optional: only a config that sets ``scenarios.sampling`` reads the labels.
Writes ``scenarios/train/scenario_labels.json`` next to the corpus so they travel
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
sys.path.insert(0, str(ROOT))  # repo root first on sys.path

from scripts.paired_stats import survived  # noqa: E402

POSTURE_DELTA_M = -5.0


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
    config, arm, delta, chunk = args
    import numpy as np

    from scripts.common import load_config
    from scripts.episodes import play_episode
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import make_env
    from wds.paths import network_name_from_config

    cfg = load_config(config)
    network = network_name_from_config(cfg)
    catalog = MultiDiscreteActionCatalog.from_json(
        str(ROOT / "data/networks" / network / "specs/multi_discrete/action_catalog_md.json"))
    env = make_env(cfg, catalog=catalog)
    action = (np.zeros(catalog.n_actuators, dtype=np.int64) if arm == "do_nothing"
              else _posture_action(catalog, network, delta))
    rows = [play_episode(env, lambda obs, info: action, spec) for spec in chunk]
    env.close()
    # a solver failure is undecidable (None): neither a death nor a rescue
    return [{"scenario_id": r["scenario_id"], "return": r["episode_return"], "survived": survived(r)}
            for r in rows]


def sweep(config: str, arm: str, delta: float, scenarios, workers: int):
    chunks = [scenarios[i::workers] for i in range(workers)] if workers > 1 else [scenarios]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    if len(chunks) == 1:
        results = _worker((config, arm, delta, chunks[0]))
    else:
        results = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker, [(config, arm, delta, c) for c in chunks]):
                results.extend(part)
    print(f"  {arm}: {len(results)} episodes in {time.time()-t0:.0f}s")
    return {r["scenario_id"]: r for r in results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the network's training config")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from scripts.common import load_config
    from wds.paths import network_name_from_config, resolve_scenario_path
    from wds.scenarios.library import load_scenarios, scenario_list_hash

    cfg, delta = load_config(args.config), POSTURE_DELTA_M
    net = network_name_from_config(cfg)
    path = resolve_scenario_path(cfg, "train")
    scenarios = load_scenarios(path)

    print(f"{net}: {len(scenarios)} train scenarios, posture delta {delta:+.1f} m, {path}")
    dn = sweep(args.config, "do_nothing", 0.0, scenarios, args.workers)
    deaths = [s for s in scenarios if dn[s.scenario_id]["survived"] is False]
    print(f"  do-nothing deaths: {len(deaths)}")
    posture = sweep(args.config, "posture", delta, deaths, args.workers) if deaths else {}

    labels = {}
    for s in scenarios:
        sid = s.scenario_id
        p = posture.get(sid)
        labels[sid] = {
            "tier": int(((s.fire or {}).get("metadata") or {}).get("tier", 0)),
            "dn_return": dn[sid]["return"],
            "died": dn[sid]["survived"] is False,
            "rescuable": bool(p) and p["survived"] is True,
        }
    (path.parent / "scenario_labels.json").write_text(
        json.dumps({"corpus_hash": scenario_list_hash(scenarios), "scenarios": labels}))
    n_resc = sum(1 for v in labels.values() if v["rescuable"])
    n_t3 = sum(1 for v in labels.values() if v["tier"] == 3)
    print(f"  labels: {len(deaths)} deaths, {n_resc} rescuable at {delta:+.1f} m, {n_t3} tier-3")
    print(f"OK {net}: wrote scenario_labels.json under {path.parent}")


if __name__ == "__main__":
    main()
