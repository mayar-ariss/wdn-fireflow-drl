"""Static posture arm over an EVAL corpus, paired per scenario.

Runs PRVs-at-design+delta (pumps 1.0; delta 0 = do-nothing) over every
scenario of an eval corpus through the v11 catalog, and pairs against a
baseline: either a stored ``baseline_results_md_full.json`` (do_nothing arm)
or a prior run of THIS script with ``--delta 0``. Prints mean/CI, median,
sign test, rescues (>+100) and harms (<-100); writes a JSON next to nothing
-- always to --out.

The catalog pads hold slots with NaN, and a NaN in a min()/max() comparison
silently resolves to HOLD, so _posture_action skips those slots; a
settings-readback probe on the first episode confirms the posture reached the
toolkit.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compute_scenario_baselines import _load_cfg, _posture_action  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", required=True)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--scenarios", required=True, help="eval scenarios.jsonl path")
    ap.add_argument("--baseline", default="", help="baseline_results_md_full.json OR a --delta 0 output of this script")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import numpy as np

    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import make_env
    from wntr.epanet.util import EN

    net = args.network
    cfg = _load_cfg(net)
    catalog = MultiDiscreteActionCatalog.from_json(
        str(ROOT / "data/networks" / net / "specs/multi_discrete_v11/action_catalog_md.json"))
    env = make_env(cfg, catalog=catalog)
    action = (np.zeros(catalog.n_actuators, dtype=np.int64) if args.delta == 0.0
              else _posture_action(catalog, net, args.delta))

    rows = [json.loads(l) for l in open(args.scenarios, encoding="utf-8")]
    results = []
    for i, spec in enumerate(rows):
        obs, info = env.reset(options={"scenario": spec})
        ret, steps = 0.0, 0
        for _ in range(int(spec.get("horizon_steps", 288))):
            obs, r, term, trunc, info = env.step(action)
            ret += float(r); steps += 1
            if i == 0 and steps == 1 and args.delta != 0.0:
                # settings-readback probe (mandatory for posture arms)
                core = env.core
                k = next(j for j in range(catalog.n_actuators)
                         if not str(catalog.actuator_ids[j]).startswith("PU"))
                idx = int(core._tk.ENgetlinkindex(str(catalog.actuator_ids[k])))
                setting = float(core._tk.ENgetlinkvalue(idx, int(EN.SETTING)))
                print(f"probe: {catalog.actuator_ids[k]} native setting {setting:.2f} "
                      f"(catalog target {float(catalog.values[k, action[k]]):.2f} m)", flush=True)
            if term or trunc:
                break
        results.append({"scenario_id": spec["scenario_id"], "episode_return": ret, "steps": steps})
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(rows)}", flush=True)
    env.close()

    payload = {"network": net, "delta": args.delta, "episodes": results}
    if args.baseline:
        b = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        if "policies" in b:
            base = {e["scenario_id"]: float(e.get("episode_return", e.get("return", 0.0)))
                    for e in b["policies"]["do_nothing"]["episode_details"]}
        else:
            base = {e["scenario_id"]: float(e["episode_return"]) for e in b["episodes"]}
        d = [(r["episode_return"] - base[r["scenario_id"]], r["scenario_id"])
             for r in results if r["scenario_id"] in base]
        vals = [x for x, _ in d]
        n = len(vals)
        mean = st.mean(vals); se = st.stdev(vals) / n ** 0.5 if n > 1 else 0.0
        wins = sum(1 for x in vals if x > 0)
        tail = sum(comb(n, k) for k in range(0, min(wins, n - wins) + 1)) / 2 ** n
        p = min(1.0, 2 * tail)
        summary = {"n": n, "mean": mean, "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se,
                   "median": st.median(vals), "wins": wins, "sign_p": p,
                   "rescues": sum(1 for x in vals if x > 100),
                   "harms": sum(1 for x in vals if x < -100)}
        payload["paired"] = summary
        print(f"{net} delta {args.delta:+.1f}: paired {mean:+.2f} "
              f"[{summary['ci_low']:+.2f}, {summary['ci_high']:+.2f}] med {summary['median']:+.2f} "
              f"wins {wins}/{n} (p={p:.2e}) rescues {summary['rescues']} harms {summary['harms']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload))
    print("->", args.out)


if __name__ == "__main__":
    main()
