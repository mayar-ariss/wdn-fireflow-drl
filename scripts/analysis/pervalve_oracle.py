"""Spatial-selectivity oracle over the commandable PRVs.

A uniform-posture oracle asks whether ADAPTING THE DEPTH beats one fixed
depth. This asks whether adapting WHICH VALVES MOVE beats moving all of them.
It enumerates the full subset lattice over the five commandable PRVs, 32 arms,
each throttled to its minimum while a fire is active and held at the design
otherwise.

Reported per scenario, so the hindsight oracle over the lattice bounds what a
spatially selective controller could reach. The environment is deterministic
given a scenario and a fixed policy, therefore the max over arms selects on
real differences and not on run-to-run noise.

    python scripts/analysis/pervalve_oracle.py --shard 0 --nshards 6
    python scripts/analysis/pervalve_oracle.py --merge
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import itertools
import json
import math
import collections

import numpy as np

from scripts.common import load_config, resolve_scenario_path
from wds.envs.continuous import ContinuousActionSpec, make_continuous_env

CFG = _ROOT / "data/networks/morganfield/configs/c1_mlp_cont.yaml"
OUT = _ROOT / "results" / "pervalve_oracle"
H = 288


def _setup():
    cfg = load_config(CFG)
    acfg = cfg.get("action_space", {})
    if acfg.get("spec_dir"):
        cfg.setdefault("env", {})["spec_dir"] = acfg["spec_dir"]
    sd = _ROOT / cfg["env"]["spec_dir"]
    omap = json.loads((sd / "observation_map.json").read_text(encoding="utf-8"))
    spec = ContinuousActionSpec.from_json(_ROOT / cfg["action_space"]["continuous_spec"])
    return cfg, omap, spec


def run_shard(shard, nshards):
    cfg, omap, spec = _setup()
    is_pump = np.asarray(spec.is_pump, dtype=bool)
    prv_idx = [k for k in range(spec.n) if not is_pump[k]]
    names = [spec.actuator_ids[k] for k in prv_idx]
    subsets = [s for r in range(len(prv_idx) + 1)
               for s in itertools.combinations(range(len(prv_idx)), r)]
    recs = [json.loads(l) for l in resolve_scenario_path(cfg, "eval").open()]
    mine = [r for i, r in enumerate(recs) if i % nshards == shard]
    print(f"shard {shard}/{nshards}: {len(mine)} scenarios x {len(subsets)} arms", flush=True)

    out = {}
    for n, scen in enumerate(mine):
        sid = scen["scenario_id"]
        out[sid] = {"tier": scen["fire"]["metadata"]["tier"], "arms": {}}
        for sub in subsets:
            a_act = np.zeros(spec.n, dtype=np.float64)
            for j in sub:
                a_act[prv_idx[j]] = -1.0
            env = make_continuous_env(cfg, observation_map=omap, spec=spec)
            obs, info = env.reset(options={"scenario": scen})
            R, L, death = 0.0, 0, None
            for _ in range(H):
                burning = float(info.get("fire_req_total_lps", 0.0) or 0.0) > 0.0
                obs, r, term, trunc, info = env.step(a_act if burning else np.zeros(spec.n))
                R += r
                L += 1
                if term or trunc:
                    death = info.get("termination_reason")
                    break
            env.close()
            key = "".join("1" if j in sub else "0" for j in range(len(prv_idx)))
            out[sid]["arms"][key] = [round(R, 6), L,
                                     int(death is None or death == "horizon")]
        if (n + 1) % 5 == 0:
            print(f"  shard {shard}: {n+1}/{len(mine)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"shard_{shard:02d}.json"
    p.write_text(json.dumps({"names": names, "data": out}), encoding="utf-8")
    print(f"wrote {p}", flush=True)
    return 0


def _sign_p(w, n):
    k = min(w, n - w)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(0, k + 1)) / 2 ** n)


def merge():
    names, data = None, {}
    for p in sorted(OUT.glob("shard_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        names = names or d["names"]
        data.update(d["data"])
    ids = sorted(data)
    print(f"merged {len(ids)} scenarios, valves {names}\n")
    keys = sorted(data[ids[0]]["arms"])
    ALL = "1" * len(names)
    NONE = "0" * len(names)

    means = {k: np.mean([data[i]["arms"][k][0] for i in ids]) for k in keys}
    best_fixed = max(keys, key=lambda k: means[k])
    hold, allv = np.array([data[i]["arms"][NONE][0] for i in ids]), \
        np.array([data[i]["arms"][ALL][0] for i in ids])
    bf = np.array([data[i]["arms"][best_fixed][0] for i in ids])
    orc = np.array([max(data[i]["arms"][k][0] for k in keys) for i in ids])

    def surv(k):
        return sum(data[i]["arms"][k][2] for i in ids)
    orc_surv = sum(1 for i in ids if any(data[i]["arms"][k][2] for k in keys))

    print("TOP FIXED SUBSETS by mean return")
    print(f"  {'subset':<10}{'valves':<34}{'mean':>9}{'surv':>7}")
    for k in sorted(keys, key=lambda k: -means[k])[:6]:
        lab = ",".join(n for n, b in zip(names, k) if b == "1") or "(none)"
        print(f"  {k:<10}{lab[:33]:<34}{means[k]:>9.2f}{surv(k):>7}")
    print(f"  {NONE:<10}{'(hold, reference)':<34}{means[NONE]:>9.2f}{surv(NONE):>7}")
    print(f"  {ALL:<10}{'(all five)':<34}{means[ALL]:>9.2f}{surv(ALL):>7}")

    gap = orc - bf
    w = int((gap > 0).sum())
    print(f"\nBEST FIXED SUBSET  {best_fixed}  mean {bf.mean():+8.2f}  survivors {surv(best_fixed)}")
    print(f"ALL FIVE           {ALL}  mean {allv.mean():+8.2f}  survivors {surv(ALL)}")
    print(f"PER-SCENARIO ORACLE      mean {orc.mean():+8.2f}  survivors {orc_surv}")
    print(f"\nSPATIAL ADAPTIVITY GAP   mean {gap.mean():+8.2f}  median {np.median(gap):+7.2f}"
          f"  wins {w}/{len(ids)}  sign p {_sign_p(w, len(ids)):.1e}")
    print(f"  extra survivors over the best fixed subset  {orc_surv - surv(best_fixed)}")
    cnt = collections.Counter(max(keys, key=lambda k: data[i]["arms"][k][0]) for i in ids)
    print(f"  distinct winning subsets  {len(cnt)} of {len(keys)}")
    for k, c in cnt.most_common(6):
        lab = ",".join(n for n, b in zip(names, k) if b == "1") or "(hold)"
        print(f"     {k}  {lab[:40]:<42} {c}")
    print("\n  BY TIER   hold / all-five / best-fixed / oracle")
    for tt in (1, 2, 3):
        sub = [i for i in ids if data[i]["tier"] == tt]
        if not sub:
            continue
        f = lambda k: np.mean([data[i]["arms"][k][0] for i in sub])
        o = np.mean([max(data[i]["arms"][k][0] for k in keys) for i in sub])
        print(f"  tier {tt} (n={len(sub):>3})  {f(NONE):>8.1f} {f(ALL):>10.1f}"
              f" {f(best_fixed):>11.1f} {o:>9.1f}   gap {o - f(best_fixed):>6.1f}")
    (_ROOT / "results" / "pervalve_oracle.json").write_text(
        json.dumps({"names": names, "n": len(ids), "best_fixed": best_fixed,
                    "mean_hold": float(hold.mean()), "mean_all": float(allv.mean()),
                    "mean_best_fixed": float(bf.mean()), "mean_oracle": float(orc.mean()),
                    "gap_mean": float(gap.mean()), "gap_median": float(np.median(gap)),
                    "surv_hold": surv(NONE), "surv_all": surv(ALL),
                    "surv_best_fixed": surv(best_fixed), "surv_oracle": orc_surv},
                   indent=1), encoding="utf-8")
    print("\nwritten: results/pervalve_oracle.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    return merge() if a.merge else run_shard(a.shard, a.nshards)


if __name__ == "__main__":
    raise SystemExit(main())
