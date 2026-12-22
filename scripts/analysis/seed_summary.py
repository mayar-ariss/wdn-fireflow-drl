#!/usr/bin/env python3
"""One arm's result across its training seeds, against each baseline.

Takes one ``eval_md_eval*.json`` per seed, each of the checkpoint chosen on ``val``.
The unit is the seed: each file gives one paired mean, and the interval is over those,
so it covers training luck on this eval set. The per-seed files hold the interval over
fires. Refuses files that differ in anything but the seed, and runs that did not finish.

    python scripts/analysis/seed_summary.py runs/<net>/<arm>_s*/eval_md_eval_<step>.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import copy
import json

from scripts.paired_stats import headline, seed_ci

_SAME = ("scenario_set", "scenario_corpus_hash", "reward_fingerprint", "design_fingerprint", "code_fingerprint")
_ENDPOINTS = {      # positive = the policy is better
    "band deficit, m": lambda b: headline(b)["delta_mean"],      # the headline
    "days survived": lambda b: b["endpoints"]["survival"]["policy_only"] - b["endpoints"]["survival"]["baseline_only"],
    "return": lambda b: b["clean"]["delta_mean"],                # a solver failure can go uncharged here
}


def _without_seed(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg.pop("seed", None)
    cfg.get("run", {}).pop("name", None)
    for k in ("scenario_seed", "base_seed"):
        cfg.get("collection", {}).pop(k, None)
    return cfg


def summarise(files) -> dict:
    """``{"seeds": [...], baseline: {endpoint: {"per_seed", "mean", "ci_low", "ci_high"}}}``."""
    docs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    cfgs = [json.loads((Path(d["run_dir"]) / "run_spec.json").read_text(encoding="utf-8"))["config"] for d in docs]
    seeds = [c.get("seed") for c in cfgs]
    if len(docs) < 2 or len(set(seeds)) < len(seeds):
        raise ValueError(f"need at least two files, one per seed; got seeds {seeds}")
    for f, d, c in zip(files[1:], docs[1:], cfgs[1:]):
        a, b = _without_seed(cfgs[0]), _without_seed(c)
        differ = [k for k in sorted({*a, *b}) if a.get(k) != b.get(k)] + [k for k in _SAME if d.get(k) != docs[0].get(k)]
        if differ:
            raise ValueError(f"{f} differs from {files[0]} in more than the seed: {differ}")
    unfinished = [str(f) for f, d in zip(files, docs) if d.get("training_finished") is not True]
    if unfinished:
        raise ValueError(f"training did not finish, or an old eval file does not say (re-run eval_policy.py): {unfinished}")
    out: dict = {"seeds": seeds,
                 "policy_solver_failures": [d["paired_vs_do_nothing"].get("convergence", {}).get("policy_failures_kept")
                                            for d in docs]}
    for base in ("do_nothing", "static_posture"):
        blocks = [d.get(f"paired_vs_{base}") or {} for d in docs]
        bad = [f"{f}: {why}" for f, b in zip(files, blocks)
               if (why := headline(b).get("unavailable") or b.get("warnings"))]
        if bad:
            raise ValueError(f"not comparable with {base}: {bad}")
        out[base] = {}
        for name, get in _ENDPOINTS.items():
            vals = [float(get(b)) for b in blocks]
            mean, lo, hi = seed_ci(vals)
            out[base][name] = {"per_seed": vals, "mean": mean, "ci_low": lo, "ci_high": hi}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("evals", nargs="+", help="one eval_md_eval*.json per seed")
    s = summarise(ap.parse_args(argv).evals)
    print(f"{len(s['seeds'])} seeds {s['seeds']}; policy minus baseline, positive = better; 95% t-interval over seeds")
    for base in ("do_nothing", "static_posture"):
        for name, r in s[base].items():
            print(f"  vs {base:15s} {name:16s} {r['mean']:+9.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
                  f"   per seed {', '.join(f'{v:+.3f}' for v in r['per_seed'])}")
    print(f"  policy days ended by a solver failure, per seed: {s['policy_solver_failures']}"
          "; the band deficit counts their missing steps as worst, the return may not")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
