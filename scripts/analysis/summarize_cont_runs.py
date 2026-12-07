#!/usr/bin/env python3
"""One table for the continuous-track runs: optimiser health + paired outcome.

Reads every ``runs/<net>/<run>/`` that carries an ``action_space: continuous``
run spec and prints, per run:

* the OPTIMISER-HEALTH row: median ``clip_fraction``, median joint
  ``ratio_std``, median ``approx_kl``, the KL-guard abort rate and the
  explained variance. A run whose clip median exceeds 0.20 is not evidence
  about the task.
* the probe series (``probe_delta_vs_dn``) -- A TRIPWIRE, NOT A SELECTION ROW.
  Its standard error is far larger than the between-checkpoint spread it would
  have to resolve, and it scores train scenarios the policy trains on. Read it
  for collapses between checkpoints; select checkpoints on the paired
  evaluation -- never on the training curve, which tracks greedy performance
  poorly on this benchmark.
* the OUTCOME row when an ``eval_md_*.json`` exists: the paired delta vs
  do-nothing with its CI, median, win rate and sign test.

Usage::

    python scripts/analysis/summarize_cont_runs.py [-n morganfield] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _median(rows, key):
    vals = [r[key] for r in rows if key in r and isinstance(r[key], (int, float))]
    return st.median(vals) if vals else float("nan")


def summarize(run_dir: Path) -> dict | None:
    spec_p = run_dir / "run_spec.json"
    if not spec_p.exists():
        return None
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    if str(spec.get("action_space", {}).get("type")) != "continuous":
        return None
    mp = run_dir / "logs" / "metrics.jsonl"
    rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if mp.exists() else []
    upd = [r for r in rows if "clip_fraction" in r]
    probes = [(r["env_step"], r["probe_delta_vs_dn"]) for r in rows
              if "probe_delta_vs_dn" in r]
    aborts = [r for r in upd if r.get("kl_early_stop_epoch", -1) >= 0]

    out = {
        "run": run_dir.name,
        "network": spec.get("water_network"),
        "n_actions": spec.get("action_space", {}).get("n_actions"),
        "env_steps": max([r.get("env_step", 0) for r in rows] + [0]),
        "clip_median": round(_median(upd, "clip_fraction"), 4),
        "joint_ratio_std_median": round(_median(upd, "joint_ratio_std"), 4),
        "approx_kl_median": round(_median(upd, "approx_kl"), 5),
        "ev_median": round(_median(upd, "explained_variance"), 4),
        "policy_std_median": round(_median(upd, "policy_std_mean"), 4),
        "action_abs_median": round(_median(upd, "action_abs_mean"), 4),
        "kl_abort_rate": round(len(aborts) / max(len(upd), 1), 3),
        "healthy_trust_region": bool(_median(upd, "clip_fraction") <= 0.20),
        "probe_series": [(int(s), round(float(d), 2)) for s, d in probes],
        "probe_last": round(float(probes[-1][1]), 2) if probes else None,
        "probe_best": (max(probes, key=lambda t: t[1]) if probes else None),
    }
    # Only the CANONICAL eval files. A run directory can also hold archived
    # evaluations (`eval_md_eval.<tag>.json`), and those sort AFTER the real
    # one, so a bare glob silently reports the archived result.
    for ev in sorted(q for q in run_dir.glob("eval_md_*.json")
                     if re.fullmatch(r"eval_md_[a-z]+(_\d+)?", q.stem)):
        d = json.loads(ev.read_text(encoding="utf-8"))
        paired = d.get("paired_vs_do_nothing") or {}
        head = paired.get("clean") or paired
        if head.get("n_paired"):
            out["eval"] = {
                "file": ev.name,
                "n_paired": head.get("n_paired"),
                "delta_mean": round(head.get("delta_mean", float("nan")), 3),
                "ci": [round(head.get("delta_ci_low", float("nan")), 3),
                       round(head.get("delta_ci_high", float("nan")), 3)],
                "median": round(head.get("delta_median", float("nan")), 3),
                "win_rate": head.get("win_rate"),
                "sign_test_p": head.get("sign_test_p"),
            }
    return out


#: Suffixes marking an archived run kept only for provenance; a summary that lists
#: an archived run beside a current one invites a comparison across corpora.
_ARCHIVED = ("_wrongcorpus", "_oldcorpus", "_prereward", "_trapcat",
             "_holdcollapse", "_covshift", "_deltaparam", "_stub",
             "_f14_olddemand")


def _is_archived(name: str) -> bool:
    return any(sfx in name for sfx in _ARCHIVED)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", "--network", action="append")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    nets = args.network or ["morganfield"]
    rows = []
    for net in nets:
        for d in sorted((ROOT / "runs" / net).glob("*")):
            if not d.is_dir() or _is_archived(d.name):
                continue
            r = summarize(d)
            if r:
                rows.append(r)

    hdr = (f"{'run':44s} {'steps':>9s} {'clip':>6s} {'jrstd':>6s} {'kl':>7s} "
           f"{'EV':>6s} {'|a|':>5s} {'abort':>6s} {'probe':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        flag = "" if r["healthy_trust_region"] else "  <-- clip > 0.20, NOT evidence about the task"
        print(f"{r['run']:44s} {r['env_steps']:9,d} {r['clip_median']:6.3f} "
              f"{r['joint_ratio_std_median']:6.3f} {r['approx_kl_median']:7.4f} "
              f"{r['ev_median']:6.3f} {r['action_abs_median']:5.3f} "
              f"{r['kl_abort_rate']:6.2f} "
              f"{(r['probe_last'] if r['probe_last'] is not None else float('nan')):+7.2f}{flag}")
        if "eval" in r:
            e = r["eval"]
            # A verdict on the MEAN alone can quote a tail-carried result as a
            # crossing. Name which statistics actually agree.
            win = e["win_rate"] or 0.0
            sp = e["sign_test_p"]
            robust_for = win > 0.5 and sp is not None and sp < 0.05
            robust_against = win < 0.5 and sp is not None and sp < 0.05
            if e["ci"][0] > 0:
                verdict = ("CROSSED (mean and sign test agree)" if robust_for
                           else "crossed on the MEAN only, TAIL-CARRIED"
                           + (" -- sign test is AGAINST" if robust_against else ""))
            elif e["ci"][1] < 0:
                verdict = "not crossed"
            else:
                verdict = "inconclusive (CI spans 0)"
            print(f"{'':44s} EVAL n={e['n_paired']}  delta {e['delta_mean']:+.2f} "
                  f"[{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]  med {e['median']:+.2f}  "
                  f"win {win:.0%}  p={sp:.2g}  -> {verdict}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
