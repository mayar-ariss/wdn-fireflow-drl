#!/usr/bin/env python3
"""Optimiser-health audit of completed PPO runs, from ``logs/metrics.jsonl``.

WHY THIS EXISTS. A run can peak and then decay, with the peak landing anywhere
in training, so reading the final return scores a run on its worst moment. The
table separates three candidate causes:

  * entropy collapse: ``ent_final < 0.5 x ent_peak`` together with a decay
    (``--mechanism`` prints both; UP marks a run that got MORE exploratory).
  * critic failure: ``explained_variance`` before and after the peak
    (``--mechanism``); if it improves, the value function is the healthy part.
  * a SATURATED TRUST REGION: ``clip_fraction`` medians above a healthy
    0.10-0.20, ``approx_kl`` against ``target_kl``, and how often the KL guard
    stops an update.

The usual driver is the return distribution, not exploration: a live step pays
a bounded income while an early death pays the absorbing charge for every
remaining step, so episode returns are bimodal and ``value_std`` is large.
Per-batch advantage normalisation then lets one early death dominate the
rollout it lands in, and ``n_epochs`` x minibatches takes many gradient steps
on that batch.

READ ``peak_frac`` FIRST. A fixed step budget is the wrong stopping rule whenever
peaks are spread; select checkpoints by an eval sweep, never by the curve
(``episode_return_mean``, not ``return_mean`` — the latter is the GAMMA-DISCOUNTED
rollout return and reads low).

Usage:
    python scripts/analysis/run_health.py                    # all completed runs
    python scripts/analysis/run_health.py --min-steps 300000
    python scripts/analysis/run_health.py --run-glob 'runs/morganfield/*'
    python scripts/analysis/run_health.py --mechanism        # pre/post-peak split
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import glob
import json
import os
from typing import Dict, Optional

import numpy as np

from scripts.common import NETWORKS


def resolve_bars(explicit: str = "") -> Dict[str, Optional[float]]:
    """Live do-nothing bars, read from each network's current ``baselines_md``.

    Bars are reward-generation specific, so they are read from the baseline
    files (re-measured whenever the reward is) and never hard-coded. A network
    with no baseline file gets ``None``: its ">bar" column is reported as
    unavailable rather than scored against a bar from another reward.
    """
    bars, missing = {}, []
    for net in sorted(NETWORKS):
        p = Path("runs") / net / "baselines_md" / "baseline_results_md_full.json"
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            bars[net] = float(doc["policies"]["do_nothing"]["return_mean_all"])
        except Exception:                                    # noqa: BLE001
            bars[net] = None
            missing.append(net)
    for kv in filter(None, explicit.split(",")):
        k, v = kv.split("=")
        bars[k.strip()] = float(v)
        if k.strip() in missing:
            missing.remove(k.strip())
    if missing:
        print(f"WARNING: no baseline for {', '.join(missing)} — bar unavailable, "
              f"the '>bar' column reads n/a (pass --bars net=value to set one).")
    return bars


#: Above this, PPO is fighting its own trust region every update.
HEALTHY_CLIP_MAX = 0.20


def load_runs(run_glob: str, min_steps: int):
    """Completed runs as ``(network, run_name, rows)``, newest metrics last."""
    out = []
    for f in sorted(glob.glob(os.path.join(run_glob, "logs", "metrics.jsonl"))):
        parts = f.replace("\\", "/").split("/")
        try:
            net, run = parts[-4], parts[-3]
            rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        except Exception:                                    # noqa: BLE001
            continue
        if rows and rows[-1].get("env_step", 0) >= min_steps:
            out.append((net, run, rows))
    return out


def summarise(net, run, rows, bars):
    """One row of the health table."""
    g = lambda k: np.array([x.get(k, np.nan) for x in rows], dtype=float)
    ret, ent = g("episode_return_mean"), g("entropy_joint")
    bar = bars.get(net)
    pk = int(np.nanargmax(ret))
    stops = np.array([x.get("kl_early_stop_epoch", -1) for x in rows])
    return dict(
        net=net, run=run, n=len(rows), bar=bar,
        final=ret[-1], peak=ret[pk], peak_frac=pk / max(len(rows) - 1, 1),
        decay=ret[-1] - ret[pk],
        rows_above=None if bar is None else int(np.nansum(ret > bar)),
        len_final=g("episode_length_mean")[-1],
        ent_peak=ent[pk], ent_final=ent[-1],
        clip_med=float(np.nanmedian(g("clip_fraction"))),
        kl_med=float(np.nanmedian(g("approx_kl"))),
        kl_max=float(np.nanmax(g("approx_kl"))),
        ev_final=g("explained_variance")[-1],
        value_std=float(np.nanmedian(g("value_std"))),
        kl_stop_pct=100.0 * float((stops >= 0).mean()),
        coverage=rows[-1].get("scenario_coverage", float("nan")),
        peak_idx=pk,
    )


def print_table(recs):
    print(f"{'run':34s} {'final':>8} {'peak':>8} {'@frac':>6} {'decay':>8} {'>bar':>8} "
          f"{'lenF':>6} {'clipMed':>8} {'klMed':>7} {'klStop':>7} {'EV':>6} {'vStd':>7} {'cov':>5}")
    for d in recs:
        flag = "  <-- clip" if d["clip_med"] > HEALTHY_CLIP_MAX else ""
        above = "n/a" if d["rows_above"] is None else d["rows_above"]
        print(f"{d['run']:34s} {d['final']:8.1f} {d['peak']:8.1f} {d['peak_frac']:6.2f} "
              f"{d['decay']:8.1f} {above:>4}/{d['n']:<3d} {d['len_final']:6.1f} "
              f"{d['clip_med']:8.2f} {d['kl_med']:7.3f} {d['kl_stop_pct']:6.0f}% "
              f"{d['ev_final']:6.2f} {d['value_std']:7.1f} {d['coverage']:5.2f}{flag}")


def print_mechanism(runs, recs):
    """Pre-peak vs post-peak: the split that tests the entropy and critic explanations."""
    print(f"\n{'run':34s} {'entropy pk->end':>18} {'klStop pre/post':>16} "
          f"{'clip pre/post':>14} {'EV pre/post':>13}")
    by = {r["run"]: r for r in recs}
    for net, run, rows in runs:
        d = by.get(run)
        if d is None or d["peak_idx"] >= len(rows) - 1:
            continue
        pre, post = rows[:d["peak_idx"] + 1], rows[d["peak_idx"] + 1:]
        m = lambda seg, k: float(np.nanmean([x.get(k, np.nan) for x in seg]))
        ks = lambda seg: 100.0 * np.mean([x.get("kl_early_stop_epoch", -1) >= 0 for x in seg])
        arrow = "UP" if d["ent_final"] > d["ent_peak"] else "  "
        print(f"{run:34s} {d['ent_peak']:7.2f} ->{d['ent_final']:7.2f} {arrow} "
              f"{ks(pre):6.0f}%/{ks(post):5.0f}% {m(pre,'clip_fraction'):6.2f}/{m(post,'clip_fraction'):6.2f} "
              f"{m(pre,'explained_variance'):6.2f}/{m(post,'explained_variance'):5.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-glob", default="runs/*/*")
    ap.add_argument("--min-steps", type=int, default=900_000,
                    help="only audit runs that reached this many env steps")
    ap.add_argument("--mechanism", action="store_true",
                    help="also print the pre-peak vs post-peak split")
    ap.add_argument("--bars", default="",
                    help="net=value,... overriding the LIVE bars read from "
                         "runs/<net>/baselines_md (bars are reward-generation specific)")
    args = ap.parse_args(argv)

    bars = resolve_bars(args.bars)
    print("bars in use: " + "   ".join(
        f"{k} {'unavailable' if v is None else format(v, '+.1f')}" for k, v in sorted(bars.items())))

    runs = load_runs(args.run_glob, args.min_steps)
    if not runs:
        print(f"no runs matching {args.run_glob} reached {args.min_steps:,} steps")
        return 1
    recs = sorted((summarise(n, r, rows, bars) for n, r, rows in runs),
                  key=lambda d: (d["net"], d["run"]))
    print_table(recs)
    if args.mechanism:
        print_mechanism(runs, recs)

    sick = [d for d in recs if d["clip_med"] > HEALTHY_CLIP_MAX]
    decayed = [d for d in recs if d["decay"] < -20.0]
    print(f"\n{len(sick)}/{len(recs)} runs above the healthy clip_fraction ceiling "
          f"({HEALTHY_CLIP_MAX}); {len(decayed)}/{len(recs)} decayed more than 20 "
          f"points from their peak.")
    if decayed:
        print("A fixed step budget is the wrong stopping rule here — select "
              "checkpoints by eval sweep, not by the curve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
