#!/usr/bin/env python3
"""Health and outcome of PPO runs, from ``logs/metrics.jsonl`` and
the run's paired evaluation.

A run can peak and then decay, so the final return scores it on its worst
moment. The table separates entropy collapse (``ent_final < 0.5 x ent_peak``;
UP marks a run that got more exploratory), critic failure
(``explained_variance`` pre/post peak) and a saturated trust region
(``clip_fraction`` median above 0.20, ``approx_kl``, KL-guard stops). A clip
median above 0.20 is not evidence about the task.

Select checkpoints on the ``val`` split, never on ``eval``. The paired result of every
checkpoint scored on ``eval`` (``eval_md_eval*.json``) is printed under its run. The curve
is ``episode_return_mean``; ``return_mean`` is discounted.

Usage:
    python scripts/analysis/run_health.py                    # all runs past --min-steps
    python scripts/analysis/run_health.py --min-steps 0 --run-glob 'runs/<net>/*'
    python scripts/analysis/run_health.py --mechanism        # pre/post-peak split
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import numpy as np

from scripts.paired_stats import headline, verdict_line

#: Above this, PPO is fighting its own trust region every update.
HEALTHY_CLIP_MAX = 0.20


def load_runs(run_glob: str, min_steps: int):
    """Runs as ``(run_dir, update_rows)`` that reached ``min_steps``."""
    out = []
    for f in sorted(glob.glob(os.path.join(run_glob, "logs", "metrics.jsonl"))):
        try:
            rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        except Exception:                                    # noqa: BLE001
            continue
        upd = [r for r in rows if "clip_fraction" in r]
        if upd and upd[-1].get("env_step", 0) >= min_steps:
            out.append((Path(f).parents[1], upd))
    return out


def paired_evals(run_dir: Path) -> list[dict]:
    """The result vs do-nothing of each checkpoint scored on the eval set, by step. The one
    chosen on ``val`` is in ``eval_md_eval_<step>.json``; a val, stress or train eval
    answers a different question."""
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("eval_md_eval*.json")]
    out = [{"checkpoint": Path(d["checkpoint"]).name, "env_step": d.get("checkpoint_env_step"),
            "training_finished": d.get("training_finished"),
            **headline(d.get("paired_vs_do_nothing") or {})} for d in docs]
    return sorted(out, key=lambda e: e["env_step"] or 0)


def summarise(run_dir, rows):
    """One row of the health table."""
    g = lambda k: np.array([x.get(k, np.nan) for x in rows], dtype=float)
    ret, ent = g("episode_return_mean"), g("entropy_joint")
    # no finished episode yet (a short or young run): peak at the last update
    pk = int(np.nanargmax(ret)) if np.isfinite(ret).any() else len(rows) - 1
    stops = np.array([x.get("kl_early_stop_epoch", -1) for x in rows])
    return dict(
        net=run_dir.parent.name, run=run_dir.name, n=len(rows),
        final=ret[-1], peak=ret[pk], peak_frac=pk / max(len(rows) - 1, 1),
        decay=ret[-1] - ret[pk],
        len_final=g("episode_length_mean")[-1],
        ent_peak=ent[pk], ent_final=ent[-1],
        clip_med=float(np.nanmedian(g("clip_fraction"))),
        kl_med=float(np.nanmedian(g("approx_kl"))),
        kl_max=float(np.nanmax(g("approx_kl"))),
        ev_final=g("explained_variance")[-1],
        value_std=float(np.nanmedian(g("value_std"))),
        kl_stop_pct=100.0 * float((stops >= 0).mean()),
        coverage=rows[-1].get("scenario_coverage", float("nan")),
        evals=paired_evals(run_dir),
        peak_idx=pk,
    )


def print_table(recs):
    print(f"{'run':34s} {'final':>8} {'peak':>8} {'@frac':>6} {'decay':>8} "
          f"{'lenF':>6} {'clipMed':>8} {'klMed':>7} {'klStop':>7} {'EV':>6} {'vStd':>7} {'cov':>5}")
    for d in recs:
        flag = "  <-- clip" if d["clip_med"] > HEALTHY_CLIP_MAX else ""
        print(f"{d['run']:34s} {d['final']:8.1f} {d['peak']:8.1f} {d['peak_frac']:6.2f} "
              f"{d['decay']:8.1f} {d['len_final']:6.1f} "
              f"{d['clip_med']:8.2f} {d['kl_med']:7.3f} {d['kl_stop_pct']:6.0f}% "
              f"{d['ev_final']:6.2f} {d['value_std']:7.1f} {d['coverage']:5.2f}{flag}")
        for e in d["evals"]:
            state = {True: "", False: ", RUN NOT FINISHED"}.get(e["training_finished"], ", old file: finish not recorded")
            print(f"{'':34s} EVAL {e['checkpoint']} (step {e['env_step']}{state})  {verdict_line(e)}")


def print_mechanism(runs, recs):
    """Pre-peak vs post-peak: the split that tests the entropy and critic explanations."""
    print(f"\n{'run':34s} {'entropy pk->end':>18} {'klStop pre/post':>16} "
          f"{'clip pre/post':>14} {'EV pre/post':>13}")
    by = {r["run"]: r for r in recs}
    for run_dir, rows, _ in runs:
        d = by.get(run_dir.name)
        if d is None or d["peak_idx"] >= len(rows) - 1:
            continue
        pre, post = rows[:d["peak_idx"] + 1], rows[d["peak_idx"] + 1:]
        m = lambda seg, k: float(np.nanmean([x.get(k, np.nan) for x in seg]))
        ks = lambda seg: 100.0 * np.mean([x.get("kl_early_stop_epoch", -1) >= 0 for x in seg])
        arrow = "UP" if d["ent_final"] > d["ent_peak"] else "  "
        print(f"{d['run']:34s} {d['ent_peak']:7.2f} ->{d['ent_final']:7.2f} {arrow} "
              f"{ks(pre):6.0f}%/{ks(post):5.0f}% {m(pre,'clip_fraction'):6.2f}/{m(post,'clip_fraction'):6.2f} "
              f"{m(pre,'explained_variance'):6.2f}/{m(post,'explained_variance'):5.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-glob", default="runs/*/*")
    ap.add_argument("--min-steps", type=int, default=900_000,
                    help="only audit runs that reached this many env steps")
    ap.add_argument("--mechanism", action="store_true",
                    help="also print the pre-peak vs post-peak split")
    ap.add_argument("--json", default=None, help="also write the table rows here")
    args = ap.parse_args(argv)

    runs = load_runs(args.run_glob, args.min_steps)
    if not runs:
        print(f"no runs matching {args.run_glob} reached {args.min_steps:,} steps")
        return 1
    recs = sorted((summarise(*r) for r in runs), key=lambda d: (d["net"], d["run"]))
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
              "checkpoints on the val split, not by the curve.")
    if args.json:
        Path(args.json).write_text(json.dumps(recs, indent=1, default=float), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
