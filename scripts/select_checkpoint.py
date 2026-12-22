#!/usr/bin/env python3
"""Choose a run's checkpoint on the ``val`` split: the lowest mean band deficit.

Every checkpoint is scored by ``eval_policy.py`` on the same val days; a day a solver failure
cuts short counts its missing steps at the cap. Writes ``chosen_checkpoint.json`` to the run dir.
Report the chosen one on ``eval`` once: the best of several scores is biased high.

Usage:
    python scripts/select_checkpoint.py --run-dir runs/<net>/<run>
    python scripts/select_checkpoint.py --run-dir runs/<net>/<run> --checkpoints step_500000.pkl,final.pkl

Any other option goes to ``eval_policy.py`` (``--num-workers``, ``--force``, ``--baseline``).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import argparse
import json

import numpy as np

from scripts import eval_policy


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoints", default="", help="comma-separated names; default: every checkpoint of the run")
    args, extra = ap.parse_known_args(argv)

    run_dir = Path(args.run_dir).resolve()
    names = args.checkpoints.split(",") if args.checkpoints else [p.name for p in (run_dir / "checkpoints").glob("*.pkl")]
    if not names:
        raise FileNotFoundError(f"no checkpoints in {run_dir}")
    # val's own bar gives the verdict against do-nothing; the choice does not need it
    bar = run_dir.parent / "baselines_val" / "baseline_results_md_full.json"
    scores = []
    for name in names:
        doc = json.loads(eval_policy.main(["--run-dir", str(run_dir), "--scenario-set", "val", "--checkpoint", name,
                                           "--baseline", str(bar), *extra]).read_text(encoding="utf-8"))
        scores.append({"checkpoint": name, "env_step": doc["checkpoint_env_step"],
                       "band_deficit_horizon": float(np.mean([r["band_deficit_horizon"] for r in doc["per_episode"]]))})
    scores.sort(key=lambda s: (s["band_deficit_horizon"], s["env_step"]))
    out = run_dir / "chosen_checkpoint.json"
    out.write_text(json.dumps({"chosen": scores[0]["checkpoint"], "scenario_corpus_hash": doc["scenario_corpus_hash"],
                               "n_days": len(doc["per_episode"]), "training_finished": doc["training_finished"],
                               "scores": scores}, indent=1), encoding="utf-8")
    print(f"mean band deficit on {len(doc['per_episode'])} val days (lower is better):")
    for s in scores:
        print(f"  {s['band_deficit_horizon']:8.3f} m  {s['checkpoint']}")
    print(f"chosen: {scores[0]['checkpoint']} -> {out}\nnext, once: python scripts/eval_policy.py --run-dir {run_dir} "
          f"--checkpoint {scores[0]['checkpoint']}")


if __name__ == "__main__":
    main()
