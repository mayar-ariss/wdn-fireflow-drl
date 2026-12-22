"""Per-scenario do-nothing baselines + rescuable labels over a train corpus.

  1. Do-nothing over every train scenario -> ``dn_return``.
  2. ``static_posture`` of ``eval_baselines.py`` over the do-nothing deaths -> ``rescuable`` (do-nothing died and the
     posture ran the full horizon), used for the trainer's oversampling. A PDA
     solver failure is undecidable: neither a death nor a rescue.

Optional: only a config that sets ``scenarios.sampling`` reads the labels.
Writes ``scenarios/train/scenario_labels.json`` next to the corpus so they travel
together, stamped with the corpus hash and what decides survival (``label_stamp``):
the trainer refuses labels made for another corpus, model, catalog or collapse rule. Roughly an hour per network at 4 workers; run once per corpus.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # repo root first on sys.path

from scripts.eval_baselines import evaluate_policy  # noqa: E402
from scripts.paired_stats import survived  # noqa: E402
from scripts.provenance import label_stamp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the network's training config")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    from scripts.common import load_config
    from wds.envs.catalog import POSTURE_DELTA_M
    from wds.paths import network_name_from_config, resolve_scenario_path
    from wds.scenarios.library import load_scenarios, scenario_list_hash

    cfg = load_config(args.config)
    net = network_name_from_config(cfg)
    path = resolve_scenario_path(cfg, "train")
    scenarios = load_scenarios(path)

    print(f"{net}: {len(scenarios)} train scenarios, posture delta {POSTURE_DELTA_M:+.1f} m, {path}")
    dn = {r["scenario_id"]: r for r in evaluate_policy(cfg, "do_nothing", scenarios, args.workers)}
    # a solver failure is undecidable (None): neither a death nor a rescue
    deaths = [s for s in scenarios if survived(dn[s.scenario_id]) is False]
    print(f"  do-nothing deaths: {len(deaths)}")
    posture = evaluate_policy(cfg, "static_posture", deaths, args.workers) if deaths else []
    died, rescued = {s.scenario_id for s in deaths}, {r["scenario_id"] for r in posture if survived(r)}

    labels = {}
    for s in scenarios:
        sid = s.scenario_id
        labels[sid] = {
            "tier": int(((s.fire or {}).get("metadata") or {}).get("tier", 0)),
            "dn_return": dn[sid]["episode_return"],
            "died": sid in died,
            "rescuable": sid in rescued,
        }
    (path.parent / "scenario_labels.json").write_text(
        json.dumps({"corpus_hash": scenario_list_hash(scenarios), "made_with": label_stamp(cfg), "scenarios": labels}))
    n_resc = sum(1 for v in labels.values() if v["rescuable"])
    n_t3 = sum(1 for v in labels.values() if v["tier"] == 3)
    print(f"  labels: {len(deaths)} deaths, {n_resc} rescuable at {POSTURE_DELTA_M:+.1f} m, {n_t3} tier-3")
    print(f"OK {net}: wrote scenario_labels.json under {path.parent}")


if __name__ == "__main__":
    main()
