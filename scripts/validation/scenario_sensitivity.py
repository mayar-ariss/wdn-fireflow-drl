#!/usr/bin/env python3
"""One-at-a-time sensitivity of do-nothing collapse to the scenario ASSUMPTIONs.

Each arm regenerates ``--n`` training-distribution fires on the stress seeds
with one ``fire.chain`` key of ``scenario_config.yaml`` changed, runs
do-nothing on them (``eval_baselines.py`` under ``--config``) and reports collapse,
clean days and the change in collapse against the base arm, paired by
scenario, with a bootstrap 95 % interval.

Usage:
    python scripts/validation/scenario_sensitivity.py --network <net> --config <training config> --out runs/<net>/sensitivity
    python scripts/validation/scenario_sensitivity.py --network <net> --config <training config> --out /tmp/s --n 20 --arms base,engines_3
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import copy
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from scripts import ROOT
from scripts.common import load_config
from scripts.paired_stats import survived

# one key per arm, replacing that key of `fire.chain`; brackets around each
# ASSUMPTION's configured value (SOURCED keys are not swept)
ARMS = {
    "base": {},
    "loss_0.05": {"damage": {"structure_loss_prob": 0.05}},
    "loss_0.2": {"damage": {"structure_loss_prob": 0.2}},
    "loss_0.3": {"damage": {"structure_loss_prob": 0.3}},
    "burn_short": {"damage": {"structure_burn_hours": [0.25, 1.0]}},
    "burn_long": {"damage": {"structure_burn_hours": [1.0, 4.0]}},
    "iso_fast": {"damage": {"isolation_delay_hours": [0.5, 2.0]}},
    "iso_slow": {"damage": {"isolation_delay_hours": [8.0, 16.0]}},
    "pbuf_50": {"damage": {"power_loss_buffer_m": 50.0}},
    "pbuf_300": {"damage": {"power_loss_buffer_m": 300.0}},
    "restore_fast": {"damage": {"power_restore_hours": [2.0, 8.0]}},
    "restore_slow": {"damage": {"power_restore_hours": [12.0, 48.0]}},
    "engines_3": {"response": {"engines": [3, 3]}},       # a range, so the draw sequence is kept
    "engines_24": {"response": {"engines": [3, 24]}},
    "site_short": {"response": {"site_hours": [0.5, 1.5]}},
    "site_long": {"response": {"site_hours": [2.0, 6.0]}},
    "spread_short": {"spread_duration_hours": [1.0, 4.0]},
    "spread_long": {"spread_duration_hours": [4.0, 12.0]},
    "ibuf_1000": {"ignition_buffer_m": 1000.0},
    "ibuf_4000": {"ignition_buffer_m": 4000.0},
    "ign_afternoon": {"ignition_hours": [10.0, 18.0]},
    "crop_none": {"landscape": {"cropland_as": None, "crop_fuels": None}},
    "crops_uniform": {"landscape": {"crop_fuels": None}},     # every field as cropland_as
    "gap_15": {"landscape": {"max_gap_m": 15.0}},
    "gap_50": {"landscape": {"max_gap_m": 50.0}},
    "resistant_0.3": {"landscape": {"fire_resistant": 0.3}},
    "wind_x0.75": "wind", "wind_x1.25": "wind",            # every tier's range scaled
}


def _override(name: str, base: dict) -> dict:
    ov = ARMS[name]
    if ov == "wind":
        f = float(name.split("x")[1])
        ov = {"tiers": {k: {"wind_20ft_m_s": [round(f * w, 2) for w in v["wind_20ft_m_s"]]}
                        for k, v in base["fire"]["chain"]["tiers"].items()}}
    return ov


def _run(name: str, base: dict, out: Path, n: int, workers: int, config: str) -> str:
    cfg = copy.deepcopy(base)
    ov = _override(name, base)
    cfg["generation"].update(n_train=0, n_val=0, n_eval=0, n_stress=n, stress_overrides={"chain": ov} if ov else {})
    (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    py = sys.executable
    with open(out / f"{name}.log", "w") as log:
        subprocess.run([py, "scripts/data/generate_scenarios.py", "--config", str(out / f"{name}.yaml"),
                        "--output-dir", str(out / name), "--workers", str(workers)], cwd=ROOT, check=True, stdout=log, stderr=log)
        subprocess.run([py, "scripts/eval_baselines.py", "--config", config,
                        "--scenarios-path", str(out / name / "stress" / "scenarios.jsonl"),
                        "--output-dir", str(out / f"dn_{name}"), "--num-workers", str(workers)],
                       cwd=ROOT, check=True, stdout=log, stderr=log)
    return name


def _load(out: Path, name: str) -> pd.DataFrame:
    rows = json.loads((out / f"dn_{name}" / "baseline_results_md_full.json").read_text())[
        "policies"]["do_nothing"]["episode_details"]
    x = pd.DataFrame(rows).set_index("scenario_id")
    x["alive"] = [survived(r) for r in rows]        # None: solver failure, excluded
    return x[x.alive.notna()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--network", required=True, help="the data/networks/<net>/ to sweep")
    ap.add_argument("--config", required=True, help="training config whose env scores do-nothing")
    ap.add_argument("--out", required=True, help="working directory for configs, corpora and results")
    ap.add_argument("--n", type=int, default=200, help="fires per arm")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset; base is always run")
    ap.add_argument("--jobs", type=int, default=2, help="arms run at once")
    ap.add_argument("--workers", type=int, default=4, help="workers per arm; a fire being generated can take 1.5 GB")
    a = ap.parse_args(argv)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    net = ROOT / "data" / "networks" / a.network
    base = load_config(net / "scenario_config.yaml")
    names = ["base"] + [s for s in a.arms.split(",") if s and s != "base"]
    unknown = set(names) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")
    with ThreadPoolExecutor(a.jobs) as ex:
        for done in ex.map(lambda nm: _run(nm, base, out, a.n, a.workers, str(Path(a.config).resolve())), names):
            print(f"  {done} done", flush=True)

    rng = np.random.default_rng(0)
    b = _load(out, "base")
    rows = []
    for name in names:
        x = _load(out, name)
        j = b[["alive"]].join(x[["alive"]].rename(columns={"alive": "arm"}), how="inner")
        d = (~j.arm.astype(bool)).to_numpy(float) - (~j.alive.astype(bool)).to_numpy(float)
        boot = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(4000)]
        rows.append({"arm": name, "override": json.dumps(_override(name, base)), "n": len(x),
                     "collapse": (~x.alive.astype(bool)).mean(), "clean": x.zero_violation_day.mean(),
                     "d_collapse": d.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "sensitivity.csv", index=False)
    print(t.drop(columns="override").to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
