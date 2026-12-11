"""
Wildfire scenario generator: one fire per scenario through the impact chain.

hazard -> exposure -> damage -> response, in ``wds/fire/chain.py`` (see
``docs/fire_impact_chain.md``): the fire's minimum travel time over the real fuels,
terrain and buildings under an hourly wind record; services exposed along pipe catchments; lost
structures leave meter-limited leaks and stop consuming; pumps lose power near
the front; engines draw the ISO needed fire flow. Each scenario's fire is a
``mode: profile`` fire-flow profile plus ``fire.impacts`` that the env applies each step.
Pressure collapse, curtailment and remote-node losses are emergent in EPANET.

Everything comes from the network's ``scenario_config.yaml``, each parameter
marked SOURCED or ASSUMPTION. ``generation.stress_overrides`` replaces
``fire`` keys for the stress split only.

Writes per split ``scenarios.jsonl``, ``fire_manifest.csv`` and
``scenario_severity.json`` (stamped with the split's ``corpus_hash``), and
``corpus.json``: the config hash, the library versions and each split's hash.

    python scripts/data/generate_scenarios.py --config data/networks/morganfield/scenario_config.yaml
"""
from __future__ import annotations


# --- repo-root bootstrap -------------------------------------------------
# Pin this repo's root first so a pip-installed checkout cannot shadow scripts/wds/rl.
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# -------------------------------------------------------------------------

import os
import platform

# One BLAS thread per worker process, or N workers x N threads oversubscribe the cores.
# Must be set before numpy is imported; setdefault lets the caller override.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
# AVX-512 kernels (OpenBLAS's dot in building areas, numpy's exp/log/power) round differently
# and move fires by a pixel: one SIMD path on every x86 machine keeps the corpus a function of
# the config alone. shortcut: Haswell kernels need AVX2; unset it on an x86 CPU without AVX2.
if platform.machine().lower() in ("x86_64", "amd64"):
    os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512_ICL AVX512_SPR")
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse
import copy
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import yaml

from wds.scenarios.library import load_scenarios, scenario_list_hash
from wds.scenarios.scenario_spec import ScenarioSpec, canonical_json

#: split -> seed offset; ids and seeds of a split never depend on the others' sizes
SPLIT_SEED_OFFSET = {"train": 0, "eval": 10000, "stress": 20000}


def main() -> None:
    parser = argparse.ArgumentParser(description="Wildfire scenarios through the impact chain.")
    parser.add_argument("--config", required=True, help="data/networks/<name>/scenario_config.yaml")
    parser.add_argument("--output-dir", default=None,
                        help="default: data/networks/<name>/scenarios for the INP's network")
    parser.add_argument("--workers", type=int, default=None, help="default: by CPU and memory; 1 = serial")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    from wds.paths import ROOT, _guard_network_path, network_name_from_inp
    inp_path = ROOT / cfg["inp_path"]       # repo-relative, whatever the working directory
    if not inp_path.exists():
        raise FileNotFoundError(f"INP not found: {inp_path}")

    # Network pin: reject foreign INPs and foreign data/networks/ output dirs.
    net = network_name_from_inp(inp_path)
    out_root = Path(args.output_dir or ROOT / "data" / "networks" / net / "scenarios")
    _guard_network_path(out_root, "--output-dir")

    import wntr
    from wds.fire.chain import load_geometry
    junctions = list(wntr.network.WaterNetworkModel(str(inp_path)).junction_name_list)
    consumers = consumer_junctions(junctions)
    if not consumers:
        raise ValueError(f"{inp_path.stem}: no consumer (J-*) junctions; refusing to put "
                         "fires on assembly flanges")
    geometry = load_geometry(inp_path, consumers)
    print(f"[*] {inp_path.name}: fire sites are the {len(consumers)} consumer (J-*) junctions of {len(junctions)}")

    from scripts.common import resolve_num_workers
    workers = resolve_num_workers(args.workers, mem_per_worker_mb=1500)    # a stress fire's hourly graphs peak ~1.5 GB
    gen, ep = cfg["generation"], cfg["episode"]
    stamp = {"config_hash": config_hash(cfg),
             "generated_with": {"python": platform.python_version(), "numpy": np.__version__,
                                "wntr": wntr.__version__},
             "splits": {}}
    for split, offset in SPLIT_SEED_OFFSET.items():
        count = int(gen[f"n_{split}"])
        if count <= 0:
            continue
        fire_cfg = copy.deepcopy(cfg["fire"])
        if split == "stress":
            _deep_update(fire_cfg, gen.get("stress_overrides") or {})
        print(f"[*] {split}: {count} scenarios (workers={workers})")
        rows = _build_split(split=split, count=count, base_seed=int(gen["seed"]) + offset,
                            dt_minutes=int(ep["dt_minutes"]), horizon_steps=int(ep["horizon_steps"]),
                            geometry=geometry, land=_landscape(inp_path.parent, fire_cfg["chain"]["landscape"]),
                            fire_cfg=fire_cfg, workers=workers)
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        (split_dir / "scenarios.jsonl").write_text("".join(line + "\n" for line, _ in rows))
        manifest = [m for _, m in rows]
        with (split_dir / "fire_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
            w.writeheader()
            w.writerows(manifest)
        for t in sorted({m["tier"] for m in manifest}):
            peaks = [m["peak_fire_demand_lps"] for m in manifest if m["tier"] == t]
            print(f"    tier {t}: {len(peaks)} ({100 * len(peaks) / count:.1f}%), "
                  f"median peak draw {np.median(peaks):.0f} L/s")
        stamp["splits"][split] = {"n": count, "corpus_hash": _write_severity(split_dir, inp_path, net, split)}
    (out_root / "corpus.json").write_text(json.dumps(stamp, indent=1, sort_keys=True) + "\n")
    print(f"\nOK: wrote scenarios to {out_root}")


def config_hash(cfg: Dict[str, Any]) -> str:
    """Hash of the parsed config, so comments and layout do not count."""
    return "sha256:" + hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


def _write_severity(split_dir: Path, inp_path: Path, net: str, split: str) -> str:
    """``scenario_severity.json`` for the split just written; returns its corpus hash.

    Severity is a pure function of the scenarios, so it is written with them and
    stamped: a reader joins it only to the corpus it came from.
    """
    from wds.scenarios.severity import conveyance_labels

    specs = load_scenarios(split_dir)
    # margin 1.0: the only value at which `conveyance_limited` is a certificate
    out = conveyance_labels(specs, inp_path, margin=1.0)
    out.update(network=net, split=split, n_scenarios=len(specs), corpus_hash=scenario_list_hash(specs))
    (split_dir / "scenario_severity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    n_lim = sum(1 for r in out["scenarios"].values() if r["conveyance_limited"])
    print(f"    severity: {n_lim} conveyance-limited of {len(specs)}")
    return out["corpus_hash"]


def consumer_junctions(junction_ids: Iterable[str]) -> List[str]:
    """The consumer (``J-*``) junctions: the only fire and leak sites.

    Must agree with ``scripts.eps.real_junctions``. Everything else is an
    assembly flange or installer split node. Do not replace the prefix test
    with an elevation or demand test: flanges sit at ordinary elevations and
    carry length-allocated demand.
    """
    return [j for j in junction_ids if str(j).startswith("J-")]


def _landscape(net_dir: Path, lc: Dict[str, Any]):
    """The network's landscape, as ``fire.chain.landscape`` configures it."""
    from wds.fire.landscape import load_landscape
    return load_landscape(net_dir / lc["dir"], cropland_as=lc["cropland_as"], max_gap_m=float(lc["max_gap_m"]),
                          fire_resistant=float(lc["fire_resistant"]), cell_m=float(lc["cell_m"]),
                          crop_fuels=lc.get("crop_fuels"))


def _deep_update(base: Dict[str, Any], over: Dict[str, Any]) -> None:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


# The pool initializer stashes the shared state once per worker, not per task.
_STATE: Dict[str, Any] = {}


def _init_worker(state: Dict[str, Any]) -> None:
    _STATE.update(state)


def _build_indexed(idx: int) -> Tuple[str, dict]:
    return _build_one(idx=idx, **_STATE)


def _build_split(*, count: int, workers: int, **state) -> List[Tuple[str, dict]]:
    state["fire_cfg"]["chain"]["tiers"] = {int(k): v for k, v in state["fire_cfg"]["chain"]["tiers"].items()}
    if workers <= 1 or count <= 1:
        return [_build_one(idx=i, **state) for i in range(count)]
    # Specs are large to unpickle, so ~2 chunks per worker (floor 32).
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(state,)) as pool:
        return list(pool.map(_build_indexed, range(count), chunksize=max(32, count // (workers * 2))))


def _build_one(*, idx: int, split: str, base_seed: int, dt_minutes: int, horizon_steps: int,
               geometry, land, fire_cfg: Dict[str, Any]) -> Tuple[str, dict]:
    """One scenario: the tier (fire-danger class), then one fire through the chain.
    Returns its canonical JSONL line and its manifest row.

    Pure function of (idx, read-only state), so serial and parallel runs agree.
    """
    from wds.fire.chain import build_chain_fire

    scenario_id = f"{split}_{idx:05d}"
    seed = base_seed + idx
    rng = np.random.default_rng(seed)
    p = np.asarray(fire_cfg["tier_distribution"], dtype=float)
    tier = int(rng.choice(np.arange(1, p.size + 1), p=p / p.sum()))
    out = build_chain_fire(rng, fire_cfg["chain"], tier, geometry, land, horizon_steps, dt_minutes)
    meta = out["metadata"]
    spec = ScenarioSpec(
        scenario_id=scenario_id, seed=seed, dt_minutes=dt_minutes, horizon_steps=horizon_steps,
        demand={"type": "none"},
        fire={"mode": "profile", "bursts": out["bursts"], "impacts": out["impacts"], "metadata": meta},
        controls={"disable_epanet_controls": True},
    )
    # canonicalised here, in the workers: it is the serial bottleneck at dt = 5
    spec = replace(spec, scenario_hash=spec.hash())
    row = {"scenario_id": scenario_id, "seed": seed,
           **{k: v for k, v in meta.items() if not isinstance(v, dict)}, **meta["hazard"]}
    return canonical_json(spec.to_dict(include_hash=True)), row


if __name__ == "__main__":
    main()
