"""Fire dashboard: every simulated wildfire in a scenario corpus, on one page.

Writes ``runs/fire_dashboard/index.html`` (this folder's page) and ``fires.js``
(the fires per split, their burn scars, the fuel map and the network). Open the
page in a browser; no server is needed.

Each fire is replayed on the landscape from its stored hazard (``replay_fire``)
and checked against the corpus: the junctions reached and the fire draw must match.
Its scar is the step each pixel burns, cropped to what burns by midnight. Rasters
are zlib-compressed; the page inflates them with the browser's DecompressionStream.

    python figures/fire_dashboard/make_dashboard.py --config data/networks/<net>/scenario_config.yaml
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import shutil
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # repo root first on sys.path

from scripts.data.generate_scenarios import SPLIT_SEED_OFFSET, _deep_update, _landscape  # noqa: E402
from scripts.common import load_config, resolve_num_workers  # noqa: E402
from wds.fire.chain import _step_at, hydrant_junctions, load_geometry, meter_coef_si, replay_fire  # noqa: E402
from wds.fire.fuel_models import fuel_model  # noqa: E402
from wds.fire.landscape import BUILDING  # noqa: E402
from wds.paths import network_name_from_inp  # noqa: E402

HERE = Path(__file__).resolve().parent
COLS = ["id", "tier", "fuel", "wind", "heading", "x", "y", "t0", "tstop", "area", "bldgs",
        "reach", "sites_n", "engines", "peak", "lost", "pumps_n", "attempts",
        "reached", "sites", "leaks", "pumps", "bb", "winds", "heads", "scar"]
#: fuel map classes, drawn in this order of the page's palette
CLASSES = ["Water", "Cropland", "Built-up, not burning", "Mostly roof", "Grass", "Shrub", "Timber litter", "Barren",
           "Cropland, lighter fuel", "Cropland, not burning"]
NOT_BURNED = 65535


def fuel_classes(land, cover: np.ndarray, crop_fuel: int) -> np.ndarray:
    """Each pixel's CLASSES index; cropland where most of it is WorldCover cropland, split
    by whether it burns as ``crop_fuel``, another fuel or not at all."""
    f = land.fuel
    (H, W), k = f.shape, cover.shape[0] // f.shape[0]
    cover = np.where((cover[:H * k, :W * k].reshape(H, k, W, k) == 40).mean(axis=(1, 3)) >= 0.5, 40, 0)
    out = np.full(f.shape, 7, dtype=np.uint8)
    for k, mask in [(0, f == 98), (2, f == 91), (4, (f >= 101) & (f < 140)), (5, (f >= 140) & (f < 160)),
                    (6, f >= 160), (9, (cover == 40) & (f < 100) & (f != BUILDING)), (8, (cover == 40) & (f >= 100)),
                    (1, (cover == 40) & (f == crop_fuel)), (3, f == BUILDING)]:
        out[mask] = k
    return out


def pack(a: np.ndarray) -> str:
    """Little-endian bytes, zlib-compressed, base64."""
    raw = np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()
    return base64.b64encode(zlib.compress(raw, 6)).decode()


_W: dict = {}


def _init(state):
    _W.update(state)
    _W["land"] = _landscape(ROOT / Path(state["cfg"]["inp_path"]).parent, state["chain"]["landscape"])


def scenario_row(line: str) -> tuple:
    """One scenario as a COLS row, and whether its replayed reach disagrees with the corpus."""
    s = json.loads(line)
    w, land, geo, chain = _W, _W["land"], _W["geo"], _W["chain"]
    dt_s, horizon, lo = w["dt_s"], w["horizon"], w["lo"]
    horizon_s = horizon * dt_s
    meta = s["fire"]["metadata"]
    hz = meta["hazard"]
    fire = replay_fire(chain, land, hz)
    first = np.minimum.reduceat(fire.arrival_s(w["all_catch"]), w["starts"])
    reached = np.flatnonzero(geo.consumer & (first < horizon_s))
    reached = reached[np.argsort(first[reached], kind="stable")]
    cidx = w["cidx"]

    # one contiguous draw per fire site: [first step, last step + 1)
    draw: dict = {}
    for burst in s["fire"]["bursts"]:
        for step, row in burst["per_step_requested_lps"].items():
            for j in row:
                lo_hi = draw.setdefault(j, [int(step), int(step)])
                lo_hi[0], lo_hi[1] = min(lo_hi[0], int(step)), max(lo_hi[1], int(step))
    sites = sorted((cidx[j], a, b + 1) for j, (a, b) in draw.items())
    active = np.zeros(horizon)
    for _, a, b in sites:
        active[a:b] += meta["needed_fire_flow_lps"]
    assert len(sites) == meta["n_fire_sites"] and math.isclose(
        active.max(initial=0.0), meta["peak_fire_demand_lps"], rel_tol=1e-6), s["scenario_id"]

    # scar: the step each pixel burns, cropped to the pixels burned by midnight
    burned = fire.tau <= horizon_s - fire.t0_s
    rows, cols = np.nonzero(burned)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    steps = np.full((r1 - r0, c1 - c0), NOT_BURNED, dtype=np.uint16)
    sub = burned[r0:r1, c0:c1]
    steps[sub] = np.ceil((fire.t0_s + fire.tau[r0:r1, c0:c1][sub]) / dt_s - 1e-9)
    imp = s["fire"]["impacts"]
    row = [
        s["scenario_id"], meta["tier"], hz["ignition_fuel"], round(hz["wind_20ft_m_s"][0], 2),
        round(hz["heading_deg"][0], 1), round(hz["x0"] - lo[0], 1), round(hz["y0"] - lo[1], 1),
        round(hz["t0_s"]), round(hz["t_stop_s"]), round(hz["burned_ha"], 2), hz["buildings_burned"],
        int(reached.size), len(sites), meta["n_engines"], round(meta["peak_fire_demand_lps"], 2),
        meta["n_services_lost"], meta["n_pumps_out"], meta["ignition_attempts"],
        [v for i in reached for v in (cidx[geo.junctions[i]], _step_at(float(first[i]), dt_s))],
        [v for site in sites for v in site],
        [v for lk in imp["leaks"] for v in (cidx[lk["junction"]], lk["start_step"], lk["end_step"],
                                            lk["n_services_lost"])],
        [v for p in imp["pumps"] for v in (geo.pumps.index(p["pump"]), p["start_step"], p["end_step"])],
        [v for b in np.flatnonzero(fire.tau_b <= horizon_s - fire.t0_s)
         for v in (int(b) - 1, _step_at(fire.t0_s + float(fire.tau_b[b]), dt_s))],
        [round(w, 1) for w in hz["wind_20ft_m_s"]], [round(h) for h in hz["heading_deg"]],
        [int(r0), int(c0), int(r1 - r0), int(c1 - c0), pack(steps)],
    ]
    return row, int(reached.size != meta["n_reached_junctions"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Fire dashboard of a scenario corpus.")
    ap.add_argument("--config", required=True, help="data/networks/<net>/scenario_config.yaml")
    ap.add_argument("--scenarios", default=None, help="corpus folder; default the network's scenarios")
    ap.add_argument("--splits", default="eval,stress", help="comma-separated; train is 5,000 fires")
    ap.add_argument("--out", default=str(ROOT / "runs" / "fire_dashboard"))
    ap.add_argument("--workers", type=int, default=None, help="default: by CPU and memory")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    inp = ROOT / cfg["inp_path"]
    net = network_name_from_inp(inp)
    scen_root = Path(args.scenarios) if args.scenarios else ROOT / "data" / "networks" / net / "scenarios"
    asked = args.splits.split(",")
    if unknown := set(asked) - set(SPLIT_SEED_OFFSET):
        ap.error(f"--splits: unknown {sorted(unknown)}; choose from {', '.join(SPLIT_SEED_OFFSET)}")
    asked = [s for s in asked if (scen_root / s / "scenarios.jsonl").exists()]
    if not asked:
        ap.error(f"no scenarios.jsonl under {scen_root} for --splits {args.splits}")
    chain = cfg["fire"]["chain"]
    dt_s = float(cfg["episode"]["dt_minutes"]) * 60.0
    horizon = int(cfg["episode"]["horizon_steps"])

    import wntr
    wn = wntr.network.WaterNetworkModel(str(inp))
    geo = load_geometry(inp, hydrant_junctions(wn))
    cons = np.flatnonzero(geo.consumer)
    land = _landscape(inp.parent, chain["landscape"])
    import rasterio
    with rasterio.open(inp.parent / chain["landscape"]["dir"] / "worldcover.tif") as src:
        cover = src.read(1)
    crop = chain["landscape"]["cropland_as"]
    lighter = sorted({m for m in (chain["landscape"].get("crop_fuels") or {}).values() if m and m != crop})

    # local frame: origin at the ignition box's south-west corner, metres
    lo = geo.xy[cons].min(axis=0) - float(chain["ignition_buffer_m"])

    def local(p):
        return [round(float(v), 1) for v in (np.asarray(p, dtype=float) - lo).ravel()]

    # grid (col, row) of a pixel corner -> local metres, affine over the grid (checked below)
    H, W = land.fuel.shape
    cr = np.array([(c, r) for r in np.linspace(0, H, 9) for c in np.linspace(0, W, 9)])
    xy = land.to_chain(np.c_[land.west + cr[:, 0] * land.cell_m, land.north - cr[:, 1] * land.cell_m]) - lo
    A, *_ = np.linalg.lstsq(np.c_[cr, np.ones(len(cr))], xy, rcond=None)
    err = np.abs(np.c_[cr, np.ones(len(cr))] @ A - xy).max()
    assert err < 3.0, f"grid to chain is not affine to 3 m ({err:.1f} m)"

    state = {"cfg": cfg, "chain": chain, "geo": geo, "dt_s": dt_s, "horizon": horizon, "lo": lo,
             "cidx": {geo.junctions[i]: k for k, i in enumerate(cons)}, "all_catch": np.vstack(geo.catch_pts),
             "starts": np.r_[0, np.cumsum([len(c) for c in geo.catch_pts])[:-1]]}
    splits, tiers = {}, {}
    workers = resolve_num_workers(args.workers, mem_per_worker_mb=1500)    # a stress fire's hourly graphs peak ~1.5 GB
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(state,)) as pool:
        for split in asked:
            path = scen_root / split / "scenarios.jsonl"
            fire_cfg = copy.deepcopy(cfg["fire"])
            if split == "stress":
                _deep_update(fire_cfg, cfg["generation"].get("stress_overrides") or {})
            tiers[split] = {int(k): v for k, v in fire_cfg["chain"]["tiers"].items()}
            out = list(pool.map(scenario_row, path.read_text(encoding="utf-8").splitlines(), chunksize=4))
            off = sum(o[1] for o in out)
            # the stored hazard is rounded to 8 decimals, which can move a junction across the horizon
            assert off <= max(1, len(out) // 100), f"{split}: {off} scenarios disagree on junctions reached"
            print(f"[*] {split}: {len(out)} fires ({off} with a junction count off by rounding)")
            splits[split] = [o[0] for o in out]

    fuels = sorted({r[2] for rows in splits.values() for r in rows})
    dmg = chain["damage"]
    sample = json.loads((scen_root / next(iter(splits)) / "scenarios.jsonl").open().readline())
    data = {
        "network": net,
        "dt_minutes": cfg["episode"]["dt_minutes"],
        "horizon_steps": horizon,
        "grid": {"w": W, "h": H, "affine": [round(float(v), 4) for v in A.T.ravel()],
                 "cell_m": land.cell_m, "classes": pack(fuel_classes(land, cover, fuel_model(crop).number if crop else -1)),
                 "class_names": [f"Cropland, burns as {crop}" if n == "Cropland" and crop else
                                 f"Cropland, burns as {', '.join(lighter)}" if n == "Cropland, lighter fuel" and lighter else
                                 n for n in CLASSES]},
        "landscape": chain["landscape"],
        "catch_prob": dmg["structure_loss_prob"],
        "pipes": [local(p) for p in geo.pipe_pts],
        "junctions": [local(geo.xy[i]) for i in cons],
        # building centroids, local metres, x then y
        "buildings": local(land.to_chain(land.bldg_xy[1:])),
        "pumps": [local(p) for p in geo.pump_xy],
        "pump_ids": geo.pumps,
        "nff_lps": sample["fire"]["metadata"]["needed_fire_flow_lps"],
        # an open service's flow at 40 m of pressure head
        "leak_lps_per_service": meter_coef_si(dmg["service_flow_gpm"], dmg["service_loss_psi"])
        * math.sqrt(40.0) * 1000.0,
        "tiers": tiers,
        "fuels": {n: ["BLDG", "Building"] if n == BUILDING else [fuel_model(n).code, fuel_model(n).name]
                  for n in fuels},
        "corpus": json.loads((scen_root / "corpus.json").read_text()),
        "source": str(scen_root.relative_to(ROOT)) if scen_root.is_relative_to(ROOT) else str(scen_root),
        "cols": COLS,
        "splits": splits,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fires.js").write_text("window.FIRES=" + json.dumps(data, separators=(",", ":")) + ";\n")
    shutil.copyfile(HERE / "index.html", out / "index.html")
    mb = (out / "fires.js").stat().st_size / 1e6
    print(f"OK: {out / 'index.html'} ({mb:.1f} MB of data)")


if __name__ == "__main__":
    main()
