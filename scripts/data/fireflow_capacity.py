"""Available fire flow per consumer junction (AWWA-style), all networks.

For each ``J-*`` consumer junction: the maximum constant draw Q (added on top
of nominal demand at the system-peak pattern hour, shipped design, pumps at
design speed, PRVs at design setpoints, tanks at design initial levels, DDA)
such that

  LOCAL   : residual pressure AT the fire junction >= RESIDUAL_M (25 m, the
            band floor);
  NETWORK : additionally NO service junction drops below RESIDUAL_M.

Bisection to ~0.5 L/s over [0, 350 L/s], one steady snapshot per trial.
Q_network <= Q_local, so the network search is bounded by the local result.
Outputs per-network JSON + a summary table (fractions of junctions that can
take 500 / 250 / 100 gpm) to data/fireflow/.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import wntr

from scripts.data.theoretical_fireflow import GPM, NETWORKS, RESIDUAL_M

Q_HI_LPS = 350.0
TOL_LPS = 0.5

# WNTR's EpanetSimulator writes ``temp.inp``/``temp.rpt``/``temp.bin`` INTO THE
# CURRENT WORKING DIRECTORY unless a prefix is given, so two solves running from
# the same directory read each other's output. That is not a crash you can rely on
# seeing: the reader may return a valid frame from the OTHER run, and here it would
# be silently accepted as this junction's pressure. One private prefix per process
# makes concurrency safe and lets this script fan out over cores.
_PREFIX = str(Path(tempfile.mkdtemp(prefix="ffcap_")) / f"p{os.getpid()}")


def peak_pattern_second(wn) -> int:
    """Pattern time (s) of max total nominal demand over the 24 h cycle."""
    return int(wntr.metrics.expected_demand(wn, 0, 24 * 3600 - 300, 300).sum(axis=1).idxmax())


def solve(wn, fire_junction: str | None, q_lps: float):
    """Steady DDA snapshot; returns pressures dict or None on failure."""
    j = None
    if fire_junction is not None and q_lps > 0:
        j = wn.get_node(fire_junction)
        j.add_demand(q_lps / 1000.0, None)
    try:
        sim = wntr.sim.EpanetSimulator(wn)
        res = sim.run_sim(version=2.2, file_prefix=_PREFIX)
        p = res.node["pressure"].iloc[0]
        return p
    except Exception:
        # A DURATION-0 SNAPSHOT IS FRAGILE ON A HEAVILY REGULATED MODEL. On the
        # shipped morganfield design it fails at every pattern start while the
        # 24 h EPS and the RL env run it without complaint: a
        # near-dead-headed booster on a dead-end spur has no steady single-period
        # solution. One hydraulic step is enough to settle it, so retry there
        # before giving up -- returning None here silently drops the junction.
        keep = wn.options.time.duration
        try:
            wn.options.time.duration = int(wn.options.time.hydraulic_timestep or 300)
            res = wntr.sim.EpanetSimulator(wn).run_sim(
                version=2.2, file_prefix=_PREFIX)
            return res.node["pressure"].iloc[-1]
        except Exception:
            return None
        finally:
            wn.options.time.duration = keep
    finally:
        if j is not None:
            del j.demand_timeseries_list[-1]


def max_fireflow(wn, jname: str, service: list, hi: float):
    """(q_local, q_network) via bisection; -1 if even ~0 fails."""
    def ok(q, network: bool):
        p = solve(wn, jname, q)
        if p is None:
            return False
        if float(p[jname]) < RESIDUAL_M:
            return False
        if network:
            return bool(min(float(p[s]) for s in service) >= RESIDUAL_M)
        return True

    def bisect(network: bool, upper: float):
        if not ok(TOL_LPS, network):
            return 0.0
        if ok(upper, network):
            return upper
        lo, up = TOL_LPS, upper
        while up - lo > TOL_LPS:
            mid = 0.5 * (lo + up)
            if ok(mid, network):
                lo = mid
            else:
                up = mid
        return lo

    q_local = bisect(False, hi)
    q_net = bisect(True, q_local if q_local > 0 else TOL_LPS)
    return q_local, q_net


def run(net: str, shard: int = 0, nshards: int = 1):
    t0 = time.time()
    wn = wntr.network.WaterNetworkModel(str(ROOT / "data/networks" / net / f"{net}.inp"))
    wn.options.time.duration = 0
    wn.options.hydraulic.demand_model = "DDA"
    peak = peak_pattern_second(wn)
    wn.options.time.pattern_start = peak
    service = [j for j in wn.junction_name_list if j.startswith("J-")]
    base = solve(wn, None, 0.0)
    assert base is not None, f"{net}: base snapshot failed"
    base_min = min(float(base[s]) for s in service)
    print(f"{net}: peak pattern t={peak/3600:.1f} h, {len(service)} consumers, "
          f"base min pressure {base_min:.1f} m", flush=True)

    mine = service[shard::nshards] if nshards > 1 else service
    out = {}
    for i, jn in enumerate(mine):
        ql, qn = max_fireflow(wn, jn, service, Q_HI_LPS)
        out[jn] = {"q_local_lps": round(ql, 2), "q_local_gpm": round(ql * GPM, 0),
                   "q_net_lps": round(qn, 2), "q_net_gpm": round(qn * GPM, 0),
                   "elev_m": float(wn.get_node(jn).elevation)}
        if (i + 1) % 10 == 0:
            print(f"  shard {shard}: {i+1}/{len(mine)}", flush=True)

    Path(ROOT / "data/fireflow").mkdir(parents=True, exist_ok=True)
    body = {"network": net, "criterion_m": RESIDUAL_M, "peak_pattern_s": peak,
            "base_min_pressure_m": base_min, "junctions": out}
    if nshards > 1:
        (ROOT / "data/fireflow" / f"{net}.shard{shard}.json").write_text(json.dumps(body))
        print(f"{net}: shard {shard}/{nshards} done in {time.time()-t0:.0f}s", flush=True)
        return
    (ROOT / "data/fireflow" / f"{net}.json").write_text(json.dumps(body))

    for tag, key in (("LOCAL", "q_local_gpm"), ("NETWORK", "q_net_gpm")):
        v = np.array([o[key] for o in out.values()])
        print(f"{net} {tag}: min {v.min():.0f} med {np.median(v):.0f} max {v.max():.0f} gpm | "
              f">=500gpm {np.mean(v >= 500)*100:.0f}% | >=250 {np.mean(v >= 250)*100:.0f}% | "
              f">=100 {np.mean(v >= 100)*100:.0f}%", flush=True)
    print(f"{net}: done in {time.time()-t0:.0f}s", flush=True)


def merge(net: str, nshards: int):
    """Combine shard files into the canonical per-network JSON."""
    d = ROOT / "data/fireflow"
    parts = [json.loads((d / f"{net}.shard{i}.json").read_text()) for i in range(nshards)]
    body = dict(parts[0])
    body["junctions"] = {k: v for p in parts for k, v in p["junctions"].items()}
    (d / f"{net}.json").write_text(json.dumps(body))
    for i in range(nshards):
        (d / f"{net}.shard{i}.json").unlink()
    out = body["junctions"]
    print(f"{net}: merged {len(out)} junctions from {nshards} shards", flush=True)
    for tag, key in (("LOCAL", "q_local_gpm"), ("NETWORK", "q_net_gpm")):
        v = np.array([o[key] for o in out.values()])
        print(f"{net} {tag}: min {v.min():.0f} med {np.median(v):.0f} max {v.max():.0f} gpm | "
              f">=500gpm {np.mean(v >= 500)*100:.0f}% | >=250 {np.mean(v >= 250)*100:.0f}% | "
              f">=100 {np.mean(v >= 100)*100:.0f}%", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("networks", nargs="*", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true",
                    help="combine shard files written by --nshards runs")
    a = ap.parse_args()
    nets = a.networks or list(NETWORKS)
    for net in nets:
        if a.merge:
            merge(net, a.nshards)
        else:
            run(net, a.shard, a.nshards)
    print("FIREFLOW OK")
