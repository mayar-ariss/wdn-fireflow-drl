"""Theoretical per-junction fire-flow capacity — NO hydraulic solves.

Closed-form capacity for junction i against the RESIDUAL_M residual:

    Q_max(i) = [ (H_src + H_pump(Q) - z_i - RESIDUAL_M) / R_path(i) ] ^ (1/1.852)

where R_path(i) = min over sources of the summed Hazen-Williams path
resistance r_e = 10.67 * L / (C^1.852 * D^4.87) (SI: h[m], Q[m^3/s], D[m])
along the least-resistance path (Dijkstra), pumps on the path contribute
their curve head H(Q) (scalar fixed-point, still no network solve), and
valves are treated as open (INTRINSIC capacity: actuator settings are
policy, not pipe). Background demand is neglected (fire >> base at these
scales). Exact on trees; loops make this a
CONSERVATIVE lower bound (parallel paths only add capacity).

Purpose: classify junctions by the fire flow the NETWORK could ever deliver
there, mapping onto ISO/AWWA needed-fire-flow occupancy classes:

    residential  ~  500-1000 gpm
    commercial   ~ 1000-1500 gpm
    industrial   >= 1500 gpm

Output: data/fireflow/theory_<net>.json + a summary table, and (when the
EPANET sweep results exist) a theory-vs-measured validation per junction.
"""
from __future__ import annotations

import json
import sys
from heapq import heappop, heappush
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import wntr

RESIDUAL_M = 25.0
GPM = 15.850323
V_MAX_MS = 3.0          # main-velocity cap (erosion/hammer practice)
FIRE_DURATION_S = 7200  # NFF sustainability: 2 h for commercial/industrial
NETWORKS = ("morganfield",)
CLASS_BINS = [(1500.0, "industrial-capable"), (1000.0, "commercial-capable"),
              (500.0, "residential-capable"), (0.0, "sub-residential")]


def hw_resistance(link) -> float:
    """Hazen-Williams r such that h = r * Q^1.852 (Q in m^3/s, h in m)."""
    L = float(getattr(link, "length", 0.0) or 0.0)
    D = float(getattr(link, "diameter", 0.3) or 0.3)
    C = float(getattr(link, "roughness", 130.0) or 130.0)
    if L <= 0 or D <= 0:
        return 0.0
    return 10.67 * L / (C ** 1.852 * D ** 4.87)


def build(net: str):
    wn = wntr.network.WaterNetworkModel(str(ROOT / "data/networks" / net / f"{net}.inp"))
    adj: dict = {}
    pump_curves = {}
    tank_cap_lps = {}
    for tn in wn.tank_name_list:
        t = wn.get_node(tn)
        import math as _m
        vol = _m.pi * (float(t.diameter) / 2.0) ** 2 * max(0.0, float(t.init_level) - float(t.min_level))
        tank_cap_lps[tn] = vol / FIRE_DURATION_S * 1000.0
    for ln in wn.link_name_list:
        lk = wn.get_link(ln)
        a, b = str(lk.start_node_name), str(lk.end_node_name)
        if lk.link_type == "Pump":
            r = 0.0
            try:
                pts = sorted((float(x), float(y)) for x, y in lk.get_pump_curve().points)
                pump_curves[ln] = pts  # (flow m3/s, head m)
            except Exception:
                pump_curves[ln] = [(0.0, 0.0)]
        elif lk.link_type == "Valve":
            r = 0.0
        else:
            r = hw_resistance(lk)
        D = float(getattr(lk, "diameter", 10.0) or 10.0)
        adj.setdefault(a, []).append((b, r, ln, D))
        adj.setdefault(b, []).append((a, r, ln, D))
    sources = {}
    for rn in wn.reservoir_name_list:
        sources[rn] = float(wn.get_node(rn).base_head)
    for tn in wn.tank_name_list:
        t = wn.get_node(tn)
        sources[tn] = float(t.elevation) + float(t.init_level)
    return wn, adj, sources, pump_curves, tank_cap_lps


def dijkstra(adj, src):
    dist = {src: 0.0}
    via_pumps = {src: ()}
    min_d = {src: np.inf}   # narrowest pipe diameter along the path
    h = [(0.0, src)]
    while h:
        d, u = heappop(h)
        if d > dist.get(u, np.inf):
            continue
        for v, r, ln, dia in adj.get(u, []):
            nd = d + r
            if nd < dist.get(v, np.inf) - 1e-12:
                dist[v] = nd
                min_d[v] = min(min_d[u], dia if r > 0 else np.inf)
                via_pumps[v] = via_pumps[u] + ((ln,) if r == 0.0 and ln.startswith(("PU", "Pump", "PMP")) else ())
                heappush(h, (nd, v))
    return dist, via_pumps, min_d


def pump_head(pts, q):
    """Piecewise-linear pump curve head at flow q (m^3/s); droop beyond last point."""
    if not pts:
        return 0.0
    if len(pts) == 1:
        # EPANET 1-point curve: shutoff 1.33H at 0, zero at 2Q
        q0, h0 = pts[0]
        if q0 <= 0:
            return h0
        return max(0.0, 1.33 * h0 * (1.0 - (q / (2.0 * q0)) ** 2))
    qs = [p[0] for p in pts]; hs = [p[1] for p in pts]
    if q <= qs[0]:
        return hs[0]
    if q >= qs[-1]:
        # linear extrapolation of the last segment, floored at 0
        s = (hs[-1] - hs[-2]) / max(qs[-1] - qs[-2], 1e-9)
        return max(0.0, hs[-1] + s * (q - qs[-1]))
    return float(np.interp(q, qs, hs))


def qmax_junction(static_head, R, pumps, pump_curves):
    """Solve Q^1.852 * R = static_head + sum pump H(Q) by fixed point."""
    if static_head <= 0 and not pumps:
        return 0.0
    q = 0.01
    for _ in range(60):
        drive = static_head + sum(pump_head(pump_curves.get(p, []), q) for p in pumps)
        if drive <= 0:
            return 0.0
        if R <= 1e-12:
            return 350.0 / 1000.0  # unbounded by friction; cap at sweep ceiling
        q_new = (drive / R) ** (1.0 / 1.852)
        if abs(q_new - q) < 1e-5:
            q = q_new
            break
        q = 0.5 * (q + q_new)
    return q


def run(net: str):
    wn, adj, sources, pump_curves, tank_cap_lps = build(net)
    consumers = [j for j in wn.junction_name_list if j.startswith("J-")]
    per_source = {}
    for s in sources:
        per_source[s] = dijkstra(adj, s)

    out = {}
    for j in consumers:
        z = float(wn.get_node(j).elevation)
        best = 0.0
        for s, head in sources.items():
            dist, via, min_d = per_source[s]
            if j not in dist:
                continue
            R = dist[j]
            pumps = [p for p in via.get(j, ()) if p in pump_curves]
            q = qmax_junction(head - z - RESIDUAL_M, R, pumps, pump_curves)
            # physical caps: main velocity on the narrowest pipe of the path,
            # and tank sustainability (usable volume over the NFF duration)
            dmin = min_d.get(j, np.inf)
            if np.isfinite(dmin):
                q = min(q, V_MAX_MS * 3.14159265 * dmin * dmin / 4.0)
            if s in tank_cap_lps:
                q = min(q, tank_cap_lps[s] / 1000.0)
            best = max(best, q)
        gpm = best * 1000.0 * GPM
        cls = next(name for thr, name in CLASS_BINS if gpm >= thr)
        out[j] = {"q_lps": round(best * 1000.0, 2), "q_gpm": round(gpm, 0),
                  "elev_m": z, "class": cls}

    Path(ROOT / "data/fireflow").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/fireflow" / f"theory_{net}.json").write_text(json.dumps(
        {"network": net, "residual_m": RESIDUAL_M, "junctions": out}))

    v = np.array([o["q_gpm"] for o in out.values()])
    from collections import Counter
    cc = Counter(o["class"] for o in out.values())
    print(f"{net}: theory Qmax  min {v.min():.0f}  med {np.median(v):.0f}  max {v.max():.0f} gpm")
    print(f"  >=500gpm {np.mean(v>=500)*100:.0f}%  >=1000 {np.mean(v>=1000)*100:.0f}%  >=1500 {np.mean(v>=1500)*100:.0f}%")
    print(f"  classes: {dict(cc)}")

    meas = ROOT / "data/fireflow" / f"{net}.json"
    if meas.exists():
        m = json.loads(meas.read_text())["junctions"]
        both = [(out[j]["q_gpm"], m[j]["q_local_gpm"]) for j in out if j in m]
        if both:
            t, e = np.array(both).T
            mask = (t > 0) & (e > 0)
            if mask.sum() > 3:
                r = np.corrcoef(np.log(t[mask]), np.log(e[mask]))[0, 1]
                print(f"  theory-vs-EPANET (local): corr(log) {r:.3f} on {mask.sum()} junctions; "
                      f"median ratio theory/measured {np.median(t[mask]/e[mask]):.2f}")


if __name__ == "__main__":
    for net in (sys.argv[1:] or NETWORKS):
        run(net)
    print("THEORY OK")
