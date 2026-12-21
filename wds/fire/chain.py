"""Wildfire impact chain: hazard -> exposure -> damage -> response.

Model described in ``docs/fire_impact_chain.md``; parameters in ``fire.chain``.

HAZARD    Minimum travel time on pixels of fuel and terrain (40 m, from 10 m
          land cover and the crop in each field) and buildings, building to
          building by Hamada (``wds/fire/landscape.py``): point ignition, hourly
          wind from a real fire-season record, growth stopped after a sampled
          period. The ignition is uniform over the burnable pixels, town
          included, that reach the network in time.
EXPOSURE  Pipe polylines and pump stations. A junction's catchment is the
          nearer half of each pipe it ends; its services lie along it by length.
DAMAGE    Mains are not damaged. A service's structure is the building with the
          nearest centroid within the exposure distance: lost if that building burns (a building
          catches from the front with p_loss, from a burning neighbour by Hamada);
          with no building that near, lost with p_loss when the front comes
          within it. A lost structure drains through its meter as an EPANET
          emitter until isolated. A pump loses power while the fire is within a
          buffer of it.
RESPONSE  Engines arrive after a delay and draw the ISO needed fire flow at
          reached junctions in arrival order, at most ``n_engines`` at a time
          (drawn per scenario from ``engines``), skipping a site whose
          structures burned out before an engine was free.

The scenario's ``fire.mode: profile`` carries the fire-flow profile in one
burst, plus ``fire.impacts`` for the env to apply.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from wds.fire.fuel_models import MOISTURE_SCENARIOS
from wds.fire.landscape import Landscape, LandscapeFire

FT_TO_M = 0.3048            # INP coordinates are feet
GPM_TO_LPS = 0.0630901964
PSI_TO_M = 0.70307   # m of water head per psi

#: ISO needed fire flow for one- and two-family dwellings up to two storeys, by
#: distance between buildings (ISO Guide for Determination of Needed Fire Flow).
#: (min spacing ft, gpm), checked top-down.
ISO_NFF_DWELLINGS = ((101.0, 500.0), (31.0, 750.0), (11.0, 1000.0), (0.0, 1500.0))


def iso_needed_fire_flow_lps(spacing_ft: float) -> float:
    for min_ft, gpm in ISO_NFF_DWELLINGS:
        if spacing_ft >= min_ft:
            return gpm * GPM_TO_LPS
    raise ValueError(f"building spacing must be >= 0 ft, got {spacing_ft}")


def meter_coef_si(flow_gpm: float, loss_psi: float) -> float:
    """Emitter coefficient (m^3/s per m^0.5 of pressure head) of an open service
    whose flow is set by its meter's rated loss: ``flow_gpm`` at ``loss_psi``."""
    return flow_gpm * GPM_TO_LPS / 1000.0 / math.sqrt(loss_psi * PSI_TO_M)


# ---------------------------------------------------------------------------
# Exposure: network geometry in metres
# ---------------------------------------------------------------------------
@dataclass
class Geometry:
    junctions: List[str]
    xy: np.ndarray              # [N, 2] m
    base_lps: np.ndarray        # [N] EPANET base demand, L/s
    consumer: np.ndarray        # [N] bool, a fire site (hydrant_junctions)
    pipes: List[str]
    pipe_pts: List[np.ndarray]  # each [k, 2] m, start, vertices, end, densified
    pumps: List[str]
    pump_xy: np.ndarray         # [P, 2] m, the pump's suction node
    catch_pts: List[np.ndarray]  # per junction [k, 2] m: nearer half of each incident pipe
    catch_w: List[np.ndarray]    # per junction [k] m of pipe each point stands for


def hydrant_junctions(wn) -> List[str]:
    """Fire sites: every junction except the start and end nodes of pump and PRV links.

    Found from the links, never from ID prefixes. Tanks and reservoirs are not junctions.
    """
    ends = {n for link in map(wn.get_link, list(wn.pump_name_list) + list(wn.prv_name_list))
            for n in (link.start_node_name, link.end_node_name)}
    return [j for j in wn.junction_name_list if j not in ends]


def load_geometry(inp_path, consumers: Sequence[str], sample_m: float = 25.0) -> Geometry:
    import wntr

    wn = wntr.network.WaterNetworkModel(str(inp_path))

    def xy(name):
        return np.asarray(wn.get_node(name).coordinates, dtype=float) * FT_TO_M

    junctions = list(wn.junction_name_list)
    cons = set(consumers)
    pipes, pts = [], []
    catch: Dict[str, list] = {j: [] for j in junctions}
    for name, pipe in wn.pipes():
        line = np.vstack([xy(pipe.start_node_name)]
                         + [np.asarray(v, dtype=float) * FT_TO_M for v in (pipe.vertices or [])]
                         + [xy(pipe.end_node_name)])
        dense = _densify(line, sample_m)
        pipes.append(name)
        pts.append(dense)
        # each point after the first stands for the segment before it
        seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        near_start = np.cumsum(seg) <= seg.sum() / 2.0
        for node, half in ((pipe.start_node_name, near_start), (pipe.end_node_name, ~near_start)):
            if node in catch:
                catch[node].append((dense[1:][half], seg[half]))
    pumps = list(wn.pump_name_list)
    xy_j = np.array([xy(j) for j in junctions])
    catch_pts, catch_w = [], []
    for j, p in zip(junctions, xy_j):
        parts = [c for c in catch[j] if c[1].size]
        # a junction on no pipe (pump/valve ends only) is its own catchment
        catch_pts.append(np.vstack([c[0] for c in parts]) if parts else p[None, :])
        catch_w.append(np.concatenate([c[1] for c in parts]) if parts else np.ones(1))
    return Geometry(
        junctions=junctions,
        xy=xy_j,
        base_lps=np.array([float(wn.get_node(j).base_demand) * 1000.0 for j in junctions]),
        consumer=np.array([j in cons for j in junctions]),
        pipes=pipes,
        pipe_pts=pts,
        pumps=pumps,
        pump_xy=np.array([xy(wn.get_link(p).start_node_name) for p in pumps]).reshape(-1, 2),
        catch_pts=catch_pts,
        catch_w=catch_w,
    )


def _densify(line: np.ndarray, step_m: float) -> np.ndarray:
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step_m)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


# ---------------------------------------------------------------------------
# One scenario
# ---------------------------------------------------------------------------
def _uniform(rng, lo_hi) -> float:
    lo, hi = (float(x) for x in lo_hi)
    return float(rng.uniform(lo, hi)) if hi > lo else lo


def _step_at(t_s: float, dt_s: float) -> int:
    """First control step whose solve time (step * dt) is at or after ``t_s``."""
    return int(math.ceil(t_s / dt_s - 1e-9))


def draw_wind(rng: np.random.Generator, obs: np.ndarray, t0_s: float, u0: float, n_hours: int,
              nearest: int) -> tuple:
    """Hourly 20-ft wind (m/s) and heading (compass, blowing to) for ``n_hours`` from a fire
    lit ``t0_s`` after midnight with ``u0`` at ignition, and the record's first hour: a
    stretch of ``obs`` (``Landscape.wind_obs``) starting at the same hour of day, with every
    speed reported and a direction at its start, drawn among the ``nearest`` whose first
    speed is closest to ``u0`` (ties kept), its speeds scaled by ``u0`` over that one."""
    hour, u, frm = obs.T
    reported = np.r_[0, np.cumsum(np.isfinite(u))]
    i = np.arange(len(u) - n_hours + 1)
    ok = (reported[i + n_hours] - reported[i] == n_hours) & (u[i] > 0) & np.isfinite(frm[i]) & \
        (hour[i] % 24 == int(t0_s // 3600) % 24)
    i = i[ok]
    if not i.size:
        raise ValueError(f"no {n_hours}-hour wind record starts at hour {int(t0_s // 3600) % 24}")
    gap = np.abs(u[i] - u0)
    i = i[gap <= np.sort(gap)[min(nearest, gap.size) - 1]]
    i = int(i[rng.integers(i.size)])
    f = frm[i:i + n_hours].copy()
    for k in range(1, n_hours):      # calm or variable: the last direction holds
        if not np.isfinite(f[k]):
            f[k] = f[k - 1]
    return (u[i:i + n_hours] * (u0 / u[i])).tolist(), ((f + 180.0) % 360.0).tolist(), \
        str(np.datetime64(int(hour[i]), "h"))


def replay_fire(cfg: Dict[str, Any], land: Landscape, hazard: Dict[str, Any]) -> LandscapeFire:
    """The fire a scenario's ``metadata.hazard`` records, ignited, under ``fire.chain`` ``cfg``."""
    h = hazard
    return LandscapeFire(land, MOISTURE_SCENARIOS[h["moisture_scenario"]], h["wind_20ft_m_s"], h["heading_deg"],
                         h["t0_s"], h["t_stop_s"], float(cfg["landscape"]["exposure_m"]),
                         float(cfg["damage"]["structure_loss_prob"]), h["catch_seed"]).ignite(h["x0"], h["y0"])


def build_chain_fire(rng: np.random.Generator, cfg: Dict[str, Any], tier: int,
                     geo: Geometry, land: Landscape, horizon_steps: int, dt_minutes: int,
                     max_tries: int = 50) -> Dict[str, Any]:
    """Sample one fire and its impacts. Returns ``{"bursts", "impacts", "metadata"}``.

    The weather is drawn, then the ignition uniformly over the pixels of the
    ignition box from which the front reaches a consumer junction early enough for
    an engine to draw before the horizon. One reverse run from every junction, each
    step at its fastest hour's rate, finds every pixel that might; a forward run keeps
    one that does (always, under a steady wind). A pixel that cannot burn never reaches it.
    Fires that reach no junction pose no control problem; the weather is redrawn if
    none can.
    """
    dt_s = dt_minutes * 60.0
    horizon_s = horizon_steps * dt_s
    weather = cfg["tiers"][tier]
    moisture = MOISTURE_SCENARIOS[weather["moisture"]]
    all_catch = np.vstack(geo.catch_pts)
    splits = np.cumsum([len(c) for c in geo.catch_pts])[:-1]
    # latest first arrival that still lets the slowest response start a draw;
    # arrival and response are each rounded up to the step grid
    latest_s = horizon_s - (_step_at(float(max(cfg["response"]["response_minutes"])) * 60.0,
                                     dt_s) + 1) * dt_s
    lo = geo.xy[geo.consumer].min(axis=0) - float(cfg["ignition_buffer_m"])
    hi = geo.xy[geo.consumer].max(axis=0) + float(cfg["ignition_buffer_m"])
    ignitable = land.burnable.ravel() & np.all((land.centres >= lo) & (land.centres <= hi), axis=1)
    consumer_pts = np.vstack([geo.catch_pts[i] for i in np.flatnonzero(geo.consumer)])

    for attempt in range(max_tries):
        u0 = _uniform(rng, weather["wind_20ft_m_s"])
        t0 = _uniform(rng, cfg["ignition_hours"]) * 3600.0
        t_stop = t0 + _uniform(rng, cfg["spread_duration_hours"]) * 3600.0
        if t0 >= latest_s:
            continue
        # shortcut: ASOS bearings are true north, taken as the INP grid's north (they differ by
        # the grid convergence); convert them for a network far from its CRS's central meridian
        wind, heading, record = draw_wind(rng, land.wind_obs, t0, u0, max(1, math.ceil((t_stop - t0) / 3600.0)),
                                          int(cfg["wind"]["nearest"]))
        catch_seed = int(rng.integers(2 ** 31))
        fire = LandscapeFire(land, moisture, wind, heading, t0, t_stop, float(cfg["landscape"]["exposure_m"]),
                             float(cfg["damage"]["structure_loss_prob"]), catch_seed)
        cells = np.flatnonzero(ignitable & (fire.time_to(consumer_pts).ravel() < latest_s - t0))
        for draws in range(1, max_tries + 1 if cells.size else 1):
            cell = int(cells[rng.integers(cells.size)])
            if fire.ignite(*land.centres[cell]).arrival_s(consumer_pts).min() < latest_s:
                break
        else:
            continue
        break
    else:
        raise RuntimeError(f"no ignition reached the network in {max_tries} weather draws; "
                           "widen ignition_hours / spread_duration_hours or the tier winds")
    catch_arr = np.split(fire.arrival_s(all_catch), splits)
    first = np.array([a.min() for a in catch_arr])
    reached = np.flatnonzero(geo.consumer & (first < horizon_s))

    order = reached[np.argsort(first[reached], kind="stable")]
    arr_step = {int(i): _step_at(float(first[i]), dt_s) for i in order}

    # --- damage: each service placed on the catchment by pipe length ---------
    # A lost structure stops consuming domestic demand from its leak's start
    # (the env derives that from n_services_lost / n_services). A service's
    # structure is its nearest building within exposure_m: lost, but for the
    # fire-resistant share, when that building burns.
    dmg = cfg["damage"]
    coef_one = meter_coef_si(float(dmg["service_flow_gpm"]), float(dmg["service_loss_psi"]))
    # demand per service: the consumer base demand over the system's connections
    srv_lps = float(geo.base_lps[geo.consumer].sum()) / float(dmg["service_connections"])
    leaks = []
    burned_out: Dict[int, int] = {}     # step by which a site's structures have burned
    for i in order:
        n_srv = max(1, round(float(geo.base_lps[i]) / srv_lps))
        w = geo.catch_w[i]
        k = rng.choice(w.size, size=n_srv, p=w / w.sum())
        bid = land.nearest_building(geo.catch_pts[i][k], float(cfg["landscape"]["exposure_m"]))
        t_bldg = fire.building_arrival_s(bid)
        t_srv = np.where(bid > 0, t_bldg, catch_arr[i][k])
        p_loss = np.where(bid > 0, np.where(np.isfinite(t_bldg), 1.0 - land.fire_resistant, 0.0),
                          float(dmg["structure_loss_prob"]))
        lost = t_srv[(rng.random(n_srv) < p_loss) & (t_srv < horizon_s)]
        burn_s = _uniform(rng, dmg["structure_burn_hours"]) * 3600.0
        burned_out[int(i)] = _step_at(float(first[i]) + burn_s, dt_s)
        iso = _step_at(_uniform(rng, dmg["isolation_delay_hours"]) * 3600.0, dt_s)
        starts, counts = np.unique([_step_at(float(t) + burn_s, dt_s) for t in lost],
                                   return_counts=True)
        for start, n in zip(starts.tolist(), counts.tolist()):
            if start < horizon_steps:
                leaks.append({"junction": geo.junctions[i], "start_step": start,
                              "end_step": start + iso, "coef_si": n * coef_one,
                              "n_services_lost": n, "n_services": n_srv})

    # --- damage: pump power --------------------------------------------------
    pumps = []
    # the front's first contact with the station's buffer disk
    for p, pxy in zip(geo.pumps, geo.pump_xy):
        t = float(fire.arrival_s(pxy, float(dmg["power_loss_buffer_m"]))[0])
        if t < horizon_s:
            start = _step_at(t, dt_s)
            pumps.append({"pump": p, "start_step": start, "cause": "power",
                          "end_step": start + _step_at(
                              _uniform(rng, dmg["power_restore_hours"]) * 3600.0, dt_s)})

    # --- response: engines at hydrants, in fire-arrival order ----------------
    rsp = cfg["response"]
    nff = iso_needed_fire_flow_lps(float(rsp["building_spacing_ft"]))
    # a fixed count, or [lo, hi] sampled per scenario; drawn after hazard and
    # damage, so the range changes no fire and no loss
    eng = rsp["engines"]
    n_engines = (int(rng.integers(int(eng[0]), int(eng[1]) + 1))
                 if isinstance(eng, (list, tuple)) else int(eng))
    free = [0] * n_engines
    profile: Dict[int, Dict[str, float]] = {}
    sites = []
    for i in order:
        ready = arr_step[i] + _step_at(_uniform(rng, rsp["response_minutes"]) * 60.0, dt_s)
        k = int(np.argmin(free))
        start = max(ready, free[k])
        # no engine free before the site's structures burned out: it moves on.
        # Never the first site: response (<= 14 min) beats burn-out (>= 30 min).
        if start >= horizon_steps or start > burned_out[int(i)]:
            continue
        end = start + max(1, _step_at(_uniform(rng, rsp["site_hours"]) * 3600.0, dt_s))
        free[k] = end
        jid = geo.junctions[i]
        sites.append(jid)
        for s in range(start, min(end, horizon_steps)):
            profile.setdefault(s, {})[jid] = nff
    peak = max((sum(r.values()) for r in profile.values()), default=0.0)

    bursts = [{
        "burst_id": "chain",
        "event_type": "wildfire_chain",
        "junction_ids": sites,
        "t_start_step": min(profile, default=0),
        "t_end_step": int(horizon_steps),
        "per_step_requested_lps": dict(sorted(profile.items())),
    }] if profile else []

    return {
        "bursts": bursts,
        "impacts": {"leaks": leaks, "pumps": pumps},
        "metadata": {
            "tier": int(tier),
            "fire_model": "chain",
            # cm: PROJ's last digits differ between platforms' libm; any point in the pixel ignites it
            "hazard": {"x0": round(fire.x0, 2), "y0": round(fire.y0, 2), "t0_s": t0, "t_stop_s": t_stop,
                       "heading_deg": heading, "wind_20ft_m_s": wind, "wind_record": record,
                       "moisture_scenario": weather["moisture"], "ignition_fuel": int(land.fuel.flat[cell]),
                       "catch_seed": catch_seed, "burned_ha": fire.burned_ha(horizon_s),
                       "buildings_burned": fire.buildings_burned(horizon_s)},
            "ignition_attempts": attempt + 1,
            "ignition_draws": draws,
            "n_reached_junctions": int(order.size),
            "n_fire_sites": len(sites),
            "n_engines": n_engines,
            "needed_fire_flow_lps": nff,
            "peak_fire_demand_lps": float(peak),
            "n_leaks": len(leaks),
            "n_services_lost": int(sum(lk["n_services_lost"] for lk in leaks)),
            "leak_coef_total_si": float(sum(lk["coef_si"] for lk in leaks)),
            "n_pumps_out": len(pumps),
        },
    }
