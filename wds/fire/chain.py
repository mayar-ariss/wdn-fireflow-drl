"""Wildfire impact chain: hazard -> exposure -> damage -> response.

Model described in ``docs/fire_impact_chain.md``; parameters in ``fire.chain``.

HAZARD    Behave surface + size: Rothermel/Albini spread for one fuel model,
          Anderson elliptical shape, point ignition, constant wind, flat
          ground, growth stopped after a sampled period (``EllipseFire``).
EXPOSURE  Pipe polylines and pump stations. A junction's catchment is the
          nearer half of each pipe it ends; its services lie along it by length.
DAMAGE    Mains are not damaged. Each exposed structure is lost with p_loss and
          drains through its meter as an EPANET emitter until isolated. A pump
          loses power while the fire is within a buffer of it.
RESPONSE  Engines arrive after a delay and draw the ISO needed fire flow at
          reached junctions in arrival order, at most ``n_engines`` at a time
          (drawn per scenario from ``engines``), skipping a site whose
          structures burned out before an engine was free.

The scenario's ``fire.mode: profile`` carries the fire-flow profile in one
burst, plus ``fire.impacts`` for the env to apply.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from wds.fire.fuel_models import MOISTURE_SCENARIOS
from wds.fire.surface import surface_fire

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
    consumer: np.ndarray        # [N] bool, a service point (J-*)
    pipes: List[str]
    pipe_pts: List[np.ndarray]  # each [k, 2] m, start, vertices, end, densified
    pumps: List[str]
    pump_xy: np.ndarray         # [P, 2] m, the pump's suction node
    catch_pts: List[np.ndarray]  # per junction [k, 2] m: nearer half of each incident pipe
    catch_w: List[np.ndarray]    # per junction [k] m of pipe each point stands for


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
# Hazard: Behave elliptical fire, analytic arrival time
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EllipseFire:
    """A point-ignition elliptical fire (Behave FireSize), all SI.

    At ``tau`` seconds after ignition the burned area is the ellipse with
    semi-axes ``a tau`` (along the heading) and ``b tau``, centred ``c tau``
    ahead of the ignition (which sits at its rear focus). Growth stops at
    ``t_stop_s``.
    """
    x0: float
    y0: float
    t0_s: float                 # ignition, seconds after the episode starts
    t_stop_s: float             # growth stops (containment / weather change)
    heading_deg: float          # compass direction the head spreads towards
    a: float                    # m/s
    b: float                    # m/s
    c: float                    # m/s
    ros_head_m_s: float
    intensity_head_kw_m: float

    @classmethod
    def from_surface(cls, fire, x0, y0, t0_s, t_stop_s, heading_deg) -> "EllipseFire":
        a = (fire.ros_head_m_s + fire.ros_back_m_s) / 2.0
        return cls(float(x0), float(y0), float(t0_s), float(t_stop_s), float(heading_deg),
                   a, a / fire.length_to_width, a - fire.ros_back_m_s,
                   fire.ros_head_m_s, fire.fireline_intensity_kw_m)

    def _local(self, pts):
        p = np.asarray(pts, dtype=float).reshape(-1, 2) - (self.x0, self.y0)
        h = math.radians(self.heading_deg)
        d = np.array([math.sin(h), math.cos(h)])           # x east, y north
        return p @ d, p @ np.array([d[1], -d[0]])

    def _tau(self, pts) -> np.ndarray:
        """Seconds after ignition the front reaches each point (unbounded growth)."""
        u, v = self._local(pts)
        if self.a <= 0.0:
            return np.where((u == 0.0) & (v == 0.0), 0.0, np.inf)
        a2 = self.a ** 2
        qa = 1.0 - self.c ** 2 / a2
        qb = 2.0 * u * self.c / a2
        qc = -(u ** 2 / a2 + v ** 2 / self.b ** 2)
        return (-qb + np.sqrt(qb ** 2 - 4.0 * qa * qc)) / (2.0 * qa)

    def arrival_s(self, pts) -> np.ndarray:
        """Arrival time (s from episode start) at each point; inf if never reached."""
        tau = self._tau(pts)
        return np.where(tau <= self.t_stop_s - self.t0_s, self.t0_s + tau, np.inf)


# ---------------------------------------------------------------------------
# One scenario
# ---------------------------------------------------------------------------
def _uniform(rng, lo_hi) -> float:
    lo, hi = (float(x) for x in lo_hi)
    return float(rng.uniform(lo, hi)) if hi > lo else lo


def _step_at(t_s: float, dt_s: float) -> int:
    """First control step whose solve time (step * dt) is at or after ``t_s``."""
    return int(math.ceil(t_s / dt_s - 1e-9))


def build_chain_fire(rng: np.random.Generator, cfg: Dict[str, Any], tier: int,
                     geo: Geometry, horizon_steps: int, dt_minutes: int,
                     max_tries: int = 200) -> Dict[str, Any]:
    """Sample one fire and its impacts. Returns ``{"bursts", "impacts", "metadata"}``.

    Ignitions that do not reach a consumer junction early enough for an engine
    to draw before the horizon are resampled: they pose no control problem.
    """
    dt_s = dt_minutes * 60.0
    horizon_s = horizon_steps * dt_s
    weather = cfg["tiers"][tier]
    moisture = MOISTURE_SCENARIOS[weather["moisture"]]
    fuels = cfg["fuel_models"]
    codes = sorted(fuels)
    probs = np.array([float(fuels[k]) for k in codes])
    all_catch = np.vstack(geo.catch_pts)
    splits = np.cumsum([len(c) for c in geo.catch_pts])[:-1]
    # latest first arrival that still lets the slowest response start a draw;
    # arrival and response are each rounded up to the step grid
    latest_s = horizon_s - (_step_at(float(max(cfg["response"]["response_minutes"])) * 60.0,
                                     dt_s) + 1) * dt_s
    lo = geo.xy[geo.consumer].min(axis=0) - float(cfg["ignition_buffer_m"])
    hi = geo.xy[geo.consumer].max(axis=0) + float(cfg["ignition_buffer_m"])

    for attempt in range(max_tries):
        fuel = codes[int(rng.choice(len(codes), p=probs / probs.sum()))]
        wind = _uniform(rng, weather["wind_20ft_m_s"])
        heading = float(rng.uniform(0.0, 360.0))
        surf = surface_fire(fuel, moisture, wind, wind_height="20ft")
        t0 = _uniform(rng, cfg["ignition_hours"]) * 3600.0
        t_stop = t0 + _uniform(rng, cfg["spread_duration_hours"]) * 3600.0
        x0, y0 = rng.uniform(lo, hi)
        fire = EllipseFire.from_surface(surf, x0, y0, t0, t_stop, heading)
        catch_arr = np.split(fire.arrival_s(all_catch), splits)
        first = np.array([a.min() for a in catch_arr])
        reached = np.flatnonzero(geo.consumer & (first < horizon_s))
        if reached.size and first[reached].min() < latest_s:
            break
    else:
        raise RuntimeError(f"no fire reached the network in {max_tries} ignitions; "
                           "widen ignition_hours / spread_duration_hours or the tier winds")

    order = reached[np.argsort(first[reached], kind="stable")]
    arr_step = {int(i): _step_at(float(first[i]), dt_s) for i in order}

    # --- damage: each service placed on the catchment by pipe length ---------
    # A lost structure stops consuming domestic demand from its leak's start
    # (the env derives that from n_services_lost / n_services).
    dmg = cfg["damage"]
    coef_one = meter_coef_si(float(dmg["service_flow_gpm"]), float(dmg["service_loss_psi"]))
    # demand per service: the consumer base demand over the system's connections
    srv_lps = float(geo.base_lps[geo.consumer].sum()) / float(dmg["service_connections"])
    leaks = []
    burned_out: Dict[int, int] = {}     # step by which a site's structures have burned
    for i in order:
        n_srv = max(1, round(float(geo.base_lps[i]) / srv_lps))
        w = geo.catch_w[i]
        t_srv = catch_arr[i][rng.choice(w.size, size=n_srv, p=w / w.sum())]
        lost = t_srv[(rng.random(n_srv) < float(dmg["structure_loss_prob"])) & (t_srv < horizon_s)]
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
    # The front's first contact with the station's buffer disk: at ignition if
    # the disk holds it, else on the rim, the fire being convex and growing.
    # 720 rim points leave a sagitta under 1 mm.
    buf = float(dmg["power_loss_buffer_m"])
    th = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    rim = buf * np.c_[np.sin(th), np.cos(th)]
    for p, pxy in zip(geo.pumps, geo.pump_xy):
        t = (fire.t0_s if math.hypot(fire.x0 - pxy[0], fire.y0 - pxy[1]) <= buf
             else float(fire.arrival_s(pxy + rim).min()))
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
            "hazard": {**asdict(fire), "fuel_model": fuel, "moisture_scenario": weather["moisture"],
                       "wind_20ft_m_s": wind, "flame_length_head_m": surf.flame_length_m,
                       "length_to_width": surf.length_to_width},
            "ignition_attempts": attempt + 1,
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
