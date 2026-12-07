"""Animated network state over the demand cycle: pressures, actuators, demand.

One GIF per network, in the visual language of ``../salhab_tunable`` (via
``figures/common.py``): navy pipes, black square sources, and a sequential
viridis pressure ramp running from the service-band floor to the cap.

Layout, left to right::

    MAP                          | DEMAND       total system demand vs time
      pipes + junctions          | BAND         min / median / max pressure
      coloured by pressure,      |              against the [floor, cap] band
      actuators overlaid         | ACTUATORS    what each device is doing

Why the node ramp is SEQUENTIAL over the band
---------------------------------------------
``figures.common.floor_anchored_norm`` is diverging and symmetric about the floor,
which is right for the BARE field in Figure 1 where nodes sit far below it. It is
wrong here for two reasons. A verified design never goes below the floor, so half a
diverging map is dead. And the quantity being shown is one-sided — metres held ABOVE
the floor — the design's excess pressure.

So the ramp runs sequentially from the floor to the cap:

    dark      AT the floor         — the operating target
    bright    at the 55 m cap      — headroom being thrown away
    crimson   outside the band     — illegal, and drawn as an alarm, not a shade

Sequential also keeps red and blue free for the DEVICES, which is exactly why
``../salhab_tunable``'s Fig. S4 pairs its Reds/Blues actuator glyphs with a
sequential viridis pressure field rather than a diverging one. Dark is good, and it
is good in a way that is literally the objective function; the shaded wedge in the
middle-right panel is the same wasted head plotted against time.

Actuator glyphs — the ../salhab_tunable device convention
---------------------------------------------------------
Taken from that repo's ``src/cl_wdn/plotting.py``, the source of the actuator
encoding in its Supplementary Fig. S4 (activity keyframes) and main-text Figs. 3-4,
and ported into ``figures/common.py`` so both repos draw devices the same way:

* **the icon SHAPE carries the device class** — the P&ID centrifugal-pump body for a
  pump, the bowtie for a valve, from ``figures/assets/{pump,TCV}.svg``;
* **size is installed CAPACITY** — the head the device is sized to move — fixed for
  the whole cycle;
* **colour intensity is what the device is doing NOW**, as a fraction of its own
  peak, along the class ramp — truncated ``Reds`` for pumps, truncated ``Blues`` for
  valves, held away from white so the faintest device stays visible and below navy so
  a strong valve never reads as a source square;
* **every mapping carries its own colorbar**, one per class, stacked pump-above-valve.

The one place this departs from that repo is WHICH quantity the intensity carries,
and the departure is forced by the design rather than chosen. There, the sizing field
modulates head, so head gain/loss is both the capacity and the output and the ratio
moves. Here head is the variable the design HOLDS: a PRV pins its outlet head — that
identity is what the design is built on. Across the day every device's head stays
close to its own maximum, so an intensity mapped from head would sit pinned near full
on every glyph, every frame, and show nothing at all.

What moves is THROUGHPUT, tracking the demand pattern. So
the intensity is the flow each device is passing as a fraction of its own peak over
the cycle. Head is the bottom-right panel, where its flatness is the point.

Two additions this package needs and that repo does not have. Where one host pipe
carries both a pump and a valve the two icons are offset in opposite directions along
the pipe, exactly as Fig. S4 does for its dual-role edges. And a device that is NOT
REGULATING is pinned to the pale FLOOR of its own class ramp — very light blue for a
valve, very light red for a pump — whatever flow it happens to be passing. EPANET
calls a valve Active only while it is holding its setpoint; Open (out of authority)
and Closed (a removed pipe wearing a valve's name) are both "not regulating", and
both read as an absent device rather than a working one. A pump is paled only
when it is Closed, since a pump has no Active state to lose. That distinction is
invisible in the pressure statistics, so it is drawn.

The regime lives in the FILL, never on the glyph EDGE: an alarm colour on a device
that is merely idle reads as a fault, and on this figure red means a BAND BREACH and
nothing else. The outline is neutral on every glyph and carries no information.

Sources — a reservoir is not a tank
-----------------------------------
``../salhab_tunable`` draws every source the same way because its array ``Network``
has only one kind. EPANET has two, and they are not the same object:

* a **RESERVOIR** is an infinite head at a fixed grade. It has no state — it cannot
  run down and it cannot fill — so it stays the solid black square that repo uses.
  Beware the naming: classify by node type, never by name — a source *called*
  ``T-*`` can be a RESERVOIR, and then it draws as a square like any other.
* a **TANK** is finite storage, and its level is the only node quantity on this
  figure that integrates the whole day instead of reporting an instant. It is drawn
  as a **capsule** — the stadium a ground storage tank actually is in elevation —
  filled in the same black to its current level. For a cylinder the stored volume is
  proportional to level, so the fill reads linearly as volume; ``min_level`` is
  empty and ``max_level`` is full, i.e. the fill is the fraction of USABLE storage
  rather than of the shell.

morganfield has three tanks (T-1/T-2/T-3); the day starts with all three full.

Static setpoints do not mean static devices: a PRV holds its outlet pressure flat
while its dissipation swings with demand, and that is what the bottom-right panel
plots, on the same two class colours.

Run::

    python figures/anim/make_zoned_animation.py                    # all networks
    python figures/anim/make_zoned_animation.py -n morganfield
    python figures/anim/make_zoned_animation.py --stride 4 --fps 15     # coarse/quick
    python figures/anim/make_zoned_animation.py --basemap          # satellite
"""
from __future__ import annotations

# --- repo-root bootstrap -------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# -------------------------------------------------------------------------

import argparse
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

STATUS_CLOSED, STATUS_OPEN, STATUS_ACTIVE = 0, 1, 2

# Glyph encoding: ../salhab_tunable's, via figures.common (see the module docstring).
# Marker SIZE is the device's installed capacity, fixed all cycle; marker OPACITY
# along the class ramp is what it is doing right now as a fraction of that capacity.
# An idle device stays faintly visible rather than vanishing, so the eye tracks the
# same device all the way through.
#
# The class colours are that repo's truncated Reds/Blues rather than this repo's
# Okabe-Ito pair. They can collide with the node ramp — the nodes here are
# viridis — so the glyphs are lifted off it: they carry the SVG device shapes, a
# drawn edge, and a size no junction marker reaches, and the map's own colorbar sits
# on the opposite side from theirs.
S_MIN, S_MAX = 60.0, 340.0

TANK_W_FRAC, TANK_H_FRAC = 0.021, 0.036
"""Tank capsule width and height, as a fraction of the map's x-extent."""

GLYPH_EDGE, GLYPH_EDGE_LW = "0.35", 0.5
"""Neutral outline, identical on every device and every frame. The edge deliberately
carries NO information: the regime lives in the fill (see the module docstring)."""

VALVE_GLYPH_SCALE = 1.6
"""The bowtie encloses less ink than the pump body at equal ``s``; Fig. S4 applies
the same 1.6x so the two classes read at comparable weight."""

DUAL_ROLE_OFFSET = 0.18
"""Fraction of pipe length each icon is pushed along a host that carries both."""

NODE_CMAP = "viridis"
"""Sequential on purpose — see the module docstring. Same choice, for the same
reason, as ``../salhab_tunable``'s Fig. S4."""

OUT_OF_BAND = "#d7191c"
"""Anything outside ``[floor, cap]``. A band breach is not a shade of the ramp, it is
a failure, so it is drawn in a colour the ramp never reaches."""

FPS = 12
GIF_STRIDE = 1
"""Steps per frame. 1 = every one of the 288 five-minute steps of the day.

The scored block is DAY_STEPS + 1 = 289 samples because it carries both ends of the
day, and 00:00 and 24:00 are the same instant — so the wrap sample is dropped and the
GIF holds exactly 288 distinct frames that loop without a stutter.
"""


def _capsule(x, y, w, h, n=24):
    """Stadium outline centred on ``(x, y)``: a rectangle capped by two semicircles.

    The shape a ground storage tank actually is in elevation, and the shape a fill
    can be read off linearly — for a cylinder the stored volume is proportional to
    level, so a half-full capsule is half the usable volume.
    """
    r = w / 2.0
    hh = max(h / 2.0 - r, 0.0)
    th = np.linspace(0.0, np.pi, n)
    top = np.column_stack((x + r * np.cos(th), y + hh + r * np.sin(th)))
    bot = np.column_stack((x - r * np.cos(th), y - hh - r * np.sin(th)))
    return np.vstack((top, bot))


def _capsule_marker():
    """The capsule as a unit-box marker Path, for the legend."""
    from matplotlib.path import Path

    v = _capsule(0.0, 0.0, 2.0 * TANK_W_FRAC / TANK_H_FRAC, 2.0)
    return Path(v / 2.0, closed=True)


def _regulating(kind, status):
    """Is the device exercising its authority at this step?

    EPANET reports a valve Active only while it is holding its setpoint; Open means
    the inlet head fell below it and Closed means it is passing nothing at all. A
    pump has no Active state — it is running or it is shut — so only Closed idles it.
    A missing status column is read as working, so a model without one draws every
    device as regulating.
    """
    if not np.isfinite(status):
        return True
    return status != STATUS_CLOSED if kind == "pump" else status == STATUS_ACTIVE


def _sizes(caps, cap_max):
    caps = np.asarray(caps, dtype=float)
    return S_MIN + (S_MAX - S_MIN) * np.clip(caps / max(cap_max, 1e-9), 0.0, 1.0)


def _series(res, frame, key, name):
    """One link/node column as a float array, or None when absent."""
    df = res.link[key] if frame == "link" else res.node[key]
    return df[name].values.astype(float) if name in df.columns else None


def collect(network: str):
    """Everything one animation needs, from the shipped artifacts."""
    import wntr
    import yaml

    from scripts.eps import DAY_STEPS, pressures, real_junctions, run

    d = _Path(_REPO_ROOT) / "data" / "networks" / network
    model = d / f"{network}.inp"
    if not model.exists():
        raise SystemExit(f"no shipped model for {network} — {model} does not exist")

    wn = wntr.network.WaterNetworkModel(str(model))
    wn.options.hydraulic.demand_model = "DD"
    # One day: that is all the demand there is (288 pattern points at 300 s), and it
    # is the window the design is scored on — from t=0, tanks full.
    res = run(wn, hours=24.0)

    rj = real_junctions(wn)
    n_all = res.node["pressure"].shape[0]
    # The day drawn starts at t=0, the DEFINED initial condition: tanks full (the
    # shipped .inp carries ``init_level = max_level``), so the storage capsules start
    # full rather than part-way through some earlier day.
    sl = slice(0, DAY_STEPS + 1)
    P = pressures(res, rj)[sl]                            # (steps, nodes)

    # THE CONTRACT BAND, scored by the env from configs/env.yaml ([25, 55]).
    _e = yaml.safe_load((d / "configs" / "env.yaml").read_text())
    floor = float(_e["service_pressure_min_m"])
    cap = float(_e["service_pressure_max_m"])

    # geometry — junctions with real coordinates only
    from figures.common import valid_mask

    C = np.array([wn.get_node(j).coordinates or (0.0, 0.0) for j in rj], dtype=float)
    keep = valid_mask(C)
    rj = [j for j, k in zip(rj, keep) if k]
    P = P[:, keep]
    C = C[keep]

    segs = []
    for _nm, link in wn.links():
        if _nm not in wn.pipe_name_list:
            continue
        a = wn.get_node(link.start_node_name).coordinates
        b = wn.get_node(link.end_node_name).coordinates
        if a and b and valid_mask(np.array([a, b])).all():
            segs.append([a, b])

    # A RESERVOIR is an infinite head — it has no state to draw, so it stays a
    # solid square. A TANK is finite storage whose level is the one node quantity
    # in this figure that integrates the whole day rather than reporting an
    # instant, so it gets a capsule drawn at its current fill.
    resv = []
    for r in wn.reservoir_name_list:
        c = wn.get_node(r).coordinates
        if c and valid_mask(np.array([c])).all():
            resv.append(c)

    tanks = []
    for t in wn.tank_name_list:
        T = wn.get_node(t)
        c = T.coordinates
        if not (c and valid_mask(np.array([c])).all()):
            continue
        # wntr reports a tank's "pressure" as head minus elevation, i.e. the water
        # LEVEL above its own floor — verified against init_level on all three
        # morganfield tanks. Fill is the fraction of USABLE storage, so an empty
        # capsule means the tank is at min_level and has nothing left to give,
        # not that it is physically dry.
        level = _series(res, "node", "pressure", t)
        level = level[sl] if level is not None else np.full(P.shape[0], np.nan)
        lo, hi = float(T.min_level), float(T.max_level)
        area = np.pi * (float(T.diameter) / 2.0) ** 2
        tanks.append({
            "id": t,
            "xy": (float(c[0]), float(c[1])),
            "fill": np.clip((level - lo) / max(hi - lo, 1e-9), 0.0, 1.0),
            "volume_m3": level * area,
            "usable_m3": (hi - lo) * area,
        })

    # demand
    total = (res.node["demand"][wn.junction_name_list].values[sl].sum(axis=1)
             * 1000.0)

    # actuators
    spec = yaml.safe_load((d / "actuator_spec.yaml").read_text())["actuators"]
    acts = []
    for e in spec:
        link = wn.get_link(e["id"])
        u, v = link.start_node_name, link.end_node_name
        cu = wn.get_node(u).coordinates
        cv = wn.get_node(v).coordinates
        if not (cu and cv):
            continue
        head_u = _series(res, "node", "head", u)[sl]
        head_v = _series(res, "node", "head", v)[sl]
        status = _series(res, "link", "status", e["id"])
        status = status[sl] if status is not None else np.full(P.shape[0], np.nan)
        flow = _series(res, "link", "flowrate", e["id"])
        flow = (flow[sl] * 1000.0) if flow is not None else np.zeros(P.shape[0])
        # A pump ADDS head, a valve DISSIPATES it: one signed "activation".
        act = (head_v - head_u) if e["type"] == "pump" else (head_u - head_v)
        # Across a CLOSED valve the two sides are hydraulically decoupled, so the
        # head difference is not a dissipation at all — morganfield's isolators
        # read -72 m that way. Blank those steps instead of plotting a fiction.
        act = np.where(status == STATUS_CLOSED, np.nan, act)
        acts.append({
            "id": e["id"],
            "kind": e["type"],
            "role": e.get("role", "zone"),
            "host": e.get("host_pipe", ""),
            "xy": ((cu[0] + cv[0]) / 2.0, (cu[1] + cv[1]) / 2.0),
            "ends": (tuple(cu), tuple(cv)),
            "activation": act,
            "status": status,
            "flow": flow,
            "setting": (float(e.get("lift_m", 0.0)) if e["type"] == "pump"
                        else float(e.get("initial_setting_m", 0.0))),
        })

    return {"network": network, "rj": rj, "P": P, "C": C, "segs": segs,
            "resv": np.array(resv, dtype=float) if resv else np.zeros((0, 2)),
            "tanks": tanks,
            "total": total, "acts": acts, "floor": floor, "cap": cap,
            "wn": wn}


def animate(data, out_path, stride=GIF_STRIDE, fps=FPS, basemap=False, dpi=110):
    from figures.common import (PIPE_COLOR, P_MIN, SOURCE_COLOR, activity_cmap,
                                add_scale_bar, draw_satellite_basemap, glyph_colors,
                                glyph_rgba, icon_marker, mercator_m_per_unit,
                                square_extent, to_web_mercator)

    PUMP_COLOR, VALVE_COLOR = glyph_colors()

    P, C, acts = data["P"], data["C"], data["acts"]
    floor, cap = data["floor"], data["cap"]
    n_steps = P.shape[0]
    hours = np.arange(n_steps) * 5.0 / 60.0
    frames = list(range(0, n_steps, stride))
    # The block closes the cycle: its last sample is 24:00, which IS 00:00. Keeping
    # both makes the loop stutter on a repeated frame, so the wrap is dropped.
    if len(frames) > 1 and abs(float(hours[frames[-1]]) - 24.0) < 1e-9:
        frames.pop()

    # project only when a basemap is wanted; raw survey feet are fine otherwise
    if basemap:
        C = to_web_mercator(C)
        segs = [to_web_mercator(np.array(s)) for s in data["segs"]]
        resv = to_web_mercator(data["resv"]) if len(data["resv"]) else data["resv"]
        tank_xy = (to_web_mercator(np.array([t["xy"] for t in data["tanks"]]))
                   if data["tanks"] else np.zeros((0, 2)))
        act_xy = to_web_mercator(np.array([a["xy"] for a in acts])) if acts else None
        act_ends = (to_web_mercator(np.array([e for a in acts for e in a["ends"]]))
                    .reshape(-1, 2, 2) if acts else None)
    else:
        segs = [np.array(s) for s in data["segs"]]
        resv = data["resv"]
        tank_xy = (np.array([t["xy"] for t in data["tanks"]], dtype=float)
                   if data["tanks"] else np.zeros((0, 2)))
        act_xy = np.array([a["xy"] for a in acts]) if acts else None
        act_ends = np.array([a["ends"] for a in acts], dtype=float) if acts else None

    plt.rcParams.update({"font.size": 10, "font.family": "serif",
                         "mathtext.fontset": "cm", "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(13.2, 7.0), dpi=dpi)
    # left=0.075 reserves a GUTTER for the two flow colorbars. Inset INTO the map
    # panel they would sit on top of the network wherever it reaches the left edge.
    # wspace=0.24 keeps the pressure colorbar and its floor label clear of both the
    # map and the right-hand column; bottom=0.105 leaves room for the footer.
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0],
                          hspace=0.46, wspace=0.24,
                          left=0.075, right=0.925, top=0.90, bottom=0.135)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_dem = fig.add_subplot(gs[0, 1])
    ax_bnd = fig.add_subplot(gs[1, 1])
    ax_act = fig.add_subplot(gs[2, 1])

    # ---- map ------------------------------------------------------------
    ax_map.add_collection(LineCollection(segs, colors=PIPE_COLOR, linewidths=0.55,
                                         alpha=0.55, zorder=1))
    if basemap:
        ext = square_extent(C[:, 0], C[:, 1])
    else:
        # Fill the panel: a square extent leaves a wide network floating in space.
        # 7 %, not 4 %: node markers and actuator glyphs have PIXEL size, so a node
        # sitting exactly on the data limit is drawn half outside the axes and reads
        # as a cropped network.
        # Extent from EVERYTHING DRAWN, not just the scored junctions.
        #
        # ``C`` holds the real J-* coordinates, but the LineCollection draws every
        # pipe — including the ones running out to reservoirs, tanks and the KYPIPE
        # assembly nodes, which sit OUTSIDE the J-* hull. Sizing the axes to C alone
        # clips those: morganfield's northern transmission spur runs to a node
        # beyond the junction bounding box and would be cut off at the panel edge.
        _pts = [C]
        if segs:
            _pts.append(np.asarray([p for seg in segs for p in seg], dtype=float))
        for _extra in (act_xy, tank_xy, resv, act_ends):
            _a = np.asarray(_extra, dtype=float) if _extra is not None else None
            if _a is not None and _a.size:
                _pts.append(_a.reshape(-1, 2))
        A = np.vstack([a for a in _pts if a.size])
        A = A[np.isfinite(A).all(axis=1)]
        padx = 0.07 * (float(np.ptp(A[:, 0])) or 1.0)
        pady = 0.07 * (float(np.ptp(A[:, 1])) or 1.0)
        ext = (A[:, 0].min() - padx, A[:, 1].min() - pady,
               A[:, 0].max() + padx, A[:, 1].max() + pady)
    ax_map.set_xlim(ext[0], ext[2])
    ax_map.set_ylim(ext[1], ext[3])
    if basemap:
        draw_satellite_basemap(ax_map, ext)
        add_scale_bar(ax_map, mercator_m_per_unit(0.5 * (ext[1] + ext[3])))
    ax_map.set_aspect("equal")
    ax_map.set_xticks([]); ax_map.set_yticks([])
    for s in ax_map.spines.values():
        s.set_visible(False)

    # Sequential across the band: dark IS the target. See module docstring.
    import matplotlib as _mpl
    norm = Normalize(vmin=floor, vmax=cap)
    cmap = _mpl.colormaps[NODE_CMAP].with_extremes(under=OUT_OF_BAND,
                                                  over=OUT_OF_BAND)
    # salhab_tunable's density tiers, so a 259-node map does not turn into a blob.
    n_nodes = C.shape[0]
    ns = 12.0 if n_nodes > 400 else (28.0 if n_nodes > 100 else 70.0)
    nodes = ax_map.scatter(C[:, 0], C[:, 1], c=P[0], cmap=cmap, norm=norm,
                           s=ns, linewidths=0.3, edgecolors="0.25", zorder=3)
    # The node currently closest to the floor is named in the title bar ("tightest:
    # J-xx at +y m over floor"), never ringed on the map: red is reserved for a BAND
    # BREACH on this figure, and a ring drawn in the alarm colour around a junction
    # that is merely the lowest LEGAL one reads as a violation.
    if len(resv):
        ax_map.scatter(resv[:, 0], resv[:, 1], marker="s", s=64,
                       facecolor=SOURCE_COLOR, edgecolor="w", linewidths=0.7,
                       zorder=5)

    # Tank capsules. Sized in DATA units off the x-extent, which is safe because
    # ax_map is equal-aspect, so the capsule keeps its shape at any zoom.
    tanks = data["tanks"]
    tank_fills = []
    if len(tank_xy):
        from matplotlib.patches import Polygon, Rectangle

        span = float(ext[2] - ext[0]) or 1.0
        tw, th = TANK_W_FRAC * span, TANK_H_FRAC * span
        for (tx, ty) in tank_xy:
            shell = Polygon(_capsule(tx, ty, tw, th), closed=True, facecolor="w",
                            edgecolor=SOURCE_COLOR, linewidth=0.9, zorder=5)
            ax_map.add_patch(shell)
            # Same ink as a reservoir square: black IS the water. What the capsule
            # adds is how much of it is left.
            water = Rectangle((tx - tw / 2.0, ty - th / 2.0), tw, 0.0,
                              facecolor=SOURCE_COLOR, edgecolor="none", zorder=5.1)
            water.set_clip_path(shell)
            ax_map.add_patch(water)
            tank_fills.append((water, th))

    cb = fig.colorbar(nodes, ax=ax_map, fraction=0.030, pad=0.055, shrink=0.62,
                      aspect=26, extend="both")
    cb.set_label("gauge pressure [m]  ·  dark = on the floor, bright = head wasted",
                 fontsize=7)
    cb.ax.tick_params(labelsize=7)
    # The floor annotation idiom from salhab_tunable: colorbar axes are in DATA
    # units, so the level can be drawn directly and labelled off the y-transform.
    # The ramp BEGINS at the floor, so the label goes at the bottom of the bar
    # and the shared service-band floor P_MIN is named only when the config's
    # floor differs from it.
    note = (f"{floor:g} m floor " if abs(floor - P_MIN) <= 1e-6
            else f"{floor:g} m floor\n(band floor {P_MIN:g}) ")
    cb.ax.text(-0.9, floor, note, fontsize=6.0, va="center", ha="right",
               linespacing=1.2, transform=cb.ax.get_yaxis_transform())
    cb.ax.axhline(cap, color="k", lw=1.0, ls="--")

    # ---- actuator glyphs (../salhab_tunable convention) -----------------
    pump_i = [i for i, a in enumerate(acts) if a["kind"] == "pump"]
    valve_i = [i for i, a in enumerate(acts) if a["kind"] != "pump"]
    # Capacity = the largest head this device is sized to move, which is what its SIZE
    # encodes for the whole animation.
    caps = np.array([np.nanmax(np.abs(a["activation"])) if
                     np.any(np.isfinite(a["activation"])) else 0.0 for a in acts])
    cap_max = float(np.nanmax(caps)) if len(caps) else 1.0
    # Throughput drives the colour intensity frame by frame. It is normalised per
    # device against its OWN peak, so each one uses the full ramp across the day
    # rather than being flattened by whichever station happens to be the largest.
    duty = np.array([float(np.nanmax(np.abs(a["flow"]))) if len(a["flow"]) else 0.0
                     for a in acts])

    # A host pipe carrying BOTH a pump and a valve would stack them at one midpoint,
    # so they are pushed apart along the pipe — Fig. S4's treatment of its dual-role
    # edges.
    if act_xy is not None and len(acts):
        by_host = {}
        for i, a in enumerate(acts):
            by_host.setdefault(a.get("host") or a["id"], []).append(i)
        for host, idx in by_host.items():
            kinds = {acts[i]["kind"] for i in idx}
            if len(idx) < 2 or len(kinds) < 2:
                continue
            for i in idx:
                vec = act_ends[i, 1] - act_ends[i, 0]
                sign = -1.0 if acts[i]["kind"] == "pump" else 1.0
                act_xy[i] = act_xy[i] + sign * DUAL_ROLE_OFFSET * vec

    glyphs, gidx = {}, {}
    # The valve sits UNDER the pump, as in Fig. S4: on a dual-role host the pump is
    # the device doing the work the eye should land on first.
    if act_xy is not None and len(valve_i):
        glyphs["valve"] = ax_map.scatter(
            act_xy[valve_i, 0], act_xy[valve_i, 1], marker=icon_marker("TCV.svg"),
            s=_sizes(caps[valve_i], cap_max) * VALVE_GLYPH_SCALE,
            facecolor=VALVE_COLOR, edgecolor=GLYPH_EDGE, linewidths=GLYPH_EDGE_LW,
            zorder=6)
        gidx["valve"] = valve_i
    if act_xy is not None and len(pump_i):
        glyphs["pump"] = ax_map.scatter(
            act_xy[pump_i, 0], act_xy[pump_i, 1], marker=icon_marker("pump.svg"),
            s=_sizes(caps[pump_i], cap_max), facecolor=PUMP_COLOR,
            edgecolor=GLYPH_EDGE, linewidths=GLYPH_EDGE_LW, zorder=8)
        gidx["pump"] = pump_i

    # One colorbar per device class, stacked pump above valve, each showing the ramp
    # the icons actually render as. A mapping gets a colorbar; these are the mappings.
    # FIGURE axes in the left gutter the gridspec reserves, not insets into the map:
    # inset bars are drawn ON TOP of the network wherever it reaches the panel's left
    # edge. Ticks and label go to the RIGHT of each bar so they read into the gutter's
    # free space rather than off the figure. ``location`` has to be given at
    # construction — setting the tick side afterwards is overridden by the colorbar's
    # own layout.
    for key, color, y0 in (("pump", PUMP_COLOR, 0.56), ("valve", VALVE_COLOR, 0.16)):
        if key not in glyphs:
            continue
        cax = fig.add_axes([0.020, y0, 0.010, 0.30])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0.0, 1.0),
                                                cmap=activity_cmap(color)), cax=cax,
                          location="right")
        cb.set_label(f"{'pump' if key == 'pump' else 'PRV'}: flow, fraction of its "
                     f"peak", fontsize=6.5, labelpad=2)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=6, pad=1)
        cb.outline.set_linewidth(0.5)

    from matplotlib.lines import Line2D
    ax_map.legend(handles=[
        Line2D([], [], ls="none", marker="s", mfc="k", mec="w", ms=7,
               label="reservoir"),
        Line2D([], [], ls="none", marker=icon_marker("pump.svg"), mfc=PUMP_COLOR,
               mec=GLYPH_EDGE, mew=GLYPH_EDGE_LW, ms=11, label="pump"),
        Line2D([], [], ls="none", marker=icon_marker("TCV.svg"), mfc=VALVE_COLOR,
               mec=GLYPH_EDGE, mew=GLYPH_EDGE_LW, ms=11, label="PRV"),
        # The floor of the ramp is a STATE, not merely a low number, so it gets its
        # own swatch: this is the exact fill an out-of-authority or shut device draws.
        Line2D([], [], ls="none", marker=icon_marker("TCV.svg"),
               mfc=glyph_rgba(VALVE_COLOR, [0.0])[0], mec=GLYPH_EDGE,
               mew=GLYPH_EDGE_LW, ms=11, label="not regulating"),
        *([Line2D([], [], ls="none", marker=_capsule_marker(), mfc="none",
                  mec="k", mew=0.9, ms=10, label="tank (fill = storage)")]
          if len(tank_xy) else []),
    ], loc="upper right", fontsize=7, frameon=True, framealpha=0.9,
        borderpad=0.4, handletextpad=0.5, labelspacing=0.35)
    # Figure coords, centred on the map's FINAL box (the colorbar has already stolen
    # its space by now), and wrapped onto two lines. Centred on ax_map.transAxes at
    # fontsize 7 this string is wider than the panel: it runs off the figure's left
    # edge and under the right-hand column.
    _mp = ax_map.get_position()
    fig.text(_mp.x0 + _mp.width / 2.0, 0.055,
             "glyph size $\\propto$ head it is sized to move   ·   colour intensity "
             "$\\propto$ flow it is passing now, as a fraction of its peak\n"
             "palest = not regulating (out of authority, or shut)",
             ha="center", va="top", fontsize=6.5, color="0.35", linespacing=1.4)

    # ---- demand ---------------------------------------------------------
    ax_dem.fill_between(hours, data["total"], color="#0072B2", alpha=0.22, lw=0)
    ax_dem.plot(hours, data["total"], color="#0072B2", lw=1.2)
    ax_dem.set_ylabel("demand [L/s]", fontsize=8)
    ax_dem.set_title("total system demand", fontsize=9, loc="left")

    # ---- band -----------------------------------------------------------
    pmin, pmed, pmax = P.min(axis=1), np.median(P, axis=1), P.max(axis=1)
    ax_bnd.axhline(floor, color="#D55E00", lw=1.2, ls="--")
    ax_bnd.axhline(cap, color="#D55E00", lw=1.2, ls="--")
    # Light fill only: a heavy band between min and max fills the whole panel
    # and hides the very traces it is meant to frame.
    ax_bnd.fill_between(hours, pmin, pmax, color="#0072B2", alpha=0.10, lw=0)
    # The wedge between the floor and the median IS the objective: head the network
    # is holding and throwing away. Shading it makes the quantity being minimised
    # the most visible thing in the panel.
    ax_bnd.fill_between(hours, floor, pmed, color="#D55E00", alpha=0.13, lw=0,
                        label="wasted head")
    ax_bnd.plot(hours, pmax, color="#0072B2", lw=1.1, label="max")
    ax_bnd.plot(hours, pmed, color="k", lw=1.3, label="median")
    ax_bnd.plot(hours, pmin, color="#D55E00", lw=1.4, label="min")
    ax_bnd.text(23.8, floor, f"floor {floor:g} m ", fontsize=6.5, va="top",
                ha="right", color="#D55E00")
    ax_bnd.text(23.8, cap, f"cap {cap:g} m ", fontsize=6.5, va="bottom",
                ha="right", color="#D55E00")
    ax_bnd.set_ylabel("pressure [m]", fontsize=8)
    mean_excess = float((P - floor).mean())
    ax_bnd.set_title(f"min / median / max over real J-* junctions   ·   "
                     f"mean {mean_excess:.2f} m over floor",
                     fontsize=9, loc="left")
    ax_bnd.set_ylim(floor - 6.0, cap + 6.0)
    # Below the floor line: the y-limits always leave a clear strip there, because a
    # verified design never puts a junction under it.
    ax_bnd.legend(fontsize=6.5, loc="lower center", ncol=4, frameon=True,
                  framealpha=0.85, borderpad=0.25, handlelength=1.2,
                  columnspacing=0.9)

    # ---- actuator activation (MEDIANS, twin axes) ------------------------
    # One median trace per DEVICE CLASS on its OWN axis, matching salhab_tunable's
    # operating-point panel. The twin axis is the point, not decoration: on a shared
    # scale spanning every device a PRV median's daily swing of a few metres is a flat
    # line, and a pump median's centimetre swing is invisible either way. Each class is
    # autoscaled to its own range so the shape reads.
    #
    # These are much flatter than salhab_tunable's schedule and that is the DESIGN,
    # not the plot. That field re-sets every actuator at all 288 steps; this one is a
    # fixed-setpoint zoned design — a PRV holds its outlet pressure, so what moves is
    # the FLOW beneath the setting, not the setting.
    # The residual swing is the flow-dependent part of the head each device moves.
    n_shut = 0
    live = {"pump": [], "prv": []}
    for a in acts:
        if np.all(~np.isfinite(a["activation"])):
            n_shut += 1                       # closed all day: nothing to draw
            continue
        live["pump" if a["kind"] == "pump" else "prv"].append(a["activation"])

    ax_prv = None
    handles = []
    with warnings.catch_warnings():           # all-NaN column -> nan, not a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        for kind, colour, label, axis in (
                ("pump", PUMP_COLOR, "median pump head added [m]", "left"),
                ("prv", VALVE_COLOR, "median PRV head lost [m]", "right")):
            if not live[kind]:
                continue
            A = np.vstack(live[kind])
            med = np.nanmedian(A, axis=0)
            if axis == "left":
                ax = ax_act
            else:
                ax = ax_act.twinx() if live["pump"] else ax_act
                ax_prv = ax if ax is not ax_act else None
            # Distinct dash: each class is centred on its OWN axis, so two flat
            # medians land at the same y and the second drawn hides the first.
            (ln,) = ax.plot(hours, med, color=colour, lw=1.6,
                            ls="-" if kind == "pump" else (0, (5, 2)),
                            label=f"{label}  (n={A.shape[0]})")
            handles.append(ln)
            ax.set_ylabel(label, fontsize=8, color=colour)
            ax.tick_params(axis="y", labelsize=7, labelcolor=colour)
            lo, hi = float(np.nanmin(med)), float(np.nanmax(med))
            swing = hi - lo
            # FLOOR the visible span. A fixed-setpoint design can have a genuinely
            # zero swing, and autoscaling to that
            # magnifies EPANET's convergence residual into what looks like structure.
            # At least 1 m, or 4 % of the level, so flat reads as flat and a real swing
            # still fills the panel.
            span = max(swing, 1.0, 0.04 * abs(0.5 * (lo + hi)))
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 0.65 * span, mid + 0.65 * span)
            note = ("flat (< 1 cm over the day)" if swing < 0.01
                    else f"swing {swing:.2f} m")
            ax.annotate(note, xy=(0.015 if axis == "left" else 0.985,
                                  0.06 if axis == "left" else 0.94),
                        xycoords="axes fraction", fontsize=6.0, color=colour,
                        ha="left" if axis == "left" else "right",
                        va="bottom" if axis == "left" else "top")
    if handles:
        # BELOW the axes: an in-axes legend can cover the median traces when the two
        # classes sit at opposite ends of their own scales.
        ax_act.legend(handles=handles, fontsize=6.0, loc="upper center", ncol=2,
                      bbox_to_anchor=(0.5, -0.30), frameon=False,
                      borderpad=0.2, handlelength=1.4, columnspacing=1.4)
    if n_shut:
        ax_act.text(0.995, -0.42, f"{n_shut} valve(s) shut all day (not counted)",
                    transform=ax_act.transAxes, ha="right", va="top",
                    fontsize=6.0, color="0.4")
    ax_act.set_xlabel("time of day [h]", fontsize=8)
    ax_act.set_title("actuator operating point  ·  median per class, own scale",
                     fontsize=9, loc="left")

    cursors = []
    if ax_prv is not None:                    # twin shares x; style it, don't re-grid
        ax_prv.set_xlim(0, 24)
    for ax in (ax_dem, ax_bnd, ax_act):
        # Time is always hours of day, never step index (salhab_tunable convention).
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        cursors.append(ax.axvline(0.0, color="crimson", lw=1.4, zorder=9))
    dots = [ax_dem.plot([], [], "o", color="crimson", ms=4.5, zorder=10)[0],
            ax_bnd.plot([], [], "o", color="k", ms=4.5, zorder=10)[0]]

    title = fig.suptitle("", fontsize=11, x=0.015, ha="left", family="monospace")

    def update(k):
        p = P[k]
        nodes.set_array(p)
        j = int(p.argmin())          # named in the title bar, not ringed on the map
        for key, colour in (("pump", PUMP_COLOR), ("valve", VALVE_COLOR)):
            if key not in glyphs:
                continue
            idx = gidx[key]
            frac = []
            for i in idx:
                a = acts[i]
                now, duty_i = a["flow"][k], duty[i]
                f = (0.0 if (not np.isfinite(now) or duty_i <= 1e-12)
                     else float(np.clip(abs(now) / duty_i, 0.0, 1.0)))
                # A device that is not regulating is drawn as an ABSENT device, not a
                # working one. Intensity means "exercising its authority", and a PRV
                # that has fallen out of authority is not, whatever flow it passes.
                frac.append(f if _regulating(a["kind"], a["status"][k]) else 0.0)
            glyphs[key].set_facecolor(glyph_rgba(colour, frac))
        for tk, (water, th_) in zip(tanks, tank_fills):
            f = float(tk["fill"][k])
            water.set_height(th_ * (0.0 if not np.isfinite(f) else f))
        for c in cursors:
            c.set_xdata([hours[k], hours[k]])
        dots[0].set_data([hours[k]], [data["total"][k]])
        dots[1].set_data([hours[k]], [pmed[k]])
        hh, mm = divmod(int(round(hours[k] * 60)), 60)
        title.set_text(
            f"{data['network']}   {hh:02d}:{mm:02d}   "
            f"demand {data['total'][k]:.2f} L/s   "
            f"pressure {p.min():.2f}–{p.max():.2f} m   "
            f"(band {floor:g}–{cap:g} m)   "
            f"excess now {float((p - floor).mean()):.2f} m   "
            f"tightest: {data['rj'][j]} at +{p.min() - floor:.2f} m over floor")
        return [nodes, *glyphs.values(), *(w for w, _ in tank_fills),
                *cursors, *dots, title]

    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / fps,
                         blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return len(frames)


def main() -> int:
    from scripts.common import NETWORKS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", "--network", action="append", choices=sorted(NETWORKS))
    ap.add_argument("--stride", type=int, default=GIF_STRIDE,
                    help="use every Nth 5-minute step (default 1 = every step)")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--basemap", action="store_true",
                    help="fetch a satellite basemap (needs network access)")
    args = ap.parse_args()

    outdir = _Path(_REPO_ROOT) / "figures" / "anim"
    for name in (args.network or sorted(NETWORKS)):
        print(f"[{name}] simulating…")
        data = collect(name)
        out = outdir / f"{name}_cycle.gif"
        n = animate(data, out, stride=args.stride, fps=args.fps,
                    basemap=args.basemap, dpi=args.dpi)
        size = out.stat().st_size / 1e6
        print(f"[{name}] wrote {out.relative_to(_Path(_REPO_ROOT))} "
              f"({n} frames, {size:.1f} MB, "
              f"{len(data['rj'])} junctions, {len(data['acts'])} actuators)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
