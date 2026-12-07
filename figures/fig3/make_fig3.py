"""Figure 3 — the generated wildfire scenarios, zoomed on the ignition point.

A hydraulics block (panels a and b) above a 1-row x 3-column grid of scenarios
(panel c) drawn straight from a shipped corpus
(``data/networks/<net>/scenarios/<set>/scenarios.jsonl``, ``--set``, default
``eval``):

  rows     the Kentucky network (Morganfield)
  columns  the severity TIERS 1 / 2 / 3, whose only effect is the cap on how many
           consumer junctions the fire is allowed to reach — 1 / 3 / 5
           (``fire.tier_overrides.<tier>.max_affected_nodes`` in
           ``data/scenario_configs/<net>_wildfire.yaml``; the caps are READ OFF the
           selected records, not hard-coded, so a regenerated corpus relabels
           itself)

Each panel is a satellite-backed map ZOOMED on the ignition junction, showing the
fire's geography: which consumer junctions burn, in what order the front reaches
them, and how far it got.

WHAT THE GENERATOR ACTUALLY DOES — the panel is a literal picture of it
(``scripts/data/generate_scenarios.py::_generate_propagation_event``):

  * one CONSUMER junction (``J-*``) ignites at ``start_step``;
  * a circular front expands from it at ``spread_rate_m_per_h`` (150 m/h on the
    shipped network) over GROUND, not over the pipe graph — node
    coordinates are converted from EPSG:3089 US survey feet with
    ``_FT_TO_M = 0.3048``;
  * a junction joins the fire the first step the front reaches it, at
    ``ceil(distance / rate)`` steps after ignition;
  * EVERY burning junction then draws the SAME ``fire_flow_per_node_lps`` —
    **31.5 L/s (500 US gpm) on morganfield**;
  * the tier cap keeps only the ``max_affected_nodes`` NEAREST burnable junctions,
    so a footprint is a disc of the nearest consumers.

Each ROW picks three real corpus scenarios that share ONE ignition junction, one
per tier, so all three panels of a row are the same window over the same town
block and the only thing that changes across the row is how far the fire was
allowed to get. Because the cap keeps the k nearest junctions, the footprints
USUALLY nest — tier 1's burning set inside tier 2's inside tier 3's — and the
selection prefers a triple where they do. Nesting is NOT guaranteed in general:
``duration_steps`` is drawn per scenario and a node whose arrival step exceeds it
is dropped (``offset >= duration_steps``), so a short tier-2 fire can burn fewer
junctions than a long tier-1 one. The selection is deterministic (see
``select_row``) and every panel is an unedited corpus record — nothing is
synthesised for the figure. ``--independent`` instead picks each cell's scenario
independently (the median scenario of that tier), which is the honest "three
unrelated draws" reading at the cost of the comparison.

Panel contents:

  satellite basemap  Esri World Imagery, desaturated and faded, fetched once per
                     distinct WINDOW — once per row in the default shared-ignition
                     mode, once per cell under ``--independent``
  pipes              navy, the shipped zoned model ``data/networks/<net>/<net>.inp``
  grey dots          consumer ``J-*`` junctions that do NOT burn in this scenario
  orange triangles   the BURNING junctions, shaded by the time the front reached
                     them (dark = ignition, pale = last to catch)
  dashed rings       the fire front at each step a new junction caught, with the
                     outermost labelled by its elapsed time and radius
  small glyphs       the shipped actuators (pump / PRV) and any fixed-head source
                     (reservoir square, tank capsule) inside the window — how close
                     the fire lands to a source is what decides whether it can be
                     served. Only glyph classes actually drawn reach the legend
  flow strip         under each map: total requested fire flow over the 24 h day —
                     the generator's ramp-up / plateau / knockdown profile, on the
                     ROW's peak scale, with the burning window shaded

TWO DISTANCES ARE PRINTED AND THEY DIFFER BY UP TO ONE 12.5 m STEP. The outermost
RING is the FRONT — ``12.5 m x steps`` — while the caption's "farthest node" (and
the shaded fill) is the REACH, the distance to the outermost junction that
actually burns. A junction catches once the front covers it, so the front at that
step is always >= its distance, by less than one step. Where they differ, a
consumer junction can sit inside the outermost ring WITHOUT burning: the TIER CAP
stopped that fire, not the front, which is why the outer label names the cap.

Only ``J-*`` junctions are drawn as sites, and only they can burn — the rule comes
from ``scripts.eps.real_junctions``, the canonical implementation, rather than
a second copy of the test. Every other junction is an assembly flange
(``I-AV-*``/``O-AV-*``/``I-V-*``/``O-V-*``/``I-Pump-*``) or an installer split node
(``MA_*``/``MB_*``); neither is a place where anything is on fire, and the
generator excludes them.

RED IS RESERVED in this repo's figures for a service-band breach and for the pump
CLASS colour inherited from salhab_tunable's truncated ``Reds``. Only the hydraulics
block carries pressure, and there red is the breach: the map's ramp below the floor
and the minimum-pressure trace where it falls under the floor. The tier panels carry
no pressure, so nothing in them is red except the pump glyph, which is that
sanctioned class colour; the fire itself is the orange ramp throughout
(truncated away from its darkest end so it cannot be confused with that pump red),
and every device glyph takes the neutral ``0.35`` edge that carries no information.

No hydraulics are solved here — this panel is about the scenario corpus, not the
network's response to it. The hydraulics row reads the response from the panel
cache built by ``figures/fig_panel/compute_panel_data.py``.

ONLY the plain run writes the deliverable ``figures/fig3/fig_corpus.{png,pdf}``. Every switch that
changes what is drawn adds itself to the stem, so a fast ``--no-basemap`` preview
or a ``--set stress`` diagnostic cannot silently replace the satellite figure.

Usage:
    python figures/fig3/make_fig3.py                # -> figures/fig3/fig_corpus.{png,pdf}
    python figures/fig3/make_fig3.py --independent  # unrelated ignition per cell
    python figures/fig3/make_fig3.py --set train    # draw from the train corpus
    python figures/fig3/make_fig3.py --no-basemap   # offline preview, own filename
"""
from __future__ import annotations

# --- repo-root bootstrap -------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
# -------------------------------------------------------------------------

import argparse
import json
import math
import time
import warnings
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from matplotlib.ticker import MaxNLocator

import figures.common as C
from scripts.eps import real_junctions
from scripts.common import NETWORKS  # noqa: F401  (pin guards on import)

warnings.filterwarnings("ignore")

ROOT = _REPO_ROOT
OUT = ROOT / "figures" / "fig3"

NETS = sorted(NETWORKS)              # morganfield only
TOWNS = {"morganfield": "Morganfield"}
TIERS = (1, 2, 3)

STEPS = 288
DT_MINUTES = 5
STEPS_PER_HOUR = 60.0 / DT_MINUTES      # the generator's own `sph`
FT_TO_M = 0.3048                        # generate_scenarios._FT_TO_M

FIRE_COLOR = "#ff8c00"                  # orange; red stays reserved for band breach
BREACH = "#d7191c"                      # below the service floor, and nothing else
FRONT_COLOR = "#b34700"                 # burnt orange, for the front rings
QUIET_JUNCTION = "#f2f2f2"              # consumer junction that does not burn
GLYPH_EDGE = "0.35"                     # every device edge, carrying no information
BASEMAP_ALPHA, BASEMAP_DESAT = 0.52, 0.45   # a zoomed panel can carry more imagery
BASEMAP_RETRIES = 2                     # tile servers rate-limit; fig1a does the same
WINDOW_MARGIN = 1.45                    # half-side = margin x farthest burning node
WINDOW_MIN_HALF_M = 260.0               # never zoom tighter than this (satellite)


# =========================================================================
# corpus
# =========================================================================

@dataclass
class Scenario:
    """One corpus record, reduced to what the panel draws."""
    scenario_id: str
    tier: int
    cap: int               # fire.metadata.max_affected_nodes — the tier's whole effect
    ignition: str
    burning: list          # junction ids, ordered by ignition step then id
    ignite_step: dict      # junction id -> absolute step it caught
    start_step: int
    duration_steps: int
    spread_rate_m_per_h: float
    reached_radius_m: float
    per_node_lps: float
    total_lps: np.ndarray  # (STEPS,) requested fire flow over the day


def _fire_total(burst: dict) -> np.ndarray:
    """Total requested fire flow per step, from the scenario's own profile."""
    out = np.zeros(STEPS)
    for s, byj in (burst.get("per_step_requested_lps") or {}).items():
        t = int(s)
        if 0 <= t < STEPS:
            out[t] = float(sum(byj.values()))
    return out


def load_corpus(net: str, scenario_set: str = "eval") -> list:
    """Every scenario of ``scenario_set``, as :class:`Scenario`."""
    path = ROOT / "data" / "networks" / net / "scenarios" / scenario_set / "scenarios.jsonl"
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            fire = r.get("fire") or {}
            md = fire.get("metadata") or {}
            events = md.get("events") or []
            bursts = fire.get("bursts") or []
            if not events or not bursts:
                continue
            ev, b = events[0], bursts[0]
            steps = {str(k): int(v) for k, v in (ev.get("ignition_step_by_j") or {}).items()}
            if not steps:
                continue
            out.append(Scenario(
                scenario_id=str(r["scenario_id"]),
                tier=int(md.get("tier", 0)),
                cap=int(md.get("max_affected_nodes", 0)),
                ignition=str(ev.get("ignition_junction", "")),
                burning=sorted(steps, key=lambda j: (steps[j], j)),
                ignite_step=steps,
                start_step=int(ev.get("start_step", b.get("t_start_step", 0))),
                duration_steps=int(ev.get("duration_steps", 0)),
                spread_rate_m_per_h=float(ev.get("spread_rate_m_per_h", 0.0)),
                reached_radius_m=float(ev.get("reached_radius_m", 0.0)),
                per_node_lps=float(ev.get("flow_per_junction_lps",
                                          md.get("fire_flow_per_node_lps", 0.0))),
                total_lps=_fire_total(b),
            ))
    return out


# =========================================================================
# selection
# =========================================================================

def select_row(corpus: list, xy_m: dict, junctions: list, independent: bool = False):
    """Pick this row's three scenarios — deterministically, from the corpus alone.

    Default (``independent=False``): the three scenarios SHARE one ignition
    junction, one per tier, so the row is one window and the tiers nest.

      1. per (ignition, tier) keep the scenario with the MOST burning junctions,
         ties by the lowest ``scenario_id``;
      2. keep only ignitions present in all three tiers AND in the model;
      3. rank them by, in order: hitting the tier caps exactly; the tiers nesting
         (tier 1 subset of tier 2 subset of tier 3); larger tier-3 then tier-2
         footprints; more consumer junctions within 500 m of the ignition (a fire
         in the built-up part of town, not on a lone stub); and finally the lowest
         tier-1 ``scenario_id``.

    ``independent=True``: each cell independently takes the MEDIAN scenario of its
    tier under the order ``(n_burning, reached_radius_m, scenario_id)`` — three
    unrelated draws, each with its own window. Ordering by reach alone can land on
    the degenerate tail, where fires fall short of the cap and a median-reach pick
    returns a "tier 3" smaller than its tier 1.

    Returns ``(ignition_or_None, {tier: Scenario})``; the ignition is ``None``
    exactly when the cells were chosen independently, so the caller can say so on
    the figure rather than asserting a shared ignition that is not there.
    """
    if independent:
        picked = {}
        for t in TIERS:
            pool = sorted((s for s in corpus
                           if s.tier == t and s.ignition in xy_m),
                          key=lambda s: (len(s.burning), s.reached_radius_m,
                                         s.scenario_id))
            if not pool:
                raise SystemExit(f"no tier-{t} scenario whose ignition junction is "
                                 f"in the model — is the corpus stale?")
            picked[t] = pool[len(pool) // 2]
        return None, picked

    best_by = {}                                   # (ignition, tier) -> Scenario
    for s in corpus:
        key = (s.ignition, s.tier)
        cur = best_by.get(key)
        if cur is None or (-len(s.burning), s.scenario_id) < (-len(cur.burning),
                                                              cur.scenario_id):
            best_by[key] = s

    ignitions = {ig for ig, _ in best_by if ig in xy_m}
    density = {}
    for ig in ignitions:
        o = xy_m[ig]
        density[ig] = sum(1 for j in junctions
                          if float(np.hypot(*(xy_m[j] - o))) <= 500.0)

    ranked = []
    for ig in sorted(ignitions):
        trio = {t: best_by.get((ig, t)) for t in TIERS}
        if any(v is None for v in trio.values()):
            continue
        ns = [len(trio[t].burning) for t in TIERS]
        exact = all(len(trio[t].burning) == trio[t].cap for t in TIERS)
        nested = all(set(trio[t].burning) <= set(trio[t + 1].burning) for t in (1, 2))
        ranked.append(((not exact, not nested, -ns[2], -ns[1], -density[ig],
                        trio[1].scenario_id), ig, trio))
    if not ranked:                                  # no shared ignition anywhere
        return select_row(corpus, xy_m, junctions, independent=True)
    ranked.sort(key=lambda r: r[0])
    _, ig, trio = ranked[0]
    return ig, trio


# =========================================================================
# geometry
# =========================================================================

def load_network(net: str):
    """Shipped model + Web-Mercator node positions + ground-metre positions."""
    import wntr

    wn = wntr.network.WaterNetworkModel(str(ROOT / "data" / "networks" / net / f"{net}.inp"))
    names = list(wn.node_name_list)
    raw = np.array([wn.get_node(n).coordinates for n in names], dtype=float)
    web = C.to_web_mercator(raw)
    W = {n: web[i] for i, n in enumerate(names)}
    M = {n: raw[i] * FT_TO_M for i, n in enumerate(names)}   # the generator's metres
    ok = C.valid_mask(raw)
    return wn, W, M, real_junctions(wn), web[ok]


def window(center_web, half_side_m: float):
    """Square Web-Mercator extent of ``half_side_m`` GROUND metres about a point."""
    mpu = C.mercator_m_per_unit(center_web[1])
    h = half_side_m / mpu
    return (center_web[0] - h, center_web[1] - h,
            center_web[0] + h, center_web[1] + h), mpu


def row_half_side(trio: dict, xy_m: dict, ignition: str) -> float:
    """Half-side that holds every tier's burning cluster with margin."""
    o = xy_m[ignition]
    far = 0.0
    for s in trio.values():
        for j in s.burning:
            if j in xy_m:
                far = max(far, float(np.hypot(*(xy_m[j] - o))))
    return max(WINDOW_MARGIN * far, WINDOW_MIN_HALF_M)


# =========================================================================
# drawing
# =========================================================================

def ignition_cmap():
    """Dark burnt orange at ignition, pale where the front arrived last.

    Truncated at 0.15 rather than 0.0 so its dark end stays unmistakably BROWN:
    the darkest slice of ``Oranges_r`` is close enough to the pump glyph's class
    red (``#8e0912``) to be confusable at print size.
    """
    return C.truncated_cmap("Oranges_r", 0.15, 0.68)


BURN_MARKER_S = 78.0                    # scatter area; sqrt(s) is its diameter in pt


def separable_markers(ax, xy_m: dict, burning: list, span_m: float) -> int:
    """How many burning junctions a reader can actually COUNT in this panel.

    Two junctions closer than half a marker diameter render as one blob, so a
    panel captioned "3 junctions burning" can show two triangles. Rather than
    move a marker off its real coordinates on a geographic figure, the caption
    says so.
    """
    if not burning:
        return 0
    box_pt = ax.get_position().width * ax.figure.get_figwidth() * 72.0
    if box_pt <= 0 or span_m <= 0:
        return len(burning)
    thresh_m = 0.5 * math.sqrt(BURN_MARKER_S) * span_m / box_pt
    parent = {j: j for j in burning}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(burning):
        for b in burning[i + 1:]:
            if float(np.hypot(*(xy_m[a] - xy_m[b]))) < thresh_m:
                parent[find(a)] = find(b)
    return len({find(j) for j in burning})


def draw_basemap(ax, ext, cache: dict):
    """Satellite tiles for ``ext``; fetched once per distinct window, then reused.

    Returns True if imagery was drawn. A MISS is not cached, so the caller can
    retry it — one transient egress hiccup would otherwise grey a whole row and
    ship silently.
    """
    key = tuple(np.round(ext, 3))
    hit = cache.get(key)
    if hit is not None:
        arr, img_ext = hit
        ax.imshow(arr, extent=img_ext, origin="upper", alpha=BASEMAP_ALPHA,
                  interpolation="bilinear", zorder=0)
        return True

    name = C.draw_satellite_basemap(ax, ext, alpha=BASEMAP_ALPHA, desat=BASEMAP_DESAT)
    if name is None or not ax.images:
        return False                # the caller greys it, and ONLY if the retries
    # `draw_satellite_basemap` greys the axes when every source fails. Undo that
    # on a later success: imagery composites at alpha 0.52, so leaving the grey
    # under it makes a retried panel 11 luminance levels darker than its siblings.
    ax.set_facecolor("white")
    im = ax.images[0]
    cache[key] = (np.asarray(im.get_array()), im.get_extent())
    return True


def draw_panel(ax, wn, W, junctions, scn: Scenario, ext, mpu, cmap, norm, drawn):
    """One map cell: pipes, quiet junctions, the fire, the front, the assets.

    ``drawn`` is a set the panel adds glyph-class names to, so the figure legend
    can carry only the classes that actually appear.
    """
    ax.set_xlim(ext[0], ext[2])
    ax.set_ylim(ext[1], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.6); sp.set_color("0.35")

    # pipes (LineCollection clips to the axes for free)
    segs = []
    for ln in wn.link_name_list:
        lk = wn.get_link(ln)
        a, b = W.get(lk.start_node_name), W.get(lk.end_node_name)
        if a is not None and b is not None:
            segs.append([a, b])
    # grey mains at the same opacity as the pressure map's
    ax.add_collection(LineCollection(segs, colors="0.25", linewidths=0.7,
                                     alpha=0.45, zorder=2))

    burning = [j for j in scn.burning if j in W]
    burnset = set(burning)
    quiet = np.array([W[j] for j in junctions if j not in burnset]) if junctions \
        else np.empty((0, 2))
    if quiet.size:
        ax.scatter(quiet[:, 0], quiet[:, 1], s=9, c=QUIET_JUNCTION,
                   edgecolors="0.35", linewidths=0.35, zorder=3)

    # the fire front: a ring at every step a new junction caught, the outermost
    # labelled. radius(t) = spread_rate x elapsed, exactly the generator's law.
    o = W[scn.ignition]
    rate_m_per_step = scn.spread_rate_m_per_h / STEPS_PER_HOUR
    offsets = sorted({scn.ignite_step[j] - scn.start_step for j in burning})
    outer = 0.0
    for off in offsets:
        if off <= 0:
            continue
        r_m = rate_m_per_step * off
        outer = max(outer, r_m)
        ax.add_patch(Circle(o, r_m / mpu, fill=False, ec=FRONT_COLOR, lw=0.6,
                            ls=(0, (3, 2.5)), alpha=0.45, zorder=4))
    if outer > 0:
        # The FILL is the burnt REACH (the farthest burning node); the RINGS are
        # the FRONT. See the module docstring: they differ by under one step, and
        # the tier cap is what stops the fire, so the label names it.
        ax.add_patch(Circle(o, max(scn.reached_radius_m, 1e-9) / mpu,
                            facecolor=FIRE_COLOR, alpha=0.07, ec="none", zorder=1))
        elapsed_min = outer / scn.spread_rate_m_per_h * 60.0
        when = (f"+{elapsed_min:.0f} min" if elapsed_min < 60.0
                else f"+{elapsed_min / 60.0:.1f} h")
        why = "cap" if len(burning) >= scn.cap > 0 else "knocked down"
        # `int(x + 0.5)`, not `:.0f`: format() rounds half to EVEN, so the exactly
        # representable 162.5 m front would print as "162".
        stand_off = max(outer / mpu, 0.16 * (ext[2] - ext[0]) / 2.0)
        ax.annotate(f"front {when} · {int(outer + 0.5)} m\n({why})",
                    xy=(o[0], o[1] + stand_off), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.4, color=FRONT_COLOR, zorder=8, linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none",
                              alpha=0.75))
        drawn.add("front")

    # shipped actuators and fixed-head sources inside the window, as context
    _draw_actuators(ax, wn, W, ext, drawn)
    _draw_sources(ax, wn, W, ext, drawn)

    # NO IGNITION STAR. The ignition junction is a burning junction and the
    # first to catch, so it is already the darkest triangle on the ramp.
    if burning:
        bxy = np.array([W[j] for j in burning])
        mins = np.array([(scn.ignite_step[j] - scn.start_step) * DT_MINUTES
                         for j in burning], dtype=float)
        # A white halo so a stack of overlapping triangles still reads as several
        # objects.
        ax.scatter(bxy[:, 0], bxy[:, 1], marker="^", s=78, c=mins, cmap=cmap,
                   norm=norm, edgecolors="black", linewidths=0.6, zorder=6,
                   path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
        drawn.add("burning")

    C.add_scale_bar(ax, mpu, length_m=None, frac=0.30, loc="lower right",
                    fontsize=6.5)
    return burning


def _draw_sources(ax, wn, W, ext, drawn):
    """Fixed-head sources in the window — reservoir SQUARE, tank CAPSULE.

    The repo's shared convention: a reservoir is infinite head at fixed grade and
    has no state; a tank is finite storage whose fill reads as stored volume.
    The class comes from the model's own lists, never from the name: a source
    named ``T-*`` can be a RESERVOIR. Worth drawing here because how close the
    fire lands to a source is exactly what decides whether it can be served.
    """
    def _inside(p):
        return p is not None and ext[0] <= p[0] <= ext[2] and ext[1] <= p[1] <= ext[3]

    for name in wn.reservoir_name_list:
        p = W.get(name)
        if _inside(p):
            ax.scatter(*p, marker="s", s=34, c=C.SOURCE_COLOR, edgecolors="white",
                       linewidths=0.5, zorder=6)
            drawn.add("reservoir")
    for name in wn.tank_name_list:
        p = W.get(name)
        if _inside(p):
            ax.scatter(*p, marker=C.capsule_marker(), s=95, c=C.SOURCE_COLOR,
                       edgecolors="white", linewidths=0.5, zorder=6)
            drawn.add("tank")


def _draw_actuators(ax, wn, W, ext, drawn):
    """Shipped pumps / PRVs whose midpoint falls in the window."""
    try:
        pump_m = C.icon_marker("pump.svg")
        valve_m = C.icon_marker("TCV.svg")
    except SystemExit:                       # svgpath2mpl absent: skip, not fatal
        return
    pump_c, valve_c = C.glyph_colors()
    for names, marker, color, size, tag in (
            (wn.pump_name_list, pump_m, pump_c, 40, "pump"),
            (wn.valve_name_list, valve_m, valve_c, 34, "valve")):
        pts = []
        for ln in names:
            lk = wn.get_link(ln)
            a, b = W.get(lk.start_node_name), W.get(lk.end_node_name)
            if a is None or b is None:
                continue
            m = (np.asarray(a) + np.asarray(b)) / 2.0
            if ext[0] <= m[0] <= ext[2] and ext[1] <= m[1] <= ext[3]:
                pts.append(m)
        if pts:
            P = np.array(pts)
            ax.scatter(P[:, 0], P[:, 1], marker=marker, s=size, c=color,
                       edgecolors=GLYPH_EDGE, linewidths=0.5, alpha=0.95, zorder=5)
            drawn.add(tag)


def draw_flow_strip(ax, scn: Scenario, ymax: float, first_col: bool,
                    last_col: bool) -> None:
    """The 24 h strip under a map: total fire flow this scenario requests.

    It sits OUTSIDE the map rather than as an inset, because an inset plate large
    enough to hold its own tick labels also hides map content, such as a source
    near the ignition, which is exactly the kind of thing this figure is for.

    The ordinate is the ROW's peak, so the three tiers of a row are directly
    comparable; the trace is the generator's own ramp-up / plateau / knockdown
    profile, read verbatim from ``per_step_requested_lps``. The shaded span is the
    event's own ``[start_step, start_step + duration_steps)``, NOT the steps with
    positive flow: the generator's ramp multiplier is 0.0 at relative step 0, so
    the flow lags the ignition by one 5-minute step.
    """
    hours = np.arange(STEPS) * DT_MINUTES / 60.0
    lo = min(scn.start_step, STEPS - 1)
    hi = min(scn.start_step + max(scn.duration_steps, 1), STEPS - 1)
    ax.axvspan(hours[lo], hours[hi], color="0.5", alpha=0.10, lw=0, zorder=0)
    ax.fill_between(hours, 0.0, scn.total_lps, color=FIRE_COLOR, alpha=0.60, lw=0)
    # Mask the off-fire steps: a trace along y = 0 for the whole day reads as a
    # rule joining the three strips of a row into one continuous series.
    ax.plot(hours, np.where(scn.total_lps > 0, scn.total_lps, np.nan),
            color=FRONT_COLOR, lw=0.9)
    top = max(float(ymax), 1.0)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, top * 1.18)
    ax.set_xticks([0, 6, 12, 18, 24])
    # The neighbouring strip's "0" sits beside this one's "24"; blank all but the
    # right-hand column so the columns do not collide into "24 0".
    ax.set_xticklabels(["0", "6", "12", "18", "24" if last_col else ""])
    ax.set_yticks([0, top / 2.0, top])
    ax.set_yticklabels(["0", f"{top / 2.0:.0f}", f"{top:.0f}"])
    ax.tick_params(labelsize=6.6, length=2.0, pad=1.5)
    ax.set_xlabel("hour of day", fontsize=7.0, labelpad=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("0.5")
    ax.spines[["top", "right"]].set_visible(False)
    if first_col:
        ax.set_ylabel("fire flow\n[L/s]", fontsize=7.0, labelpad=2,
                      linespacing=1.2)


def col_c(ax_fire, ax_band, net, D, J):
    """The cached fire over the day: requested against delivered on ``ax_fire``,
    the median and the below-floor minimum service pressure on ``ax_band``."""
    K = f"{net}/col_c"
    c = J[net]["col_c"]
    floor, cap = float(c["floor_m"]), float(c["cap_m"])
    t = D[f"{K}/t_hours"]
    req, dlv = D[f"{K}/fire_requested_lps"], D[f"{K}/fire_delivered_lps"]

    active = np.where(req > 0)[0]
    win = (t[active[0]], t[active[-1]]) if active.size else (0.0, 0.0)

    for ax in (ax_fire, ax_band):
        ax.axvspan(*win, color="0.5", alpha=0.07, lw=0, zorder=0)
        ax.set_xlim(0, 24)
        ax.spines[["top", "right"]].set_visible(False)

    # NO HATCH ON THE FIRE PANEL. The requested dashed line and the filled
    # delivered area carry the shortfall on their own. The service band below
    # keeps its hatch.
    ax_fire.fill_between(t, 0, dlv, color=FIRE_COLOR, alpha=0.30, lw=0, zorder=2)
    ax_fire.plot(t, req, color="0.35", lw=0.8, ls=(0, (3, 2)), zorder=3,
                 label="requested")
    ax_fire.plot(t, dlv, color=FIRE_COLOR, lw=1.1, zorder=4, label="delivered")
    ax_fire.set_xticks([0, 6, 12, 18, 24])
    ax_fire.set_xticklabels([])
    ax_fire.yaxis.set_label_position("right")
    ax_fire.yaxis.tick_right()
    ax_fire.spines["right"].set_visible(True)
    ax_fire.spines["left"].set_visible(False)
    ax_fire.yaxis.set_major_locator(MaxNLocator(3))
    ax_fire.tick_params(labelsize=7.3)
    ax_fire.set_title(
        f"tier {c['tier']} · {c['n_burning']} nodes · "
        f"{c['peak_fire_lps']:.0f} L/s",
        fontsize=10.8, color="0.30", pad=3.0)
    ax_fire.set_ylim(0, 1.22 * float(max(req.max(), dlv.max(), 1e-9)))
    ax_fire.annotate(f"{c['pct_fire_volume_delivered']:.0f}% delivered",
                     xy=(0.985, 0.94), xycoords="axes fraction", ha="right", va="top",
                     fontsize=9.8, color="0.30")

    lo, med = D[f"{K}/p_min"], D[f"{K}/p_p50"]
    # The median and the minimum only, no min-to-max band. The service band
    # itself is hatched between floor and cap, so the region a junction is
    # meant to sit in is visible rather than implied by two dashed lines.
    ax_band.fill_between(t, floor, cap, facecolor="none", edgecolor="0.78",
                         hatch="///", lw=0.0, zorder=0)
    ax_band.plot(t, med, color="0.20", lw=0.9, zorder=3)
    # THE MINIMUM IS DRAWN ONLY WHERE IT BREACHES, so the red is the only trace
    # of the minimum.
    ax_band.plot(t, np.where(lo < floor, lo, np.nan), color=BREACH, lw=1.4,
                 ls=(0, (4, 2)), zorder=4)
    for y in (floor, cap):
        ax_band.axhline(y, color="0.45", lw=0.65, ls=(0, (4, 3)), zorder=5)
    ax_band.set_xticks([0, 6, 12, 18, 24])
    ax_band.set_xlabel("hour of day")
    ax_band.set_ylabel("pressure [m]", fontsize=10.5, labelpad=1.5)
    ax_band.yaxis.set_major_locator(MaxNLocator(4))
    ax_band.annotate(
        f"{c['pct_nodesteps_below_floor_while_burning']:.0f}% below floor",
        xy=(0.04, 0.06), xycoords="axes fraction",
        fontsize=9.8, color=BREACH, annotation_clip=True)


def dress_col_c(ax_fire, ax_band, net, D, J):
    """Dress a col_c pair: axis on the left, no title, one key for both axes."""
    K = f"{net}/col_c"
    req, dlv = D[f"{K}/fire_requested_lps"], D[f"{K}/fire_delivered_lps"]
    ax_fire.set_title("")
    ax_fire.yaxis.tick_left()
    ax_fire.yaxis.set_label_position("left")
    ax_fire.spines["left"].set_visible(True)
    ax_fire.spines["right"].set_visible(False)
    ax_fire.tick_params(labelsize=plt.rcParams["ytick.labelsize"])
    ax_fire.set_ylabel("fire flow [L/s]", labelpad=1.5)
    # headroom for the key
    ax_fire.set_ylim(0, 2.05 * float(max(req.max(), dlv.max(), 1e-9)))
    # the delivered-share note moves out of the key's way, to the lower right
    for t in list(ax_fire.texts):
        t.set_position((0.985, 0.36))
    ax_band.set_ylabel("service pressure [m]", labelpad=1.5)
    # the below-floor note goes to the lower right, which is empty after the
    # fire ends, so it does not sit on the red trace's flat bottom
    for t in list(ax_band.texts):
        t.set_position((0.985, 0.06))
        t.set_ha("right")
    # The red entry names the minimum, drawn red on the steps where it is under
    # the floor, so a reader need not guess that the two are the same series.
    h = [Line2D([], [], color="0.20", lw=1.0, label="median"),
         Patch(facecolor="none", edgecolor="0.78", hatch="///",
               label="service band"),
         Line2D([], [], color=BREACH, lw=1.4, ls=(0, (4, 2)),
                label="minimum, below floor"),
         Line2D([], [], color="0.35", lw=1.0, ls=(0, (3, 2)), label="requested"),
         Line2D([], [], color=FIRE_COLOR, lw=1.3, label="delivered"),
         Patch(facecolor="0.5", alpha=0.12, label="fire window")]
    # ONE framed key for both stacked axes, top right of the strip.
    lg = ax_fire.legend(handles=h, loc="upper right", fontsize=9.0, ncol=2,
                        frameon=True, fancybox=False, edgecolor="0.78",
                        facecolor="white", framealpha=0.92, handletextpad=0.4,
                        handlelength=1.3, labelspacing=0.32, borderpad=0.42,
                        borderaxespad=0.30)
    lg.get_frame().set_linewidth(0.5)


def scaled_actuator_layers(net, D, root, scale=1.0):
    """Actuator positions with marker AREAS carrying device size.

    Pumps scale with rated duty and valves with diameter, each linear in area
    over its own class range, joined to coordinates BY ID and filtered through
    the same validity mask as those coordinates so the two cannot drift apart.

    Returns a list of ``(points, sizes, colour, marker)`` for the pressure map.
    """
    import yaml
    spec = yaml.safe_load((root / "data" / "networks" / net /
                           "actuator_spec.yaml").read_text(encoding="utf-8"))
    devs = {str(d.get("id") or d.get("name")): d
            for d in (spec.get("actuators") or spec.get("devices") or [])}
    duty = {k: float(v["rated_duty_lps"]) for k, v in devs.items()
            if v.get("rated_duty_lps") is not None}
    dia = {k: float(v["diameter_mm"]) for k, v in devs.items()
           if v.get("diameter_mm") is not None}

    def _drawn(xy_key, id_key):
        P = D.get(f"{net}/col_a/{xy_key}")
        if P is None or P.size == 0:
            return np.empty((0, 2)), []
        P = np.atleast_2d(P)
        msk = C.valid_mask(P)
        pts = C.to_web_mercator(P[msk]) if msk.any() else np.empty((0, 2))
        arr = D.get(f"{net}/col_a/{id_key}")
        ids = [str(x) for x in np.atleast_1d(arr)] if arr is not None else []
        ids = [i for i, k in zip(ids, msk) if k] if len(ids) == len(msk) else ids
        return pts, ids

    def _sizes(ids, table, lo, hi):
        vals = [table.get(str(i), float("nan")) for i in ids]
        good = [v for v in vals if np.isfinite(v)]
        if not good:
            return [lo] * len(vals)
        a0, a1 = min(good), max(good)
        rng = (a1 - a0) or 1.0
        return [lo + (hi - lo) * ((v - a0) / rng) if np.isfinite(v) else lo
                for v in vals]

    pump_m, valve_m = C.icon_marker("pump.svg"), C.icon_marker("TCV.svg")
    pump_c, valve_c = C.glyph_colors()
    vp, vi = _drawn("prv_xy", "prv_ids")
    ip, ii = _drawn("isolator_xy", "isolator_ids")
    vpts = (np.vstack([q for q in (vp, ip) if len(q)]) if len(vp) + len(ip)
            else np.empty((0, 2)))
    out = []
    for pts, ids, table, colour, marker, lo, hi in (
            (vpts, vi + ii, dia, valve_c, valve_m, 110, 380),
            (*_drawn("pump_xy", "pump_ids"), duty, pump_c, pump_m, 120, 400)):
        if len(pts) == 0:
            continue
        out.append((pts, [z * scale ** 2 for z in _sizes(ids, table, lo, hi)],
                    colour, marker))
    return out


def draw_hydraulics(ax_map, ax_fire, ax_band, net, wn, W, drawn, cmap, norm):
    """What the cached col_c fire does to the shipped design, no controller.

    The cached fire is the tier-3 scenario this figure's ``select_row`` picks
    from the eval corpus in its default mode (see
    ``figures/fig_panel/compute_panel_data.py``). Everything comes from that
    panel cache, so this figure stays hydraulics-free: it never opens EPANET.
    """
    # what (a) draws is named by (a)'s OWN key, so these classes stay out of the
    # shared bottom legend, which belongs to the tier panels
    _shown = set()
    man = ROOT / "figures" / "fig_panel"   # compute_panel_data.OUT_DIR
    npz, js = man / "fig1_data.npz", man / "fig1_data.json"
    if not (npz.is_file() and js.is_file()):
        for a in (ax_map, ax_fire, ax_band):
            a.axis("off")
        print("  hydraulics row skipped: panel cache missing")
        return
    D = np.load(npz)
    J = json.loads(js.read_text(encoding="utf-8"))
    K = f"{net}/col_c"
    if net not in J or f"{K}/j_pressure_at_worst" not in D.files:
        for a in (ax_map, ax_fire, ax_band):
            a.axis("off")
        print("  hydraulics row skipped: no col_c snapshot for " + net)
        return

    col_c(ax_fire, ax_band, net, D, J)
    dress_col_c(ax_fire, ax_band, net, D, J)

    # the map: every scored junction at the peak fire step
    jxy = C.to_web_mercator(np.atleast_2d(D[f"{K}/j_xy"]))
    pv = np.asarray(D[f"{K}/j_pressure_at_worst"], dtype=float)
    floor = float(J[net]["col_c"]["floor_m"])
    segs = []
    for ln in wn.link_name_list:
        lk = wn.get_link(ln)
        a, b = W.get(lk.start_node_name), W.get(lk.end_node_name)
        if a is not None and b is not None:
            segs.append([a, b])
    # the mains at the SAME opacity as the actuators, so the
    # whole infrastructure layer sits at one weight behind the pressure field
    ax_map.add_collection(LineCollection(segs, colors="0.25",
                                         linewidths=0.30, alpha=0.45, zorder=1))
    _cm = C.squeezed_cmap()
    _norm = C.floor_anchored_norm(pv, center=floor)
    ax_map.scatter(jxy[:, 0], jxy[:, 1], c=pv, cmap=_cm, norm=_norm, s=20,
                   linewidths=0.0, zorder=3)
    bxy = D.get(f"{K}/burning_xy")
    if bxy is not None and bxy.size:
        b2 = C.to_web_mercator(np.atleast_2d(bxy))
        # SAME RAMP AS THE TIER PANELS: shaded by
        # the minutes after ignition at which the front reached each hydrant,
        # through the figure's own cmap and norm rather than a flat orange. The
        # cached arrival is an absolute hour, so it is referred to the earliest.
        _ah = np.asarray(D.get(f"{K}/burning_arrival_h"), dtype=float)
        if _ah.size == len(b2) and np.isfinite(_ah).all():
            _c = (_ah - float(_ah.min())) * 60.0
            ax_map.scatter(b2[:, 0], b2[:, 1], marker="^", s=44, c=_c,
                           cmap=cmap, norm=norm, edgecolors="black",
                           linewidths=0.6, zorder=5)
        else:
            ax_map.scatter(b2[:, 0], b2[:, 1], marker="^", s=44,
                           facecolors=FIRE_COLOR, edgecolors="black",
                           linewidths=0.6, zorder=5)
    # FILL THE CELL. A square extent under an equal aspect sits in the middle
    # of a non-square cell; stretch it to the cell's own aspect instead, network
    # centred and nothing cropped.
    # THE EXTENT MUST COVER THE SOURCES TOO. Built from the scored J-* alone it
    # can leave a reservoir outside the frame, and _draw_sources filters on the
    # extent, so the source silently does not appear.
    # THE SHIPPED ACTUATORS, sized by device (scaled_actuator_layers).
    try:
        # ALL BLACK AND FAINT. On this panel the colour axis belongs to
        # PRESSURE, and device glyphs in their own reds and blues would compete
        # with it; black at part opacity keeps them legible as positions without
        # reading as values on the ramp.
        _pumpc = C.glyph_colors()[0]
        for _pp, _ss, _cc, _mm in scaled_actuator_layers(net, D, ROOT, scale=0.85):
            # the pump glyph is visually heavier than the valve bow-tie at the
            # same area, so it is taken down a little
            _f = 0.62 if _cc == _pumpc else 1.0
            ax_map.scatter(_pp[:, 0], _pp[:, 1], marker=_mm,
                           s=[z * _f for z in _ss], c="black",
                           alpha=0.45, edgecolors="white", linewidths=0.5,
                           zorder=6)
        _shown.update({"pump", "valve"})
    except Exception as _e:
        print(f"  actuators not drawn on the pressure map ({_e})")

    _sx = [W[n] for n in list(wn.reservoir_name_list) + list(wn.tank_name_list)
           if n in W]
    _ax = np.vstack([jxy] + ([np.asarray(_sx, dtype=float)] if _sx else []))
    # THE BOTTOM THIRD ONLY. Morganfield's
    # R-2 sits about 17 km north of everything it serves, so a frame holding the
    # whole network leaves the served area in the lower third and its junction
    # colours unreadable. The locator inset at the top right says which part of
    # the network this is, so nothing is hidden without being accounted for.
    _ylo, _yhi = float(_ax[:, 1].min()), float(_ax[:, 1].max())
    _keep = _ax[:, 1] <= _ylo + (1.0 / 3.0) * (_yhi - _ylo)
    # TIGHT bbox, not a square one. square_extent pads the short axis out to a
    # square before the cell-aspect stretch widens it again, and the two paddings
    # compound into a lot of empty ground around a small network.
    _kx, _ky = _ax[_keep, 0], _ax[_keep, 1]
    _mx = 0.10 * max(float(_kx.max() - _kx.min()), 1.0)
    _my = 0.10 * max(float(_ky.max() - _ky.min()), 1.0)
    ext = (float(_kx.min()) - _mx, float(_ky.min()) - _my,
           float(_kx.max()) + _mx, float(_ky.max()) + _my)
    _p = ax_map.get_position(ax_map.figure)
    _fw, _fh = ax_map.figure.get_size_inches()
    _hw = (_p.height * _fh) / max(_p.width * _fw, 1e-9)
    _cx, _cy = (ext[0] + ext[2]) / 2.0, (ext[1] + ext[3]) / 2.0
    _hx, _hy = (ext[2] - ext[0]) / 2.0, (ext[3] - ext[1]) / 2.0
    # expand ONLY the axis that is short for this cell, so the view is the
    # tightest one that still contains everything
    if _hy / _hx < _hw:
        _hy = _hx * _hw
    else:
        _hx = _hy / _hw
    ax_map.set_xlim(_cx - _hx, _cx + _hx)
    ax_map.set_ylim(_cy - _hy, _cy + _hy)
    # THE FIXED-HEAD SOURCES. Where the fire lands relative to a reservoir or a
    # tank is most of why it can or cannot be served, so a pressure map without
    # them is missing the cause.
    # ...at the SAME faintness as the actuators. _draw_sources
    # is shared with the tier panels, so rather than change what it draws for
    # everyone, the collections it just added are dimmed here.
    _n0 = len(ax_map.collections)
    _draw_sources(ax_map, wn, W, (_cx - _hx, _cy - _hy, _cx + _hx, _cy + _hy),
                  _shown)
    for _col in ax_map.collections[_n0:]:
        _col.set_alpha(0.45)
    ax_map.set_aspect("equal")
    ax_map.axis("off")

    _k = [Line2D([], [], marker="^", ls="none", markerfacecolor=cmap(0.45),
                 markeredgecolor="black", markersize=7, label="burning hydrant")]
    try:
        _k += [Line2D([], [], marker=C.icon_marker("pump.svg"), ls="none",
                      markerfacecolor="black", alpha=0.45,
                      markeredgecolor="white", markersize=7, label="pump"),
               Line2D([], [], marker=C.icon_marker("TCV.svg"), ls="none",
                      markerfacecolor="black", alpha=0.45,
                      markeredgecolor="white", markersize=8, label="PRV")]
    except SystemExit:
        pass
    _k += [Line2D([], [], marker="s", ls="none", markerfacecolor=C.SOURCE_COLOR,
                  markeredgecolor="white", markersize=6, alpha=0.45,
                  label="reservoir"),
           Line2D([], [], marker=C.capsule_marker(), ls="none",
                  markerfacecolor=C.SOURCE_COLOR, markeredgecolor="white",
                  markersize=8, alpha=0.45, label="tank")]
    _lg = ax_map.legend(handles=_k, loc="upper right", fontsize=8.0,
                        frameon=True, fancybox=False, edgecolor="0.78",
                        facecolor="white", framealpha=0.92, handletextpad=0.4,
                        labelspacing=0.34, borderpad=0.45)
    _lg.get_frame().set_linewidth(0.5)

    # WHERE THIS WINDOW SITS IN THE NETWORK, bottom left, since the frame shows
    # only part of it.
    _ins = ax_map.inset_axes([0.005, 0.02, 0.22, 0.26], zorder=10)
    _ins.set_facecolor("white")
    _ls = []
    for _ln in wn.link_name_list:
        _lk = wn.get_link(_ln)
        _a, _b = W.get(_lk.start_node_name), W.get(_lk.end_node_name)
        if _a is not None and _b is not None:
            _ls.append([_a, _b])
    _ins.add_collection(LineCollection(_ls, colors="0.45", linewidths=0.3))
    _q = C.square_extent(_ax[:, 0], _ax[:, 1])
    _ins.add_patch(Rectangle((ax_map.get_xlim()[0], ax_map.get_ylim()[0]),
                             ax_map.get_xlim()[1] - ax_map.get_xlim()[0],
                             ax_map.get_ylim()[1] - ax_map.get_ylim()[0],
                             fill=False, ec=FIRE_COLOR, lw=1.0, zorder=3))
    _ins.set_xlim(_q[0], _q[2])
    _ins.set_ylim(_q[1], _q[3])
    _ins.set_aspect("equal")
    _ins.set_xticks([])
    _ins.set_yticks([])
    for _sp in _ins.spines.values():
        _sp.set_linewidth(0.4)
        _sp.set_color("0.5")
    C.add_scale_bar(ax_map, C.mercator_m_per_unit((ext[1] + ext[3]) / 2.0),
                    length_m=1000.0, fontsize=7.0, color="0.15")

    # A KEY IS REQUIRED HERE: this colour is a PRESSURE and the map means
    # nothing without a scale. The floor is ticked because the ramp is anchored
    # there and white reads as "at the floor".
    # VERTICAL, INSIDE the map's own box. An inset cannot collide with a
    # neighbouring cell by construction, which a colorbar hung below the axes can.
    _sm = matplotlib.cm.ScalarMappable(norm=_norm, cmap=_cm)
    # RIGHT-HAND SIDE of the map, with its ticks and label turned INWARD so they
    # stay inside the panel.
    _cax = ax_map.inset_axes([0.975, 0.30, 0.016, 0.44])
    _cb = ax_map.figure.colorbar(_sm, cax=_cax, orientation="vertical")
    # ticks inward, LABEL to the right of the bar
    _cax.yaxis.set_ticks_position("left")
    _cax.yaxis.set_label_position("right")
    # short: the caption says WHEN the snapshot is taken
    _cb.set_label("pressure [m]", fontsize=7.0, labelpad=2)
    _cb.ax.tick_params(labelsize=6.6)
    _cb.outline.set_linewidth(0.5)
    _cb.ax.axhline(floor, color="0.15", lw=0.9)


# =========================================================================
# main
# =========================================================================

def build_legend(fig, drawn, cmap):
    """Only the glyph classes the panels actually drew."""
    handles = []
    if "burning" in drawn:
        # Three swatches along the ramp, so the legend DEMONSTRATES the direction
        # it names instead of showing a flat orange that appears nowhere.
        for k, frac in enumerate((0.08, 0.5, 0.92)):
            handles.append(Line2D([], [], marker="^", ls="none",
                                  markerfacecolor=cmap(frac),
                                  markeredgecolor="black", markersize=8.5,
                                  label="burning, early → late"
                                        if k == 1 else None))
    handles += [
        Line2D([], [], marker="o", ls="none", markerfacecolor=QUIET_JUNCTION,
               markeredgecolor="0.35", markersize=5,
               label="not burning"),
        Line2D([], [], color=FRONT_COLOR, lw=0.9, ls=(0, (3, 2.5)),
               label="fire front"),
        Line2D([], [], color="0.25", lw=1.0, alpha=0.45, label="pipe"),
    ]
    if "reservoir" in drawn:
        handles.append(Line2D([], [], marker="s", ls="none",
                              markerfacecolor=C.SOURCE_COLOR,
                              markeredgecolor="white", markersize=6,
                              label="reservoir"))
    if "tank" in drawn:
        handles.append(Line2D([], [], marker=C.capsule_marker(), ls="none",
                              markerfacecolor=C.SOURCE_COLOR,
                              markeredgecolor="white", markersize=9, label="tank"))
    try:
        pc, vc = C.glyph_colors()
        if "pump" in drawn:
            handles.append(Line2D([], [], marker=C.icon_marker("pump.svg"),
                                  ls="none", markerfacecolor=pc,
                                  markeredgecolor=GLYPH_EDGE, markersize=8,
                                  label="pump"))
        if "valve" in drawn:
            handles.append(Line2D([], [], marker=C.icon_marker("TCV.svg"),
                                  ls="none", markerfacecolor=vc,
                                  markeredgecolor=GLYPH_EDGE, markersize=8,
                                  label="PRV"))
    except SystemExit:
        pass

    labelled = [h for h in handles if h.get_label() and
                not h.get_label().startswith("_")]
    # The three ramp swatches share ONE label slot; matplotlib needs them grouped.
    from matplotlib.legend_handler import HandlerTuple
    if "burning" in drawn:
        ramp = tuple(handles[:3])
        entries = [(ramp, "burning, early → late")] + \
                  [(h, h.get_label()) for h in labelled if h not in handles[:3]]
    else:
        entries = [(h, h.get_label()) for h in labelled]
    lg = fig.legend([e[0] for e in entries], [e[1] for e in entries],
                    loc="lower center", bbox_to_anchor=(0.49, 0.004), ncol=5,
                    fontsize=8.6, columnspacing=1.6, handletextpad=0.6,
                    frameon=True, fancybox=False, edgecolor="0.78",
                    facecolor="white", framealpha=0.92, borderpad=0.5,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)})
    lg.get_frame().set_linewidth(0.5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", dest="scenario_set", default="eval",
                    choices=["eval", "train", "stress"],
                    help="which generated corpus to draw from (default: eval)")
    ap.add_argument("--independent", action="store_true",
                    help="pick each cell independently instead of sharing an "
                         "ignition junction across the row")
    ap.add_argument("--no-basemap", action="store_true",
                    help="skip the satellite tiles (offline / fast preview); "
                         "writes its own filename, never the deliverable")
    ap.add_argument("--nets", default=",".join(NETS),
                    help="comma-separated networks, one row each, in order. "
                         "The tier axis is the columns, so a single network is "
                         "still a meaningful figure.")
    args = ap.parse_args(argv)

    nets = [n.strip() for n in args.nets.split(",") if n.strip()]
    bad = [n for n in nets if n not in NETS]
    if bad:
        print(f"unknown network(s) {bad}; known are {NETS}")
        return 1

    # ---- select everything FIRST, so the column titles and the caption can be
    # ---- built from what was actually chosen rather than from literals.
    rows = []
    for net in nets:
        wn, W, M, junctions, all_web = load_network(net)
        corpus = load_corpus(net, args.scenario_set)
        ignition, trio = select_row(corpus, M, junctions,
                                    independent=args.independent)
        rows.append(dict(net=net, wn=wn, W=W, M=M, junctions=junctions,
                         all_web=all_web, ignition=ignition, trio=trio))
        print(f"  {net}: ignition {ignition or 'per-cell'} — "
              + ", ".join(f"T{t} {trio[t].scenario_id} n={len(trio[t].burning)}"
                          for t in TIERS), flush=True)

    all_shared = all(r["ignition"] is not None for r in rows)
    caps = {t: sorted({r["trio"][t].cap for r in rows}) for t in TIERS}
    rates = sorted({r["trio"][t].spread_rate_m_per_h for r in rows for t in TIERS})

    # One outer row per network; inside it a square map row and a short flow row,
    # so a strip can never sit on top of the map it describes. The figure height
    # is chosen so a map axes comes out SQUARE at this width -- with
    # `set_aspect("equal")` a non-square box letterboxes the map and wastes the
    # panel, which is the whole point of the grid.
    # Reference geometry: 5.42 in per network row plus a 0.95 in header and a
    # 0.90 in footer. Both margins are absolute, so they are
    # re-expressed as fractions of whatever height the row count needs, which
    # keeps a one-row figure from stretching its square maps into letterboxes.
    nrows = len(nets)
    # The hydraulics block adds its own height on top of the square map row.
    # the hydraulics row is deep enough that its map cell is nearly square,
    # which is what lets the whole network be drawn large rather than sitting
    # small in the middle of a wide short box
    row_h, head_in, foot_in = 5.417 + 5.20, 0.946, 0.894
    fig_h = row_h * nrows + head_in + foot_in
    fig = plt.figure(figsize=(13.0, fig_h))
    outer = fig.add_gridspec(nrows, 1, hspace=0.13, left=0.055, right=0.988,
                             top=1.0 - head_in / fig_h, bottom=foot_in / fig_h)
    maps, strips, hyd = [], [], []
    for r in range(nrows):
        # THE HYDRAULICS BLOCK SITS FIRST, then
        # the tier maps, then their request strips.
        # NESTED, so the gap between the tier maps and their strips is set
        # independently of the gap between the hydraulics block and (c). One
        # flat grid could only share a single hspace between the two.
        inner = outer[r].subgridspec(2, 1, height_ratios=[1.30, 1.17],
                                     hspace=0.20)
        _t = inner[1].subgridspec(2, 3, height_ratios=[1.0, 0.17],
                                  hspace=0.13, wspace=0.055)   # clears the
                                  # per-panel footer, which sits under the map
        maps.append([fig.add_subplot(_t[0, c]) for c in range(3)])
        strips.append([fig.add_subplot(_t[1, c]) for c in range(3)])
        # The fire panel STACKS ON the pressure panel rather than sitting beside
        # it, because the two share one x axis and stacking lets the pair carry
        # a single "hour of day". The map keeps its own cell.
        # (a) takes two thirds of the row and (b) the remaining third. The
        # served area is a WIDE band once the map is cropped to the bottom third
        # of the network, so the wider cell suits its shape rather than fighting it.
        _h = inner[0].subgridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.14)
        # EQUAL HEIGHTS for the fire and pressure panels. They share one x axis,
        # so equal boxes let the two be read against each other directly.
        _hp = _h[1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.08)
        hyd.append((fig.add_subplot(_h[0]), fig.add_subplot(_hp[0]),
                    fig.add_subplot(_hp[1])))

    cmap = ignition_cmap()
    tile_cache: dict = {}
    drawn: set = set()
    missing: list = []                       # (ax, ext) panels whose tiles failed

    for row, R in enumerate(rows):
        net, wn, W, M = R["net"], R["wn"], R["W"], R["M"]
        junctions, all_web, ignition, trio = (R["junctions"], R["all_web"],
                                              R["ignition"], R["trio"])

        if ignition is not None:
            ext, mpu = window(W[ignition], row_half_side(trio, M, ignition))
            exts = {t: (ext, mpu) for t in TIERS}
        else:
            exts = {}
            for t, s in trio.items():
                o = M[s.ignition]
                far = max((float(np.hypot(*(M[j] - o))) for j in s.burning
                           if j in M), default=0.0)
                exts[t] = window(W[s.ignition],
                                 max(WINDOW_MARGIN * far, WINDOW_MIN_HALF_M))

        # one ignition-time scale per ROW, so the three tiers are comparable
        tmax = max(
            max(((s.ignite_step[j] - s.start_step) * DT_MINUTES for j in s.burning),
                default=0.0)
            for s in trio.values())
        norm = matplotlib.colors.Normalize(vmin=0.0, vmax=max(tmax, 1.0))
        fmax = max(float(s.total_lps.max()) for s in trio.values())
        per_node = trio[TIERS[0]].per_node_lps

        for col, tier in enumerate(TIERS):
            ax = maps[row][col]
            scn = trio[tier]
            ext, mpu = exts[tier]
            if args.no_basemap:
                ax.set_facecolor("#f4f4f4")
            elif not draw_basemap(ax, ext, tile_cache):
                missing.append((ax, ext))
            burning = draw_panel(ax, wn, W, junctions, scn, ext, mpu, cmap, norm,
                                 drawn)
            draw_flow_strip(strips[row][col], scn, fmax, first_col=(col == 0),
                            last_col=(col == 2))
            if col == 2:
                draw_hydraulics(*hyd[row], net, wn, W, drawn, cmap, norm)
            span_m = (ext[2] - ext[0]) * mpu
            cap_txt = (f"cap {caps[tier][0]} nodes" if len(caps[tier]) == 1
                       else "cap varies")
            # The tier is the column's identity; the word for it and the
            # node cap are caption material.
            ax.set_title(f"tier {tier}" if row == 0 else "",
                         fontsize=10.5, pad=6)
            # A panel can show fewer triangles than it claims when two junctions
            # are metres apart in the model; say so rather than move a marker.
            groups = separable_markers(ax, M, burning, span_m)
            blob = ("" if groups >= len(burning)
                    else f"  ({groups} markers — junctions coincide)")
            span_txt = ("" if ignition is not None
                        else f"  ·  window {span_m / 1000.0:.2f} km")
            _nb = len(burning)
            ax.text(0.5, -0.018,
                    f"{scn.scenario_id}  ·  {_nb} "
                    f"junction{'s' * (_nb != 1)} burning{blob}  ·  "
                    f"peak {scn.total_lps.max():.0f} L/s",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.8,
                    color="0.28", linespacing=1.35)
            if col == 0:
                node_txt = ("31.5 L/s (500 US gpm)" if per_node > 30
                            else f"{per_node:g} L/s")
                # The window is a ROW property only when the row shares one
                # ignition; under a per-cell fallback it belongs in each caption.
                win_txt = (f"window {span_m / 1000.0:.2f} km  ·  "
                           if ignition is not None else "")
                # ONLY THE NETWORK NAME, AND ONLY WHEN THERE IS MORE THAN
                # ONE ROW. The per-node flow, the window and the row peak are caption
                # text, not labels rotated onto the side of the figure; with a
                # single row the name is redundant with the caption too.
                _ = (node_txt, win_txt, fmax)
                if len(nets) > 1:
                    ax.text(-0.045, 0.5, TOWNS[net], transform=ax.transAxes,
                            rotation=90, ha="right", va="center", fontsize=10.0)


    # Tile servers rate-limit under repeated renders; one transient miss would
    # otherwise grey a whole row and ship silently. fig1a retries the same way.
    for attempt in range(BASEMAP_RETRIES):
        if not missing:
            break
        print(f"  basemap retry {attempt + 1} for {len(missing)} panel(s)",
              flush=True)
        time.sleep(10)
        still = []
        for ax, ext in missing:
            if not draw_basemap(ax, ext, tile_cache):
                still.append((ax, ext))
        missing = still
    if missing and not args.no_basemap:
        print(f"  WARNING: {len(missing)} panel(s) have NO satellite basemap — "
              f"this figure should not be shipped as is", flush=True)

    # PANEL LETTERS: (a) and (b) are the two halves of the hydraulics block on
    # top, (c) is the whole tier block below.
    # Bare letters just above their own cells.
    for r in range(nrows):
        _am, _af, _ = hyd[r]
        # LEFT-ALIGNED to their own plots, which is also how (c) is placed
        # against the tier block.
        for _ax, _txt, _pad in ((_am, "(a)", 0.16), (_af, "(b)", 0.16)):
            _q = _ax.get_position(fig)
            fig.text(_q.x0, _q.y1 + _pad / fig_h, _txt,
                     ha="left", va="bottom", fontsize=13.5, color="0.10")
        # (c) labels the whole tier block, so it goes at that block's LEFT edge;
        # centred across the three columns it would sit under panel (b).
        _l = maps[r][0].get_position(fig)
        fig.text(_l.x0, _l.y1 + 0.30 / fig_h, "(c)", ha="left", va="bottom",
                 fontsize=13.5, color="0.10")

    build_legend(fig, drawn, cmap)

    # NO SUPTITLE. What the corpus is and
    # how it is generated is caption text, not a banner over the panels.
    # ONLY the plain run writes the deliverable. Every switch that changes what is
    # drawn adds itself to the stem, so a diagnostic cannot clobber `fig_corpus.*`.
    OUT.mkdir(parents=True, exist_ok=True)
    stem = ("fig_corpus"
            + ("" if nets == NETS else "_" + "_".join(nets))
            + ("" if args.scenario_set == "eval" else f"_{args.scenario_set}")
            + ("_independent" if args.independent else "")
            + ("_nobasemap" if args.no_basemap else ""))
    for ext_name in ("png", "pdf"):
        p = OUT / f"{stem}.{ext_name}"
        fig.savefig(p, dpi=300 if ext_name == "png" else None, bbox_inches="tight")
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)
    return 1 if (missing and not args.no_basemap) else 0


if __name__ == "__main__":
    raise SystemExit(main())
