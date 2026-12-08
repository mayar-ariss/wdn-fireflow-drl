"""Shared figure machinery: satellite basemaps, scale bars, pressure colour scale.

Ported from ``../salhab_tunable`` so this repo's figures render in
the same visual language as that repo's Figure 1:

  ``_draw_satellite_basemap``  scripts/plot_network_maps.py  (the salhab_netmatch method)
  ``add_scale_bar`` / ``mercator_m_per_unit``  src/cl_wdn/plotting.py
  ``squeezed_cmap`` / ``floor_anchored_norm``  manuscript/figures/fig1/make_fig1c.py

The Kentucky ``.inp`` models are geo-referenced in EPSG:3089 (Kentucky Single Zone,
US survey feet). Maps reproject to Web Mercator, fetch satellite tiles, desaturate
and fade them, and draw the network on top.
"""
from __future__ import annotations

import math
import re as _re
from functools import lru_cache as _lru_cache
from pathlib import Path as _Path

import numpy as np

CRS_INP = "EPSG:3089"          # Kentucky Single Zone (US ft)
CRS_WEB = "EPSG:3857"

_TILE_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")

PIPE_COLOR = "navy"
SOURCE_COLOR = "k"

# Categorical (identity) palette for the demand classes: Okabe-Ito blue / orange /
# green, CVD-safe across all pairs. Same values as salhab_tunable's fig1c.
CAT_COLOR = {"residential": "#0072B2", "commercial": "#E69F00", "industrial": "#009E73",
             "institutional": "#CC79A7", "mixed": "#999999"}

P_MIN = 25.0            # service floor [m] — the diverging midpoint. THIS IS THE
                        # CONTRACT FLOOR and must match configs/env.yaml.
                        # floor_anchored_norm centres RdBu here, so a stale value
                        # makes white read as "at the floor" at a pressure that
                        # is not the floor.
BAND_CEIL = 55.0        # the band CAP; must match configs/env.yaml and stay above
                        # P_MIN. Several figure scripts import this module, so a
                        # floor and cap edited apart corrupt all of them at once.
P_CMAP = "RdBu"         # diverging with a NEUTRAL midpoint (RdYlBu puts a hue there)
PALE_GAMMA = 0.70       # <1 narrows the neutral band; 1.0 = stock RdBu


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def to_web_mercator(coords):
    """(N,2) EPSG:3089 -> (N,2) Web Mercator."""
    from pyproj import Transformer
    tr = Transformer.from_crs(CRS_INP, CRS_WEB, always_xy=True)
    C = np.asarray(coords, dtype=float)
    xs, ys = tr.transform(C[:, 0], C[:, 1])
    return np.column_stack([xs, ys])


def valid_mask(C):
    """Finite, non-placeholder coordinates (drops the (0,0) defaults)."""
    C = np.asarray(C, dtype=float)
    return np.isfinite(C).all(axis=1) & (np.abs(C[:, 0]) > 1.0) & (np.abs(C[:, 1]) > 1.0)


def square_extent(xs, ys, pad_frac=0.05):
    """Square Web-Mercator extent around the points, so panels are uniform."""
    xmin, xmax, ymin, ymax = xs.min(), xs.max(), ys.min(), ys.max()
    pad = pad_frac * max(xmax - xmin, ymax - ymin, 1.0)
    xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
    side = max(xmax - xmin, ymax - ymin)
    mx, my = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    return (mx - side / 2, my - side / 2, mx + side / 2, my + side / 2)


def mercator_m_per_unit(y_center):
    """Ground metres per Web-Mercator metre at the map-centre ordinate."""
    return math.cos(math.atan(math.sinh(y_center / 6378137.0)))


def _nice_scale_length(span_m, frac):
    target = max(span_m * frac, 1e-9)
    k = math.floor(math.log10(target))
    for m in (5.0, 2.0, 1.0):
        if m * 10.0 ** k <= target:
            return m * 10.0 ** k
    return 10.0 ** (k - 1) * 5.0


def add_scale_bar(ax, m_per_unit, *, length_m="auto", frac=0.28, loc="lower right",
                  color="black", fontsize=7):
    """Anchored, self-labelled ground-distance scale bar. Call AFTER the limits are final.

    ``length_m="auto"`` is the house standard: 3 km where the visible span carries
    it (>= 6 km across), 1 km on the small towns.
    """
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    x0, x1 = ax.get_xlim()
    span_m = abs(x1 - x0) * m_per_unit
    if isinstance(length_m, str):
        L = 3000.0 if span_m >= 6000.0 else 1000.0
    elif length_m is not None:
        L = float(length_m)
    else:
        L = _nice_scale_length(span_m, frac)
    label = f"{L / 1000.0:g} km" if L >= 1000.0 else f"{L:g} m"
    bar = AnchoredSizeBar(ax.transData, L / m_per_unit, label, loc,
                          pad=0.35, borderpad=0.5, sep=3, frameon=False,
                          size_vertical=abs(x1 - x0) * 0.004, color=color,
                          fontproperties=FontProperties(size=fontsize))
    ax.add_artist(bar)
    return bar


# --------------------------------------------------------------------------
# satellite basemap (the salhab_netmatch method)
# --------------------------------------------------------------------------

def draw_satellite_basemap(ax, ext, alpha=0.32, desat=0.35, zoom="auto"):
    """Desaturated, faded satellite basemap for the Web-Mercator ``ext``.

    Returns the tile-source name, or None if every source failed (in which case a
    neutral grey fill is drawn instead). Esri is tried first: mt1.google.com
    connect-times-out from some environments and costs a timeout budget per panel.
    """
    import contextily as cx
    import xyzservices
    from matplotlib.colors import hsv_to_rgb, rgb_to_hsv

    # Browser UA so tile servers don't 403. contextily >=1.7 takes headers=;
    # 1.6.x reads the module global. Set whichever this install supports.
    try:
        cx.tile.USER_AGENT = _TILE_UA
    except Exception:  # noqa: BLE001
        pass

    google = xyzservices.TileProvider(
        url="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        max_zoom=20, attribution="Google", name="Google.Satellite")
    sources = [("Esri.WorldImagery", cx.providers.Esri.WorldImagery),
               ("Google.Satellite", google)]
    for name, src in sources:
        try:
            img, img_ext = cx.bounds2img(*ext, source=src, ll=False, zoom=zoom,
                                         wait=2, max_retries=3, n_connections=1)
        except Exception as e:  # noqa: BLE001
            print(f"    tile source {name} failed: {e}")
            continue
        rgb = img[..., :3].astype(float) / 255.0
        hsv = rgb_to_hsv(rgb)
        hsv[..., 1] *= desat
        rgb = np.clip(hsv_to_rgb(hsv), 0.0, 1.0)
        ax.imshow(rgb, extent=img_ext, origin="upper", alpha=alpha,
                  interpolation="bilinear", zorder=0)
        return name
    print("    WARNING: all satellite tile sources failed - neutral background")
    ax.set_facecolor("#e8e8e8")
    return None


# --------------------------------------------------------------------------
# actuator glyphs — the ../salhab_tunable device convention
# --------------------------------------------------------------------------
# Ported from that repo's ``src/cl_wdn/plotting.py``, which is the single source of
# the actuator encoding used by its Supplementary Fig. S4 (activity keyframes) and
# main-text Figs. 3-4. Three rules, in its own words: the icon SHAPE distinguishes
# pump from valve, magnitude is encoded by COLOUR INTENSITY along a per-class
# sequential ramp, and every mapping carries its own colorbar so the two scales stay
# readable side by side.
#
# The ramps are truncated away from white at ``GLYPH_LO`` so the faintest drawn
# actuator stays visible, and the valve (blue) ramp is capped below pure navy at
# ``VALVE_HI`` so a strong valve never reads as the dark source SQUARE.

PUMP_CMAP_NAME, VALVE_CMAP_NAME = "Reds", "Blues"
GLYPH_LO = 0.32
PUMP_HI, VALVE_HI = 0.92, 0.86
GLYPH_ALPHA = (0.15, 0.95)
"""Opacity range for the activity encoding: an idle device stays faintly visible
rather than vanishing, so the eye can track the same device across a cycle."""

ASSETS = _Path(__file__).resolve().parent / "assets"


def truncated_cmap(name, lo, hi, n=256):
    """The named colormap restricted to its ``[lo, hi]`` slice."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    base = colormaps[name]
    return LinearSegmentedColormap.from_list(
        f"{name}_{lo:.2f}_{hi:.2f}", base(np.linspace(lo, hi, n)))


def pump_cmap():
    return truncated_cmap(PUMP_CMAP_NAME, GLYPH_LO, PUMP_HI)


def valve_cmap():
    return truncated_cmap(VALVE_CMAP_NAME, GLYPH_LO, VALVE_HI)


def glyph_colors():
    """``(pump, valve)`` at full intensity — the legend swatch colours."""
    from matplotlib.colors import to_hex

    return to_hex(pump_cmap()(1.0)), to_hex(valve_cmap()(1.0))


def _parse_transform(spec):
    from matplotlib.transforms import Affine2D

    if not spec:
        return Affine2D()
    m = _re.search(r"matrix\(([^)]+)\)", spec)
    if m:
        a, b, c, d, e, f = (float(x) for x in _re.split(r"[ ,]+", m.group(1).strip()))
        return Affine2D.from_values(a, b, c, d, e, f)
    m = _re.search(r"translate\(([^)]+)\)", spec)
    if m:
        p = [float(x) for x in _re.split(r"[ ,]+", m.group(1).strip())]
        return Affine2D().translate(p[0], p[1] if len(p) > 1 else 0.0)
    return Affine2D()


@_lru_cache(maxsize=8)
def icon_marker(name):
    """Parse an SVG in ``figures/assets/`` into a matplotlib Path usable as a scatter marker.

    Normalised to a unit box centred on the origin and y-flipped, so it behaves like
    any other marker: ``s`` is area in points squared and the glyph scales with it.

    Needs ``svgpath2mpl`` (declared in the ``figures`` extra). The icons are copied
    into this repo rather than read from ``../salhab_tunable`` so the figures build
    with the sibling repo absent — see ``figures/assets/README.md``.
    """
    import xml.etree.ElementTree as ET

    from matplotlib.path import Path as MPath
    from matplotlib.transforms import Affine2D
    try:
        from svgpath2mpl import parse_path
    except ImportError as exc:                    # pragma: no cover - env-dependent
        raise SystemExit(
            "the actuator glyphs need svgpath2mpl: pip install -e .[figures]") from exc

    root = ET.parse(ASSETS / name).getroot()
    ns = "{http://www.w3.org/2000/svg}"
    g = root.find(f"{ns}g")
    container = g if g is not None else root
    g_t = _parse_transform(g.get("transform") if g is not None else None)

    subs = []
    for el in container:
        tag = el.tag.split("}")[-1]
        e_t = _parse_transform(el.get("transform"))
        if tag == "path":
            subs.append(parse_path(el.get("d")).transformed(e_t + g_t))
        elif tag == "rect":
            x, y = float(el.get("x")), float(el.get("y"))
            w, h = float(el.get("width")), float(el.get("height"))
            rect = MPath([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]],
                         [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO,
                          MPath.CLOSEPOLY])
            subs.append(rect.transformed(e_t + g_t))
    comp = MPath.make_compound_path(*subs)

    v = comp.vertices
    cx = (v[:, 0].min() + v[:, 0].max()) / 2.0
    cy = (v[:, 1].min() + v[:, 1].max()) / 2.0
    scale = 1.0 / max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
    return comp.transformed(Affine2D().translate(-cx, -cy).scale(scale, -scale))


def glyph_rgba(color, fractions, alpha=GLYPH_ALPHA):
    """Class colour at an opacity set by each device's output fraction."""
    import matplotlib.colors as mcolors

    f = np.clip(np.asarray(fractions, dtype=float), 0.0, 1.0)
    rgba = np.tile(mcolors.to_rgba(color), (f.size, 1))
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * np.nan_to_num(f)
    return rgba


def activity_cmap(color, alpha=GLYPH_ALPHA, n=256):
    """The ramp the glyphs actually render as: the class colour over white, at the
    same opacity range. A mapping gets a colorbar, and this is the mapping."""
    from matplotlib.colors import ListedColormap, to_rgba

    f = np.linspace(0.0, 1.0, n)
    rgba = np.tile(np.asarray(to_rgba(color)), (n, 1))
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * f
    return ListedColormap(rgba)


# --------------------------------------------------------------------------
# pressure colour scale
# --------------------------------------------------------------------------

def squeezed_cmap(name=P_CMAP, gamma=PALE_GAMMA, n=512):
    """RdBu with its neutral band narrowed, so the near-floor region stays readable.

    The colorbar renders this same ramp, so the compression is visible rather than
    hidden.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    base = plt.get_cmap(name)
    t = np.linspace(0.0, 1.0, n)
    s = np.sign(t - 0.5) * np.abs(2.0 * t - 1.0) ** gamma * 0.5 + 0.5
    return LinearSegmentedColormap.from_list(f"{name}_sq{gamma}", base(s), N=n)


def floor_anchored_norm(field, center=P_MIN):
    """Symmetric Normalize centred on the service floor.

    RdBu is DIVERGING: its midpoint must sit where the polarity actually flips (the
    floor), not at the arithmetic middle of the range, which means nothing. Symmetric
    and unclipped so colour reads directly as below-floor against above-floor and the
    full span of the pressure field is visible.
    """
    from matplotlib.colors import Normalize
    f = np.asarray(field, dtype=float)
    f = f[np.isfinite(f)]
    r = float(np.max(np.abs(f - center))) if f.size else 1.0
    return Normalize(vmin=center - r, vmax=center + r)


def use_latex(force=None):
    """Enable LaTeX text if a working installation renders a trivial string.

    MiKTeX installs packages on demand and can stall on first use, so this probes
    with a throwaway render and silently falls back to mathtext.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    if force is False:
        return False
    try:
        matplotlib.rcParams.update({"text.usetex": True, "font.family": "serif",
                                    "font.serif": ["Computer Modern Roman"]})
        fig = plt.figure(figsize=(0.5, 0.5))
        fig.text(0.5, 0.5, r"$p_{\min}$")
        fig.canvas.draw()
        plt.close(fig)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  LaTeX unavailable ({str(e)[:60]}), falling back to mathtext")
        matplotlib.rcParams.update({"text.usetex": False, "font.family": "serif",
                                    "font.serif": ["DejaVu Serif"]})
        return False

# --- source symbols: a reservoir is NOT a tank -------------------------------
# A RESERVOIR is infinite head at fixed grade — no state, so it draws as the solid
# square salhab_tunable uses. A TANK is finite storage, drawn as a CAPSULE: the
# stadium a ground storage tank actually is in elevation, and a shape whose fill
# reads linearly as stored volume. Classify by the model's node type, never by
# name: a source named `T-*` can be a RESERVOIR, and then it is a square.
#
# `figures/anim/make_zoned_animation.py` carries its own copy of this geometry
# because it also needs the filled outline, not just the marker path.
TANK_W_FRAC, TANK_H_FRAC = 0.021, 0.036


def capsule_marker():
    """The tank capsule as a unit-box marker Path, for scatter and legends."""
    import numpy as _np
    from matplotlib.path import Path as _Path

    w, h = 2.0 * TANK_W_FRAC / TANK_H_FRAC, 2.0
    r = w / 2.0
    hh = max(h / 2.0 - r, 0.0)
    th = _np.linspace(0.0, _np.pi, 24)
    top = _np.column_stack((r * _np.cos(th), hh + r * _np.sin(th)))
    bot = _np.column_stack((-r * _np.cos(th), -hh - r * _np.sin(th)))
    return _Path(_np.vstack((top, bot)) / 2.0, closed=True)
