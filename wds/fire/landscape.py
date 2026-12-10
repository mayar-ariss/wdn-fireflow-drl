"""Landscape fire: arrival times by minimum travel time on pixels of fuel and terrain, and buildings.

The hazard of the impact chain (``wds/fire/chain.py``), on the rasters
``scripts/data/fetch_landscape.py`` writes. The fuel is made at WorldCover's 10 m (three
pixels to the side of a 30 m LANDFIRE cell): WorldCover's class says what covers a pixel,
LANDFIRE which Scott & Burgan model it burns as, that of the nearest LANDFIRE cell of the
class's family (``COVER``). Footprints are roofs, not fuel. The fire runs on pixels of
``cell_m``, a multiple of 10 m, each taking the most common fuel of its 10 m pixels:

- vegetation spreads at Behave's Rothermel rate (``surface_rates``) for its model, slope and
  aspect under the fire's moisture and wind;
- cropland burns as its field's crop (the CDL class) leaves it, by ``crop_fuels``, or as
  ``cropland_as``;
- water, bare ground, roofs, roads and other built-up land do not burn.

The wind may change every ``period_s`` (an hour): the front then grows under each period's
wind from where the last left it, as FSim restarts from each day's perimeter (Finney et al.
2011), carrying the part-crossed step into each pixel to the next period's rate.

Buildings are nodes of the spread graph, joined to the pixels their footprint touches or
borders. One catches when the front reaches such a pixel, with probability ``catch_prob``
drawn per building and fire. A burning building lights those pixels, and every building
within ``max_gap_m`` of it, in Hamada's (1951) time from one building to the next, with
the HAZUS low-wind correction, as ELMFIRE implements it (``hamada``).

Each rate is an ellipse (head, backing, length to width) with the ignition behind its
centre (``ros_towards``). The front reaches each pixel along the fastest path from the
ignition: FlamMap's minimum travel time (Finney 2002, Can. J. For. Res. 32:1420), the
large-fire engine of FSim. A step's time is its length times the mean slowness of the
pixels under it, so a step pays for every pixel it crosses and cannot jump a firebreak.
Paths take 48 directions (every step within 4 pixels): on uniform fuel, arrival is
within 4 % of the analytic ellipse at L/B 1.6 and 6 % at L/B 2.5, with under 1 % mean
bias (``tests/test_fire_landscape.py``).

Constant fuel moisture; no spotting or crown fire. A point is exposed when the front reaches
any pixel within ``exposure_m`` of it.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from wds.fire.surface import surface_rates

FT_TO_M = 0.3048
BUILDING, NB1_URBAN, NB3_AGRICULTURE = 90, 91, 93     # 90: a roof pixel, non-burnable; FBFM40 leaves it unused
#: WorldCover class -> the FBFM40 family its pixels burn as, [first, last + 1) model
#: number (timber, shrub, grass), or the non-burnable model; "crop" is ``cropland_as``.
COVER = {10: (161, 190), 20: (141, 150), 30: (101, 125), 40: "crop", 50: NB1_URBAN, 60: 99, 70: 92,
         80: 98, 90: (101, 125), 95: (161, 190), 100: (101, 125)}
#: path directions reach this many pixels (see ``stencil``): 48 directions. Against the
#: analytic ellipse at L/B 2.5, 16 directions (reach 2) err up to 24 %, 32 up to 10 %, 48 6 %.
REACH = 4
EPS_S = 1e-3        # s from the front at a pixel to a building on it catching


@dataclass
class Landscape:
    """Fuel, terrain and buildings, north up, in a projected CRS in metres (the grid CRS)."""
    fuel: np.ndarray                    # [H, W] fuel model numbers (FBFM40); < 100 non-burnable
    slope_pct: np.ndarray               # [H, W]
    aspect_deg: np.ndarray              # [H, W] compass direction the slope faces; < 0 flat
    cell_m: float
    west: float                         # grid-CRS x of the west edge
    north: float                        # grid-CRS y of the north edge
    bldg_px: Optional[np.ndarray] = None    # [L, 2] building id 1..n, flat pixel it touches or borders
    bldg_xy: Optional[np.ndarray] = None    # [n + 1, 2] footprint centroids, grid CRS; row 0 unused
    bldg_dim: Optional[np.ndarray] = None   # [n + 1] plan dimension (root of the area), m; row 0 unused
    bldg_pairs: Optional[np.ndarray] = None  # [P, 3] building i, j > i and their footprints' gap, m
    fire_resistant: float = 0.0         # Hamada's share of fire-resistant buildings
    max_gap_m: float = 30.0             # a building lights another only this close
    crs_inp: Optional[str] = None       # chain coordinates: this CRS in US feet; None = the grid CRS
    wind_obs: Optional[np.ndarray] = None   # [T, 3] hourly: local hours since 1970, 20-ft wind m/s,
                                            # direction it blows from (nan: calm or variable); nan: no report
    north_deg: float = field(init=False)    # compass bearing, in the grid, of the chain's +y axis

    def __post_init__(self):
        flat = (self.aspect_deg < 0) | (self.slope_pct <= 0)
        self.slope_pct = np.where(flat, 0, self.slope_pct)
        self.aspect_deg = np.where(flat, -1, self.aspect_deg)
        self.n_bldg = 0 if self.bldg_dim is None else len(self.bldg_dim) - 1
        if self.bldg_px is None:
            self.bldg_px = np.zeros((0, 2), int)
        if self.bldg_xy is None:
            self.bldg_xy = np.zeros((self.n_bldg + 1, 2))
        pairs = np.zeros((0, 3)) if self.bldg_pairs is None else np.asarray(self.bldg_pairs, float).reshape(-1, 3)
        self.bldg_pairs = pairs[(pairs[:, :2] <= self.n_bldg).all(axis=1) & (pairs[:, 2] <= self.max_gap_m)]
        self.veg = self.fuel >= 100
        self.burnable = self.veg
        # Behave runs once per distinct (fuel, slope, aspect), not per pixel
        code = (self.fuel[self.veg].astype(np.int64) * 10000 + self.slope_pct[self.veg]) * 1000 + self.aspect_deg[self.veg] + 1
        code, inv = np.unique(code, return_inverse=True)
        self._keys = np.c_[code // 10_000_000, code // 1000 % 10000, code % 1000 - 1]
        self._key = np.full(self.fuel.shape, len(self._keys), np.int32)   # past the last key: no vegetation
        self._key[self.veg] = inv.ravel()
        if self.crs_inp is None:
            self.north_deg = 0.0
        else:   # the grid and the chain's CRS differ by their meridian convergence
            mid = self.to_chain(np.array([[self.west + self.cell_m * self.fuel.shape[1] / 2,
                                           self.north - self.cell_m * self.fuel.shape[0] / 2]]))[0]
            a, b = self.to_grid(np.array([mid, mid + (0.0, 1000.0)]))
            self.north_deg = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))

    def to_grid(self, p: np.ndarray) -> np.ndarray:
        """Chain metres [N, 2] -> grid CRS."""
        if self.crs_inp is None:
            return p
        return np.column_stack(_transformer(self.crs_inp, "EPSG:5070").transform(p[:, 0] / FT_TO_M, p[:, 1] / FT_TO_M))

    def to_chain(self, g: np.ndarray) -> np.ndarray:
        """Grid CRS [N, 2] -> chain metres."""
        if self.crs_inp is None:
            return g
        return np.column_stack(_transformer("EPSG:5070", self.crs_inp).transform(g[:, 0], g[:, 1])) * FT_TO_M

    @cached_property
    def centres(self) -> np.ndarray:
        """[H * W, 2] chain metres of each pixel's centre, row-major."""
        r, c = np.mgrid[:self.fuel.shape[0], :self.fuel.shape[1]]
        return self.to_chain(np.c_[self.west + (c.ravel() + 0.5) * self.cell_m,
                                   self.north - (r.ravel() + 0.5) * self.cell_m])

    def rowcol(self, pts) -> tuple:
        """Pixel (row, col) of each chain-metre point; -1 off the grid."""
        g = self.to_grid(np.asarray(pts, dtype=float).reshape(-1, 2))
        r = np.floor((self.north - g[:, 1]) / self.cell_m).astype(int)
        c = np.floor((g[:, 0] - self.west) / self.cell_m).astype(int)
        off = (r < 0) | (c < 0) | (r >= self.fuel.shape[0]) | (c >= self.fuel.shape[1])
        return np.where(off, -1, r), np.where(off, -1, c)

    def nearest_building(self, pts, radius_m: float) -> np.ndarray:
        """Id of the building whose centroid is nearest each chain-metre point, if within
        ``radius_m``; else 0."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        if not self.n_bldg:
            return np.zeros(len(pts), int)
        d, k = self._bldg_tree.query(self.to_grid(pts), distance_upper_bound=radius_m)
        return np.where(np.isfinite(d), np.minimum(k, self.n_bldg - 1) + 1, 0)

    @cached_property
    def _bldg_tree(self):
        from scipy.spatial import cKDTree
        return cKDTree(self.bldg_xy[1:])

    def rates(self, moisture, wind_m_s: float, heading_grid_deg: float) -> tuple:
        """Per vegetation key (``_keys``, one per distinct fuel, slope and aspect): head and
        backing rates (m/s), length to width and the compass direction of the head in the grid."""
        fm, slope, aspect = self._keys.T
        upslope = np.where(aspect < 0, heading_grid_deg, (aspect + 180.0) % 360.0)
        head, back, lb, dirn = surface_rates(fm, moisture, wind_m_s, slope / 100.0,
                                             (heading_grid_deg - upslope) % 360.0)
        return head, back, lb, upslope + dirn


@lru_cache(maxsize=None)
def _transformer(src: str, dst: str):
    from pyproj import Transformer
    return Transformer.from_crs(src, dst, always_xy=True)


def hamada(dim_m, gap_m, wind_m_s: float, fire_resistant: float = 0.0) -> tuple:
    """Hamada (1951) urban fire spread with the HAZUS low-wind correction, as ELMFIRE
    implements it: head (downwind) and backing (upwind) rates in m/s, and length to
    width. ``dim_m`` is the mean building plan dimension, ``gap_m`` the mean separation
    and ``wind_m_s`` the 20-ft wind, as ELMFIRE passes them."""
    a, d, v, fb = np.asarray(dim_m, float), np.asarray(gap_m, float), float(wind_m_s), float(fire_resistant)

    def minutes(c1, c2, c3, c4, c5):     # for a fully developed fire to reach the next building
        g = c4 + c5 * v
        return ((1 - fb) * (3 + 0.375 * a + 8 * d / g) + fb * (5 + 0.625 * a + 16 * d / g)) / (
            c1 * (1 + c2 * v + c3 * v ** 2))

    t_d = minutes(1.6, 0.1, 0.007, 25.0, 2.5)       # downwind
    t_s = minutes(1.0, 0.0, 0.005, 5.0, 0.25)       # sidewind
    t_u = minutes(1.0, 0.0, 0.002, 5.0, 0.2)        # upwind
    x_t = 120.0                         # min: Hamada's spread settles to a constant rate by then
    k_d = np.maximum((a + d) / t_d * x_t, 1e-10)
    k_s = np.maximum((a / 2 + d) + (a + d) / t_s * (x_t - t_s), 1e-10)
    k_u = np.maximum((a / 2 + d) + (a + d) / t_u * (x_t - t_u), 1e-10)
    v_d, v_s, v_u = (np.maximum((a + d) / t, 1e-10) for t in (t_d, t_s, t_u))        # m/min
    if v <= 10.0:    # HAZUS: towards calm, every direction tends to one rate
        calm = (k_d * v_s + v_d * k_s + k_u * v_s + v_u * k_s) * np.sqrt(2.0 / (k_d + k_u) / k_s) * (1 - v / 10) / 4
        v_d, v_s, v_u = (np.maximum(r * v / 10 + calm, 1e-10) for r in (v_d, v_s, v_u))
    small = np.minimum(np.minimum(k_d, k_s), k_u) <= 0.1
    v_d, v_s, v_u = (np.where(small, k / x_t, r) for k, r in ((k_d, v_d), (k_s, v_s), (k_u, v_u)))
    return v_d / 60.0, v_u / 60.0, np.minimum((v_d + v_u) / 2 / v_s, 10.0)


def load_landscape(path, cropland_as: Optional[str] = None, crs_inp: str = "EPSG:3089",
                   max_gap_m: float = 30.0, fire_resistant: float = 0.0, cell_m: float = 10.0,
                   crop_fuels: Optional[dict] = None) -> Landscape:
    """The rasters, footprints and wind ``fetch_landscape.py`` wrote, on pixels of ``cell_m``
    (a multiple of WorldCover's 10 m; rows and columns past the last whole pixel are dropped).
    ``crop_fuels`` maps a CDL class to the fuel model its fields burn as (None: unburnable);
    other cropland burns as ``cropland_as`` (e.g. ``"GR2"``; None: unburnable). ``crs_inp`` is the
    INP's CRS, in US feet; shortcut: the one CRS of the one pinned network, move it to its
    config with a second."""
    import rasterio
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    from wds.fire.fuel_models import fuel_model

    path = Path(path)
    with rasterio.open(path / "fbfm40.tif") as src:
        lf, t30 = src.read(1).astype(np.int16), src.transform
    with rasterio.open(path / "slope_pct.tif") as src:
        slope = src.read(1)
    with rasterio.open(path / "aspect.tif") as src:
        aspect = src.read(1)
    with rasterio.open(path / "worldcover.tif") as src:
        cover, t = src.read(1), src.transform
    k = round(t30.a / t.a)
    if cover.shape != (lf.shape[0] * k, lf.shape[1] * k) or (t.c, t.f) != (t30.c, t30.f):
        raise ValueError(f"{path}: worldcover.tif is not LANDFIRE's grid at 1/{k}")
    up = lambda a: np.repeat(np.repeat(a, k, axis=0), k, axis=1)       # noqa: E731
    fuel, nearest = np.zeros(cover.shape, np.int16), {}
    for cls in np.unique(cover).tolist():
        if cls not in COVER:
            raise ValueError(f"WorldCover class {cls} has no fuel")
        to, m = COVER[cls], cover == cls
        if to == "crop":
            to = fuel_model(cropland_as).number if cropland_as else NB3_AGRICULTURE
        if isinstance(to, tuple):       # the model of the nearest LANDFIRE cell of the family
            if to not in nearest:
                fam = (lf >= to[0]) & (lf < to[1])
                if not fam.any():
                    raise ValueError(f"no LANDFIRE model in [{to[0]}, {to[1]}) to burn WorldCover class {cls} as")
                ri, ci = distance_transform_edt(~fam, return_distances=False, return_indices=True)
                nearest[to] = up(lf[ri, ci])
            to = nearest[to][m]
        fuel[m] = to
    if crop_fuels:      # each field as its crop leaves it
        with rasterio.open(path / "cdl.tif") as src:
            if src.transform != t30 or src.shape != lf.shape:
                raise ValueError(f"{path}: cdl.tif is not on LANDFIRE's grid")
            crop = up(src.read(1))
        for code, model in crop_fuels.items():
            fuel[(cover == 40) & (crop == int(code))] = fuel_model(model).number if model else NB3_AGRICULTURE

    rings = [np.asarray(f["geometry"]["coordinates"][0], float)
             for f in json.loads((path / "buildings.geojson").read_text())["features"]]
    ids = rasterize(((({"type": "Polygon", "coordinates": [r.tolist()]}, i + 1) for i, r in enumerate(rings))),
                    out_shape=cover.shape, transform=t, fill=0, dtype="int32")
    fuel[ids > 0] = BUILDING                # roofs are not surface fuel
    # each building on its footprint's 10 m pixels and the one under its centre
    cen = np.array([r[:-1].mean(axis=0) for r in rings])
    fr, fc = np.nonzero(ids)
    fid = np.r_[ids[fr, fc], np.arange(1, len(rings) + 1)]
    fr, fc = np.r_[fr, ((t.f - cen[:, 1]) // t.a).astype(int)], np.r_[fc, ((cen[:, 0] - t.c) // t.a).astype(int)]

    kc = round(cell_m / t.a)
    if not math.isclose(kc * t.a, cell_m) or kc < 1:
        raise ValueError(f"cell_m {cell_m} is not a multiple of WorldCover's {t.a} m")
    H, W = fuel.shape[0] // kc, fuel.shape[1] // kc
    if kc > 1:  # each pixel the most common fuel of its kc x kc; terrain from the one at its centre
        block = fuel[:H * kc, :W * kc].reshape(H, kc, W, kc)
        models = np.unique(block)
        fuel = models[np.argmax([(block == m).sum(axis=(1, 3)) for m in models], axis=0)].astype(np.int16)
    sub = lambda a: up(a)[kc // 2:H * kc:kc, kc // 2:W * kc:kc]       # noqa: E731
    area = np.array([0.5 * abs(np.dot(r[:-1, 0], r[1:, 1]) - np.dot(r[1:, 0], r[:-1, 1])) for r in rings])  # shoelace
    # gap between two footprints: least distance between their outlines, as points 5 m
    # apart or closer (within 0.3 m of the exact gap at 10 m)
    a = np.concatenate([r[:-1] for r in rings])
    b = np.concatenate([r[1:] for r in rings])
    owner = np.repeat(np.arange(1, len(rings) + 1), [len(r) - 1 for r in rings])
    n = np.maximum(1, np.ceil(np.hypot(*(b - a).T) / 5.0)).astype(int)
    s = np.repeat(np.arange(len(a)), n)
    pts = a[s] + (b - a)[s] * ((np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n))[:, None]
    p = cKDTree(pts).query_pairs(max_gap_m, output_type="ndarray")
    i, j = owner[s][p[:, 0]], owner[s][p[:, 1]]
    p, i, j = p[i != j], i[i != j], j[i != j]
    i, j, gap = np.minimum(i, j), np.maximum(i, j), np.hypot(*(pts[p[:, 0]] - pts[p[:, 1]]).T)
    o = np.lexsort((gap, j, i))
    i, j, gap = i[o], j[o], gap[o]
    first = np.r_[True, (i[1:] != i[:-1]) | (j[1:] != j[:-1])]
    return Landscape(fuel, sub(slope), sub(aspect), float(cell_m), float(t.c), float(t.f),
                     building_links(fr, fc, fid, kc, (H, W)), np.r_[[[np.nan, np.nan]], cen], np.r_[0.0, np.sqrt(area)],
                     np.c_[i[first], j[first], gap[first]], float(fire_resistant), float(max_gap_m), crs_inp,
                     _hourly_wind(path / "wind.csv") if (path / "wind.csv").exists() else None)


def _hourly_wind(csv: Path) -> np.ndarray:
    """``Landscape.wind_obs`` from ``fetch_landscape.py``'s ``wind.csv``: ASOS knots at 10 m to
    m/s at 20 ft by dividing by 1.15 (Turner & Lawson 1978); a report at hh:54 stands for
    the hour from hh+1:00; the first report of an hour repeated by the fall clock change."""
    import pandas as pd

    d = pd.read_csv(csv)
    hour = ((pd.to_datetime(d["valid"]).dt.round("h") - pd.Timestamp("1970-01-01")) // pd.Timedelta("1h")).to_numpy()
    u = d["sknt"].to_numpy(float) * 0.514444 / 1.15
    frm = np.where(u > 0, d["drct"].to_numpy(float), np.nan)
    hour, first = np.unique(hour, return_index=True)
    out = np.full((hour[-1] - hour[0] + 1, 3), np.nan)
    out[:, 0] = hour[0] + np.arange(len(out))
    out[hour - hour[0], 1:] = np.c_[u, frm][first]
    return out


def building_links(r, c, ids, k: int, shape) -> np.ndarray:
    """[L, 2] (building id, flat pixel) for each building at fine pixels (``r``, ``c``): the
    pixels of k x k fine ones, on a grid of ``shape``, that hold those fine pixels or their
    8 neighbours, where the front meets the building."""
    H, W = shape
    d = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    rr, cc = np.asarray(r)[:, None] + d[:, 0], np.asarray(c)[:, None] + d[:, 1]
    ok = (rr >= 0) & (rr < H * k) & (cc >= 0) & (cc < W * k)
    code = np.unique(np.broadcast_to(np.asarray(ids)[:, None], ok.shape)[ok].astype(np.int64) * (H * W)
                     + (rr[ok] // k) * W + cc[ok] // k)
    return np.c_[code // (H * W), code % (H * W)]


class LandscapeFire:
    """One fire's weather on a landscape. Construction builds the spread graph of each period
    of steady wind; ``time_to`` finds the pixels a fire can start from to reach some points,
    ``ignite`` runs it."""

    def __init__(self, land: Landscape, moisture: Sequence[float], wind_m_s, heading_deg,
                 t0_s: float, t_stop_s: float, exposure_m: float = 30.0, catch_prob: float = 1.0,
                 catch_seed: int = 0, period_s: float = 3600.0):
        """``wind_m_s`` (20 ft) and ``heading_deg`` (compass, where the wind blows to): one
        value, or one per ``period_s`` from ignition, the last holding to ``t_stop_s``."""
        self.land, self.t0_s, self.t_stop_s, self.exposure_m = land, float(t0_s), float(t_stop_s), float(exposure_m)
        self.period_s = float(period_s)
        wind, head = np.broadcast_arrays(np.atleast_1d(np.asarray(wind_m_s, float)),
                                         np.atleast_1d(np.asarray(heading_deg, float)))
        n = max(1, min(len(wind), math.ceil((self.t_stop_s - self.t0_s) / self.period_s)))
        catches = np.random.default_rng(catch_seed).random(land.n_bldg + 1) < catch_prob
        # one CSR structure for every period (a step is finite iff its pixels burn, in any
        # wind); each period's seconds, float32
        built, fin, self._data = {}, None, []
        for w, h in zip(wind[:n].tolist(), head[:n].tolist()):
            if (w, h) not in built:
                costs, dirs, extra = spread_costs(land, moisture, w, h + land.north_deg, catches)
                ew = np.zeros(0) if extra is None else extra[2]
                if fin is None:     # packed once: each entry's index in [costs, extra seconds]
                    fin = np.isfinite(costs)
                    at = np.arange(costs.size + len(ew), dtype=float)
                    g = _csr(at[:costs.size].reshape(costs.shape), dirs,
                             None if extra is None else (extra[0], extra[1], at[costs.size:]), land.n_bldg, fin)
                    self._indptr, self._indices, src = g.indptr, g.indices, g.data.astype(np.int64)
                elif (np.isfinite(costs) != fin).any():
                    raise AssertionError("a step's finiteness changed with the wind")
                built[(w, h)] = np.r_[costs.ravel(), ew.astype(np.float32)][src]
            self._data.append(built[(w, h)])
        self.x0 = self.y0 = math.nan
        self.tau = np.full(land.fuel.shape, np.inf)
        self.tau_b = np.full(land.n_bldg + 1, np.inf)      # by building id; 0 = none

    def time_to(self, pts) -> np.ndarray:
        """[H, W] seconds after ignition in each pixel that the front comes within
        ``exposure_m`` of any of ``pts``; inf if never by the growth stop. Exact under one
        wind; under several a lower bound, each step at its fastest period's rate."""
        from scipy.sparse.csgraph import dijkstra

        dst = np.unique(self._cells_within(pts, self.exposure_m)[1])
        if not dst.size:
            return np.full(self.land.fuel.shape, np.inf)
        data = self._data[0] if len(self._data) == 1 else np.minimum.reduce(self._data)
        return dijkstra(self._graph(data).T.tocsr(), indices=dst, min_only=True,
                        limit=self.t_stop_s - self.t0_s)[:self.land.fuel.size].reshape(self.land.fuel.shape)

    def ignite(self, x0: float, y0: float) -> "LandscapeFire":
        """Ignite at (x0, y0) at ``t0_s``: sets ``tau``, seconds after ignition the front
        reaches each pixel, inf past the growth stop."""
        self.x0, self.y0 = float(x0), float(y0)
        (r,), (c,) = self.land.rowcol((x0, y0))
        H, W = self.land.fuel.shape
        d = (np.full(len(self._indptr) - 1, np.inf) if r < 0 or not self.land.burnable[r, c] else
             self._spread(int(r * W + c)))
        self.tau, self.tau_b = d[:H * W].reshape(H, W), np.r_[np.inf, d[H * W:]]
        return self

    def _spread(self, src: int) -> np.ndarray:
        """Seconds after ignition at node ``src`` the front reaches each node. Each period
        runs from a source joined to every node burned by its start (0 s) and to each node
        whose best step was part-crossed then, in the rest of that step at its new rate."""
        from scipy.sparse.csgraph import dijkstra

        n, end, K = len(self._indptr) - 1, self.t_stop_s - self.t0_s, len(self._data)
        tau = np.full(n, np.inf)
        seeds, w, via = np.array([src]), np.zeros(1), np.array([-1])   # via: the step's burning end
        for k, data in enumerate(self._data):
            lo, hi = k * self.period_s, end if k == K - 1 else min((k + 1) * self.period_s, end)
            dist, pred = dijkstra(self._graph(data, seeds, w), indices=n, limit=end - lo, return_predecessors=True)
            d = lo + dist[:n]
            new = ~(tau <= lo)
            tau[new & (d <= hi)] = d[new & (d <= hi)]
            if k == K - 1 or hi >= end:
                break
            v = np.flatnonzero(new & np.isfinite(d) & (d > hi))
            p = pred[v]
            seed_via = np.full(n, -1)
            seed_via[seeds] = via
            u = np.where(p == n, seed_via[v], p)
            ok = (u >= 0) & ((p == n) | (tau[np.minimum(p, n - 1)] <= hi))      # the step into v began by hi
            v, u = v[ok], u[ok]
            pos = self._edge(u, v)
            rest = (d[v] - hi) / data[pos] * self._data[k + 1][pos]
            burned = np.flatnonzero(tau <= hi)
            seeds, w, via = np.r_[burned, v], np.r_[np.zeros(len(burned)), rest], np.r_[np.full(len(burned), -1), u]
            keep = np.isfinite(w)
            seeds, w, via = seeds[keep], w[keep], via[keep]
        return tau

    def _graph(self, data, seeds=None, w=None):
        """The CSR with ``data``; with ``seeds``, one more node: a source with an edge of
        ``w`` seconds to each."""
        from scipy.sparse import csr_matrix

        n = len(self._indptr) - 1
        if seeds is None:
            return csr_matrix((data.astype(np.float64), self._indices, self._indptr), shape=(n, n))
        return csr_matrix((np.r_[data, w], np.r_[self._indices, seeds.astype(self._indices.dtype)],
                           np.r_[self._indptr, self._indptr[-1] + len(seeds)]), shape=(n + 1, n + 1))

    def _edge(self, u, v) -> np.ndarray:
        """Index in the CSR of the step from node ``u[i]`` to ``v[i]``, for each i."""
        start, cnt = self._indptr[u], np.diff(self._indptr)[u]
        rows = np.repeat(np.arange(len(u)), cnt)
        pos = np.repeat(start, cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        hit = self._indices[pos] == np.asarray(v)[rows]
        out = np.full(len(u), -1)
        r, first = np.unique(rows[hit], return_index=True)
        out[r] = pos[hit][first]
        if (out < 0).any():
            raise AssertionError("a predecessor without its step")
        return out

    def arrival_s(self, pts, radius_m: Optional[float] = None) -> np.ndarray:
        """Seconds from episode start when the front first burns a pixel within ``radius_m``
        (default ``exposure_m``) of each point; inf if never."""
        i, cells = self._cells_within(pts, self.exposure_m if radius_m is None else radius_m)
        out = np.full(len(np.asarray(pts, dtype=float).reshape(-1, 2)), np.inf)
        np.minimum.at(out, i, self.tau.flat[cells])
        return self.t0_s + out

    def building_arrival_s(self, ids) -> np.ndarray:
        """Seconds from episode start when each building (id; 0 = none) catches; inf if never."""
        return self.t0_s + self.tau_b[np.asarray(ids, dtype=int)]

    def buildings_burned(self, by_s: float) -> int:
        """Buildings caught by ``by_s`` seconds from episode start."""
        return int((self.tau_b[1:] <= by_s - self.t0_s).sum())

    def burned_ha(self, by_s: float) -> float:
        """Area burned by ``by_s`` seconds from episode start."""
        return float((self.tau <= by_s - self.t0_s).sum()) * self.land.cell_m ** 2 / 1e4

    def _cells_within(self, pts, radius_m: float) -> tuple:
        """(point index, flat pixel index) of every pixel within ``radius_m`` of each point."""
        land, cell = self.land, self.land.cell_m
        g = land.to_grid(np.asarray(pts, dtype=float).reshape(-1, 2))
        gx, gy = g[:, 0, None, None], g[:, 1, None, None]
        off = np.arange(-int(radius_m // cell) - 1, int(radius_m // cell) + 2)
        r = np.floor((land.north - gy) / cell).astype(int) + off[:, None]
        c = np.floor((gx - land.west) / cell).astype(int) + off[None, :]
        west, north = land.west + c * cell, land.north - r * cell        # each cell's corner
        dx = np.maximum(np.maximum(west - gx, gx - west - cell), 0.0)
        dy = np.maximum(np.maximum(gy - north, north - cell - gy), 0.0)
        H, W = land.fuel.shape
        ok = (np.hypot(dx, dy) <= radius_m) & (r >= 0) & (r < H) & (c >= 0) & (c < W)
        return np.broadcast_to(np.arange(len(g))[:, None, None], ok.shape)[ok], (r * W + c)[ok]


def stencil(reach: int):
    """Path directions: every (d_row, d_col) within ``reach`` cells that no shorter step repeats."""
    return [(dr, dc) for dr in range(-reach, reach + 1) for dc in range(-reach, reach + 1)
            if (dr, dc) != (0, 0) and math.gcd(abs(dr), abs(dc)) == 1]


def spread_costs(land: Landscape, moisture, wind_m_s: float, heading_grid_deg: float,
                 catches: Optional[np.ndarray] = None, reach: int = REACH):
    """Seconds for the front to step between nodes, the pixels, row-major, then building
    1..n: ``(costs [H, W, D], stencil, (source, target, seconds) of the other edges)``. ``heading_grid_deg`` is the wind's compass direction in the grid CRS;
    ``catches[id]`` whether that building catches from the front (default: all).

    A step between vegetation pixels takes its length times the mean slowness (1 / rate
    towards the step's direction) at ``4 * max(|d_row|, |d_col|)`` points along it, each in
    the pixel under it. The front at a vegetation pixel a building touches lights it, if it
    catches; a burning building lights those pixels in Hamada's time to burn through it (no
    gap) towards each, and another building in his time to reach it across their gap."""
    H, W = land.fuel.shape
    head, back, lb, dirn = land.rates(moisture, wind_m_s, heading_grid_deg)
    dirs = stencil(reach)
    costs = np.full((H, W, len(dirs)), np.inf, np.float32)      # pixel-major: CSR rows in one pass
    for d, (dr, dc) in enumerate(dirs):
        phi = math.atan2(dc, -dr)           # compass: columns run east, rows south
        with np.errstate(divide="ignore", invalid="ignore"):
            table = np.where(head > 0, 1.0 / ros_towards(head, back, lb, dirn, phi), np.inf)  # moisture past extinction: no spread
        slow = np.r_[table, np.inf].astype(np.float32)[land._key]
        r_lo, r_hi, c_lo, c_hi = max(0, -dr), H - max(0, dr), max(0, -dc), W - max(0, dc)
        shift = lambda a, o_r, o_c: a[r_lo + o_r:r_hi + o_r, c_lo + o_c:c_hi + o_c]   # noqa: E731
        n = 4 * max(abs(dr), abs(dc))
        samples = Counter((math.floor(dr * (k + 0.5) / n + 0.5), math.floor(dc * (k + 0.5) / n + 0.5)) for k in range(n))
        costs[r_lo:r_hi, c_lo:c_hi, d] = sum(w * shift(slow, o_r, o_c) for (o_r, o_c), w in samples.items()) * \
            np.float32(land.cell_m * math.hypot(dr, dc) / n)
    extra = None
    if land.n_bldg:
        node = H * W - 1 + np.arange(land.n_bldg + 1)              # building id -> node
        catches = np.ones(land.n_bldg + 1, bool) if catches is None else np.asarray(catches, bool)
        b, px = land.bldg_px.T
        b, px = b[land.veg.flat[px]], px[land.veg.flat[px]]
        on = catches[b]
        r, c = np.divmod(px, W)
        dx = land.west + (c + 0.5) * land.cell_m - land.bldg_xy[b, 0]
        dy = land.north - (r + 0.5) * land.cell_m - land.bldg_xy[b, 1]
        phi = np.where(np.hypot(dx, dy) > 1e-6, np.arctan2(dx, dy), math.radians(heading_grid_deg))
        out = land.bldg_dim[b] / ros_towards(*hamada(land.bldg_dim[b], 0.0, wind_m_s, land.fire_resistant),
                                             heading_grid_deg, phi)
        i, j, gap = land.bldg_pairs.T
        i, j = i.astype(int), j.astype(int)
        i, j, gap = np.r_[i, j], np.r_[j, i], np.r_[gap, gap]
        dx, dy = (land.bldg_xy[j] - land.bldg_xy[i]).T
        rate = ros_towards(*hamada(land.bldg_dim[i], gap, wind_m_s, land.fire_resistant), heading_grid_deg,
                           np.arctan2(dx, dy))
        extra = (np.r_[px[on], node[b], node[i]], np.r_[node[b[on]], px, node[j]],
                 np.r_[np.full(on.sum(), EPS_S), out, ((land.bldg_dim[i] + land.bldg_dim[j]) / 2 + gap) / rate])
    return costs, dirs, extra


def _csr(costs: np.ndarray, dirs, extra=None, n_more: int = 0, fin: Optional[np.ndarray] = None):
    """CSR graph of the steps ``costs[row, col, d]`` from each pixel along ``dirs[d]`` where
    ``fin`` (default: finite) and the ``extra`` (source, target, seconds) edges, among the
    pixels and ``n_more`` nodes after them; each row its steps, then its extras."""
    from scipy.sparse import csr_matrix

    H, W, D = costs.shape
    N = H * W
    costs = costs.reshape(N, D)
    off = np.array([dr * W + dc for dr, dc in dirs], np.int32)
    fin = np.isfinite(costs) if fin is None else fin.reshape(N, D)
    n_step = np.r_[fin.sum(axis=1), np.zeros(n_more, int)]
    es, ed, ew = (np.zeros(0, int), np.zeros(0, int), np.zeros(0)) if extra is None else extra
    o = np.argsort(es, kind="stable")
    es, ed, ew = es[o], ed[o], ew[o]
    n_ext = np.bincount(es, minlength=N + n_more)
    indptr = np.zeros(N + n_more + 1, np.int64)
    np.cumsum(n_step + n_ext, out=indptr[1:])
    data, indices = np.empty(indptr[-1]), np.empty(indptr[-1], np.int32)
    k, chunk = 0, 1 << 16
    for s0 in range(0, N, chunk):       # the steps, packed
        f = fin[s0:s0 + chunk]
        m = int(f.sum())
        data[k:k + m] = costs[s0:s0 + chunk][f]
        indices[k:k + m] = (np.arange(s0, s0 + len(f), dtype=np.int32)[:, None] + off)[f]
        k += m
    if len(es):     # open a gap after each row with extras: move the steps behind it, last first
        rows = np.unique(es)
        step_end, ext_upto = np.cumsum(n_step), np.cumsum(n_ext)
        for a, b, sh in reversed(list(zip(step_end[rows].tolist(), np.r_[step_end[rows[1:]], k].tolist(),
                                          ext_upto[rows].tolist()))):
            data[a + sh:b + sh], indices[a + sh:b + sh] = data[a:b].copy(), indices[a:b].copy()
        pos = indptr[es] + n_step[es] + np.arange(len(es)) - np.searchsorted(es, es)
        data[pos], indices[pos] = ew, ed
    return csr_matrix((data, indices, indptr), shape=(N + n_more, N + n_more))


def ros_towards(head, back, lb, head_deg, phi_rad):
    """Spread rate towards compass ``phi`` from the ignition of an ellipse with these head
    and backing rates and length to width, the ignition ``(head - back) / 2`` behind its
    centre. With Behave's rates that is the rear focus (``SurfaceFire.ros_towards``)."""
    a = (head + back) / 2.0
    b, c = a / lb, (head - back) / 2.0
    psi = phi_rad - np.radians(head_deg)
    cos, sin = np.cos(psi), np.sin(psi)
    qa = (cos / a) ** 2 + (sin / b) ** 2
    qb = c * cos / a ** 2
    return (qb + np.sqrt(qb ** 2 - qa * ((c / a) ** 2 - 1.0))) / qa
