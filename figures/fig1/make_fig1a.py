"""Figure 1 panel (a): the shipped network, its demand, and its bare pressure field.

A 1-row x 3-column panel, one row per shipped network, in the visual language of
``../salhab_tunable``'s Figure 1:

  col 0  TOPOLOGY   pipes in navy over a desaturated satellite basemap (reproject
                    EPSG:3089 -> Web Mercator; Esri -> Google tiles), fixed-head
                    sources as black squares, ground-distance scale bar. Titled with
                    the real town each system serves (salhab_netmatch identification),
                    size in the subtitle. Same machinery as that repo's fig1a.
  col 1  DEMAND     per-node 5-min demand traces over 24 h, coloured by demand
                    category, log ordinate. Same construction as its fig1c column 1.
  col 2  PRESSURE   DDA gauge-pressure heatmap over REAL "J-*" junctions only,
                    nodes sorted by mean pressure, diverging RdBu anchored on the
                    service floor (``figures.common.P_MIN``), so white reads as
                    "at the floor" and the
                    red/blue poles as below/above it. Each row carries its OWN scale
                    and its OWN colorbar beside it, following figS1. Colours are not
                    comparable across rows.

The pressure field is the BARE SKELETON — ``data/inp/<name>_bare.inp``, every pump
and valve stripped, tanks retained — which is the baseline this package reports.
Tank levels INTEGRATE over the 288-step EPS, so storage draws down.

The solve is DEMAND-DRIVEN (DDA), matching salhab_tunable's fig1c, so infeasibility
shows as negative pressure rather than being clipped — the panel shows the
SPAN of the passive field.
Nodes with placeholder coordinates are excluded from the extent, the pipes and the
source markers so bad coordinates cannot collapse a panel. The pressure column is
restricted to real "J-*" junctions: assembly-flange pseudo-nodes are not service
points, and one stamped at a fictitious elevation would stretch the colour scale.
The demand column keeps every demand-carrying node, since that is what the
generator actually produces.

Run:  python figures/fig1/make_fig1a.py
"""
from __future__ import annotations

import sys
import time
import warnings
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import netprep
from figures import common as C

HERE = Path(__file__).resolve().parent
from scripts.common import NETWORKS as _NETWORKS  # noqa: E402
NETWORKS = sorted(_NETWORKS)
DT_SECONDS, DURATION_H, SEED = 300.0, 24.0, 0
LBL, TTL = 13, 15


def load_case(name):
    """Array network + demand series + (n_nodes, T) bare-skeleton pressure field."""
    import wntr

    import dataclasses


    # The load the SHIPPED model carries ([OPTIONS] DEMAND MULTIPLIER, 1.0 on
    # morganfield), applied to the demand column AND the EPANET solve below.
    mult = float(wntr.network.WaterNetworkModel(
        str(ROOT / "data" / "networks" / name / f"{name}.inp")
    ).options.hydraulic.demand_multiplier or 1.0)

    net = netprep.reallocate_demand_by_length(netprep.load(name))
    net = dataclasses.replace(net, demand_multiplier=float(mult))
    # CAPACITY-CLASS categories: the shipped demand is
    # built from data/fireflow/classes_<net>.json (theoretical fire-flow
    # capacity bins), overriding the Dirichlet draw exactly as
    # build_network_demand.py --category-map-dir does (flanges -> residential).
    cats = netprep.assign_categories(net, seed=SEED)
    _clsf = ROOT / "data" / "fireflow" / f"classes_{name}.json"
    if _clsf.exists():
        import json as _json
        _cmap = _json.loads(_clsf.read_text(encoding="utf-8"))
        cats = {k: _cmap.get(k, "residential") for k in cats}
    ds = netprep.generate_demand(net, dt_seconds=DT_SECONDS, duration_hours=DURATION_H,
                                 categories=cats,
                                 seed=SEED)
    inp = ROOT / "data" / "inp" / f"{name}_bare.inp"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(inp))
        # TANKS START FULL: the env and the shipped .inp start tanks at max_level,
        # and this panel must not disagree. The bare model's tank levels sit
        # 3.05 / 6.10 / 7.62 m below their maxima, so without this the pressure
        # column shows a day that starts part-drained from a state nothing in this
        # package chose.
        for _t in wn.tank_name_list:
            _tank = wn.get_node(_t)
            _tank.init_level = float(_tank.max_level)
        wn.options.hydraulic.demand_multiplier = float(mult)
        # Pin the EPANET scratch prefix. Without one WNTR writes `temp.inp/.bin/.rpt`
        # into the CWD, so two of these running at once -- or one running beside
        # another solve -- clobber each other's hydraulics file. That surfaces as
        # EPANET error 307 ("cannot read hydraulics file") or 106 ("no results saved
        # to report on"), which look like solver failures rather than the file race
        # they are.
        _pre = os.path.join(tempfile.gettempdir(), f"fig1a_{name}_{os.getpid()}")
        res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=_pre)
    P = res.node["pressure"]
    T = int(round(DURATION_H * 3600.0 / DT_SECONDS))
    # Map EPANET junction pressures onto the array node order; sources -> NaN.
    # REAL "J-*" junctions only: assembly-flange pseudo-nodes are not service
    # points, and one stamped at a fictitious elevation reports fictitious gauge
    # pressure that stretches the colour scale and washes out the panel.
    field = np.full((net.n_nodes, T), np.nan)
    cols = set(P.columns)
    for i, nid in enumerate(net.node_ids):
        if nid in cols and not net.source_mask[i] and str(nid).startswith("J-"):
            field[i] = P[nid].values[:T]
    return net, ds, field, set(wn.tank_name_list)


def draw_topology(ax, net, town, pnm_retry, tank_ids=()):
    Cxy = np.asarray(net.coordinates, dtype=float)
    valid = C.valid_mask(Cxy)
    W = C.to_web_mercator(Cxy)
    ext = C.square_extent(W[valid, 0], W[valid, 1])

    src = C.draw_satellite_basemap(ax, ext, alpha=0.32, desat=0.35)
    if src is None:
        pnm_retry.append((ax, ext))

    en = np.asarray(net.edge_nodes)
    edge_ok = valid[en[:, 0]] & valid[en[:, 1]]
    n = net.n_nodes
    lw = 0.7 if n < 400 else (0.45 if n < 1500 else 0.25)
    ax.add_collection(LineCollection(W[en[edge_ok]], colors=C.PIPE_COLOR, linewidths=lw,
                                     zorder=2))

    # A RESERVOIR is a solid square; a TANK is a capsule (see figures.common).
    # Keeping them distinct here matches the cycle
    # animation, so the same object never draws two different ways.
    tank_ids = set(tank_ids or ())
    src_mask = np.asarray(net.source_mask) & valid
    is_tank = np.array([str(nid) in tank_ids for nid in net.node_ids]) & src_mask
    is_res = src_mask & ~is_tank
    ax.scatter(W[is_res, 0], W[is_res, 1], marker="s", s=18, c=C.SOURCE_COLOR,
               edgecolors="black", linewidths=0.3, zorder=4)
    if is_tank.any():
        ax.scatter(W[is_tank, 0], W[is_tank, 1], marker=C.capsule_marker(), s=90,
                   c=C.SOURCE_COLOR, edgecolors="black", linewidths=0.3, zorder=4)

    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3])
    ax.set_aspect("equal"); ax.axis("off")
    C.add_scale_bar(ax, C.mercator_m_per_unit((ext[1] + ext[3]) / 2.0))
    ax.text(0.5, 1.055, town, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=TTL)
    ax.text(0.5, 1.006,
            f"{int((~np.asarray(net.source_mask)).sum())} junctions, {net.n_edges} pipes",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="0.30")


def draw_demand(ax, ds):
    demand = np.asarray(ds.demand) * 1000.0          # m3/s -> L/s
    cats = list(ds.categories)
    T = demand.shape[1]
    t = np.arange(T) * ds.dt_seconds / 3600.0
    rng = np.random.default_rng(0)
    idx = np.arange(demand.shape[0])
    if idx.size > 350:
        idx = rng.choice(idx, 350, replace=False)
    for i in idx:
        ax.plot(t, demand[i], color=C.CAT_COLOR.get(str(cats[i]).lower(), "0.5"),
                lw=0.3, alpha=0.3)
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 8, 16, 24])
    ax.set_yscale("log")
    ax.set_xlabel("hour", fontsize=LBL)
    ax.set_ylabel("node demand [L/s]", fontsize=LBL)
    present = [c for c in C.CAT_COLOR if any(str(x).lower() == c for x in cats)]
    if present:
        leg = ax.legend(handles=[Line2D([], [], color=C.CAT_COLOR[c], lw=2.4, label=c)
                                 for c in present],
                        fontsize=8, frameon=True, loc="lower right", handlelength=1.3,
                        framealpha=0.9, edgecolor="0.5", borderpad=0.4)
        for lt in leg.get_texts():
            lt.set_usetex(False)
            lt.set_fontfamily("sans-serif")


def draw_pressure(ax, field, fig):
    """Pressure heatmap with its OWN floor-anchored scale and its own colorbar.

    figS1's logic: each panel carries `fig.colorbar(im, ax=ax, fraction=0.05,
    pad=0.03)` beside it, so the bar that explains a panel sits next to that panel.
    The norm is therefore per-panel too — a shared scale only makes sense with a
    single shared bar, and networks can span very different ranges, so
    per-panel scaling is what makes each one's structure legible. Colours are NOT
    comparable across rows; read each bar.
    """
    H = field[np.isfinite(field).all(axis=1)]
    H = H[np.argsort(H.mean(axis=1))]                # nodes sorted by mean pressure
    T = field.shape[1]
    im = ax.imshow(H, aspect="auto", origin="lower", cmap=C.squeezed_cmap(),
                   rasterized=True, norm=C.floor_anchored_norm(H),
                   extent=[0, T * DT_SECONDS / 3600.0, 0, H.shape[0]])
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 8, 16, 24])
    ax.set_xlabel("hour", fontsize=LBL)
    ax.set_ylabel("node (sorted by mean pressure)", fontsize=LBL)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("gauge pressure [m], DDA", fontsize=10)
    return im


def main():
    C.use_latex()
    plt.rcParams.update({
        "axes.linewidth": 1.0,
        "xtick.labelsize": 11, "ytick.labelsize": 11,
        "xtick.major.size": 5.5, "ytick.major.size": 5.5,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    })

    cases = []
    for name in NETWORKS:
        print(f"  {name}: solving ...")
        cases.append((name,) + load_case(name))

    nrows = len(cases)
    fig, axes = plt.subplots(nrows, 3, figsize=(15.5, 4.73 * nrows + 0.01),
                             squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.15]))
    retry = []
    for r, (name, net, ds, field, tanks) in enumerate(cases):
        town = netprep.NETWORKS[name]["town"]
        draw_topology(axes[r, 0], net, town, retry, tanks)
        draw_demand(axes[r, 1], ds)
        draw_pressure(axes[r, 2], field, fig)
        print(f"  {name}: drawn ({net.n_nodes} nodes, {net.n_edges} edges)")

    # tile fetches are flaky (intermittent egress timeouts): retry in rounds so a
    # transient outage cannot leave a grey panel a later minute would have served
    for round_ in range(1, 4):
        if not retry:
            break
        print(f"  basemap retry round {round_} for {len(retry)} panel(s) (waiting 20 s)")
        time.sleep(20)
        retry = [(ax, ext) for ax, ext in retry
                 if C.draw_satellite_basemap(ax, ext, alpha=0.32, desat=0.35) is None]
    if retry:
        print(f"  WARNING: {len(retry)} panel(s) have no satellite basemap; grey rendered")

    fig.tight_layout()

    HERE.mkdir(parents=True, exist_ok=True)
    for ext_ in ("png", "pdf"):
        out = HERE / f"fig1a.{ext_}"
        fig.savefig(out, dpi=400, bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
