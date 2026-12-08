"""Figure 1 panel (a): the shipped network, its demand, and its pressure field.

A 1-row x 3-column panel, one row per shipped network, in the visual language of
``../salhab_tunable``'s Figure 1:

  col 0  TOPOLOGY   pipes, pumps and valves in navy over a desaturated satellite
                    basemap (reproject EPSG:3089 -> Web Mercator; Esri -> Google
                    tiles), fixed-head sources as black squares, ground-distance
                    scale bar. Titled with the real town each system serves
                    (salhab_netmatch identification), size in the subtitle.
  col 1  DEMAND     per-node 5-min demand traces over 24 h (base x pattern x
                    multiplier, as baked into the shipped .inp), coloured by demand
                    category, log ordinate.
  col 2  PRESSURE   DDA gauge-pressure heatmap over REAL "J-*" junctions only,
                    nodes sorted by mean pressure, diverging RdBu anchored on the
                    service floor (``figures.common.P_MIN``), so white reads as
                    "at the floor" and the
                    red/blue poles as below/above it. Each row carries its OWN scale
                    and its OWN colorbar beside it, following figS1. Colours are not
                    comparable across rows.

The pressure field is the SHIPPED MODEL ``data/networks/<name>/<name>.inp`` solved
as written: pumps and PRVs at their design settings, tanks starting full as in the
environment. Tank levels INTEGRATE over the 288-step EPS, so storage draws down.

The model's own options make the solve DEMAND-DRIVEN (DDA), so infeasibility shows
as negative pressure rather than being clipped.
Nodes with placeholder coordinates are excluded from the extent, the pipes and the
source markers so bad coordinates cannot collapse a panel. The pressure column is
restricted to real "J-*" junctions: assembly-flange pseudo-nodes are not service
points, and one stamped at a fictitious elevation would stretch the colour scale.
The demand column keeps every demand-carrying node.

Run:  python figures/fig1/make_fig1a.py
"""
from __future__ import annotations

import json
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

from figures import common as C

HERE = Path(__file__).resolve().parent
from scripts.common import NETWORKS as _NETWORKS  # noqa: E402
NETWORKS = sorted(_NETWORKS)
TOWNS = {"morganfield": "Morganfield"}
DT_SECONDS, DURATION_H = 300.0, 24.0
LBL, TTL = 13, 15


def load_case(name):
    """Shipped model + its (n_demand_nodes, T) demand + categories + (n_J, T) pressure."""
    import wntr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(
            str(ROOT / "data" / "networks" / name / f"{name}.inp"))
    mult = float(wn.options.hydraulic.demand_multiplier or 1.0)
    T = int(round(DURATION_H * 3600.0 / DT_SECONDS))

    # DEMAND exactly as the model carries it: base x pattern x multiplier per step.
    t = np.arange(T) * DT_SECONDS
    rows, ids = [], []
    for j in wn.junction_name_list:
        d = np.array([wn.get_node(j).demand_timeseries_list.at(s, multiplier=mult)
                      for s in t])
        if d.any():
            rows.append(d)
            ids.append(j)
    # CAPACITY-CLASS categories (data/fireflow/classes_<net>.json, theoretical
    # fire-flow capacity bins); nodes absent from the map (flanges) are residential.
    clsf = ROOT / "data" / "fireflow" / f"classes_{name}.json"
    cmap = json.loads(clsf.read_text(encoding="utf-8")) if clsf.exists() else {}
    cats = [cmap.get(j, "residential") for j in ids]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Pin the EPANET scratch prefix. Without one WNTR writes `temp.inp/.bin/.rpt`
        # into the CWD, so two of these running at once -- or one running beside
        # another solve -- clobber each other's hydraulics file. That surfaces as
        # EPANET error 307 ("cannot read hydraulics file") or 106 ("no results saved
        # to report on"), which look like solver failures rather than the file race
        # they are.
        _pre = os.path.join(tempfile.gettempdir(), f"fig1a_{name}_{os.getpid()}")
        res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=_pre)
    # REAL "J-*" junctions only: assembly-flange pseudo-nodes are not service
    # points, and one stamped at a fictitious elevation reports fictitious gauge
    # pressure that stretches the colour scale and washes out the panel.
    J = [j for j in wn.junction_name_list if j.startswith("J-")]
    field = res.node["pressure"][J].values[:T].T
    return wn, np.asarray(rows), cats, field


def draw_topology(ax, wn, town, pnm_retry):
    nodes = wn.node_name_list
    idx = {nid: i for i, nid in enumerate(nodes)}
    Cxy = np.array([wn.get_node(nid).coordinates for nid in nodes], dtype=float)
    valid = C.valid_mask(Cxy)
    W = C.to_web_mercator(Cxy)
    ext = C.square_extent(W[valid, 0], W[valid, 1])

    src = C.draw_satellite_basemap(ax, ext, alpha=0.32, desat=0.35)
    if src is None:
        pnm_retry.append((ax, ext))

    en = np.array([(idx[lk.start_node_name], idx[lk.end_node_name])
                   for _, lk in wn.links()])
    edge_ok = valid[en[:, 0]] & valid[en[:, 1]]
    n = len(nodes)
    lw = 0.7 if n < 400 else (0.45 if n < 1500 else 0.25)
    ax.add_collection(LineCollection(W[en[edge_ok]], colors=C.PIPE_COLOR, linewidths=lw,
                                     zorder=2))

    # A RESERVOIR is a solid square; a TANK is a capsule (see figures.common).
    # Keeping them distinct here matches the cycle
    # animation, so the same object never draws two different ways.
    is_tank = np.array([nid in set(wn.tank_name_list) for nid in nodes]) & valid
    is_res = np.array([nid in set(wn.reservoir_name_list) for nid in nodes]) & valid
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
    n_j = sum(j.startswith("J-") for j in wn.junction_name_list)
    n_prv = sum(wn.get_link(v).valve_type == "PRV" for v in wn.valve_name_list)
    ax.text(0.5, 1.006,
            f"{n_j} junctions, {wn.num_pipes} pipes, {wn.num_pumps} pumps, {n_prv} PRVs",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="0.30")


def draw_demand(ax, demand, cats):
    demand = np.asarray(demand) * 1000.0             # m3/s -> L/s
    T = demand.shape[1]
    t = np.arange(T) * DT_SECONDS / 3600.0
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
    for r, (name, wn, demand, cats, field) in enumerate(cases):
        draw_topology(axes[r, 0], wn, TOWNS[name], retry)
        draw_demand(axes[r, 1], demand, cats)
        draw_pressure(axes[r, 2], field, fig)
        print(f"  {name}: drawn ({wn.num_nodes} nodes, {wn.num_links} links)")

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
