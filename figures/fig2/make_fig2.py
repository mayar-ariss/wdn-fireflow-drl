"""The shipped design under one scenario's fire: the injection path of the panel cache.

``figures/fig_panel/compute_panel_data.py`` imports ``fire_series``, ``simulate``,
``delivered_series``, ``STEPS``, ``DT_SECONDS``, ``FLOOR_M`` and ``CAP_M`` from
here. This file holds no drawing code; the corpus figure's hydraulics row
(``figures/fig3/make_fig3.py``) draws these results.

Basis — each of these must hold, and each is easy to get wrong:

  * the SHIPPED ``data/networks/<net>/<net>.inp`` (zoned design, actuators at
    their fixed design setpoints, tanks starting full, ``DEMAND MULTIPLIER``
    baked in) — i.e. the do-nothing response, no agent;
  * PDA with the objective read from the network's own ``configs/env.yaml``
    (required = the band floor, minimum 0.1 m, exponent 0.5), matching the
    training env -- never a constant in this file, which would drift from it;
  * fire injected at the SCENARIO's absolute L/s: the injection pattern is
    divided by the model's demand multiplier so EPANET's
    ``base x pattern x multiplier`` arithmetic cannot scale it;
  * delivered fire uses the same proportional attribution as the training env
    (EPANET has no demand priority: if a junction receives x % of its total
    request under PDA, x % of its fire is served), capped at the request per
    junction.
"""
from __future__ import annotations

# --- repo-root bootstrap -------------------------------------------------
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
# -------------------------------------------------------------------------

import os
import tempfile
import warnings

import numpy as np

from scripts.common import NETWORKS  # noqa: F401  (pin guards on import)

warnings.filterwarnings("ignore")

ROOT = _REPO_ROOT
DT_SECONDS = 300
STEPS = 288
def _contract(nets):
    """The band and PDA law from the LIVE env config, never a constant here.

    A hard-coded copy drifts from the contract and then draws the wrong floor and
    PDA law. env.yaml is what the training env scores against, so it is the only
    honest source.
    """
    import yaml
    seen = {}
    for n in nets:
        e = yaml.safe_load((ROOT / "data/networks" / n / "configs/env.yaml").read_text())
        seen[n] = (float(e["service_pressure_min_m"]), float(e["service_pressure_max_m"]),
                   float(e.get("pda_required_pressure", e["service_pressure_min_m"])))
    vals = set(seen.values())
    if len(vals) != 1:
        raise SystemExit(f"networks disagree on the contract, refusing to draw one: {seen}")
    floor, cap, req = vals.pop()
    return floor, cap, dict(required=req, minimum=0.1, exponent=0.5)


FLOOR_M, CAP_M, PDA = _contract(NETWORKS)


def fire_series(scn: dict) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    """Per-junction requested L/s over the day, its total, and the ignition id."""
    b = scn["fire"]["bursts"][0]
    per_step = b.get("per_step_requested_lps") or {}
    req: dict[str, np.ndarray] = {}
    for s, byj in per_step.items():
        t = int(s)
        if not (0 <= t < STEPS):
            continue
        for jid, lps in byj.items():
            req.setdefault(str(jid), np.zeros(STEPS))[t] = float(lps)
    meta = (scn["fire"].get("metadata") or {}).get("events") or [{}]
    ignition = str(meta[0].get("ignition_junction", ""))
    total = np.sum(list(req.values()), axis=0) if req else np.zeros(STEPS)
    return req, total, ignition


def simulate(net: str, req: dict[str, np.ndarray]):
    """Shipped model + scenario fire, PDA, one 24 h EPS. Returns (wn, results, mult)."""
    import wntr

    wn = wntr.network.WaterNetworkModel(str(ROOT / "data" / "networks" / net / f"{net}.inp"))
    mult = float(wn.options.hydraulic.demand_multiplier or 1.0)
    wn.options.time.duration = STEPS * DT_SECONDS
    wn.options.time.hydraulic_timestep = DT_SECONDS
    wn.options.time.report_timestep = DT_SECONDS
    wn.options.time.pattern_timestep = DT_SECONDS
    wn.options.hydraulic.demand_model = "PDA"
    wn.options.hydraulic.required_pressure = PDA["required"]
    wn.options.hydraulic.minimum_pressure = PDA["minimum"]
    wn.options.hydraulic.pressure_exponent = PDA["exponent"]

    # Fire as an extra demand category with its own step pattern. EPANET
    # computes base x pattern x multiplier, so the pattern carries
    # requested/multiplier and the category base is 1 L/s: the product is the
    # scenario's ABSOLUTE flow, immune to the multiplier.
    base_m3s = 1e-3
    for jid, series in req.items():
        if jid not in wn.junction_name_list:
            continue
        pat = f"FIRE_{jid}"
        wn.add_pattern(pat, (series / 1000.0 / base_m3s / mult).tolist())
        wn.get_node(jid).add_demand(base=base_m3s, pattern_name=pat, category="FIRE")

    prefix = os.path.join(tempfile.gettempdir(), f"fig2_{net}_{os.getpid()}")
    res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=prefix)
    return wn, res, mult


def delivered_series(wn, res, req: dict[str, np.ndarray], mult: float) -> np.ndarray:
    """Proportional attribution, the training env's rule, per junction per step."""
    dem = res.node["demand"]           # SI m3/s, actual delivered under PDA
    out = np.zeros(STEPS)
    for jid, fire_lps in req.items():
        if jid not in dem.columns:
            continue
        j = wn.get_node(jid)
        base = np.zeros(STEPS)
        for d in j.demand_timeseries_list:
            if getattr(d, "category", None) == "FIRE":
                continue
            pat = (np.asarray(wn.get_pattern(d.pattern_name).multipliers, dtype=float)
                   if d.pattern_name else np.ones(1))
            reps = int(np.ceil(STEPS / len(pat)))
            base += float(d.base_value) * np.tile(pat, reps)[:STEPS]
        base_lps = base * mult * 1000.0                     # EPANET's actual base ask
        actual_lps = np.asarray(dem[jid].values, dtype=float)[:STEPS] * 1000.0
        total_req = base_lps + fire_lps
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(total_req > 1e-9, fire_lps / total_req, 0.0)
        out += np.minimum(np.maximum(actual_lps, 0.0) * frac, fire_lps)
    return out
