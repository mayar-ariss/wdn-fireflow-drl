"""Synthetic per-node diurnal demand generation for 24 h EPS at sub-hourly resolution.

The benchmark ``.inp`` applies a single shared hourly pattern to every node. That is
the least realistic part of the setup: real WDN demand is per-node, sub-hourly,
stochastic, right-skewed, autocorrelated and spatially diverse. This module produces
a faithful replacement — a ``(n_nodes, n_steps)`` demand series — grounded in the
stochastic-demand literature.

Model (top-down, cyclostationary NORTA — a pragmatic 5-min simplification of
Kossieris, Tsoukalas, Makropoulos & Savic 2019, *Water* 11(5):885):

    Q_i(t) = Qbar_i * P_i(t) * M_i(t)

    * ``Qbar_i``  — node i base (mean) demand x global multiplier (preserves the
      benchmark's operating level).
    * ``P_i(t)``  — deterministic diurnal shape, daily mean 1, built from skewed
      Gaussians (Elkayam 2025, asymmetric morning/evening peaks) and **phase-shifted
      per node** so peaks do not perfectly coincide.
    * ``M_i(t)``  — stochastic multiplier, ``E[M]=1`` (so the daily mean is preserved),
      log-normal (non-negative, right-skewed) with node-specific coefficient of
      variation following the aggregation scaling law ``CV_i ∝ Qbar_i^(-p)`` (big nodes
      smoother), driven by an **AR(1)** Gaussian (short-memory persistence) that is
      optionally **spatially correlated** across nodes.

Because Jilin junctions are large aggregated demands (tens of L/s = many users), the
continuous regime applies (Sadr et al.: demand is continuous above ~114 homes), so we
omit the zero-inflation/intermittency that only matters at the single-house scale.

See ``../salhab_tunable/docs/audit/faithfulness-audit.md`` and the research note in
``../salhab_tunable/scripts/generate_demand.py`` for citations and parameter provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import erf

from .network import Network


# ---------------------------------------------------------------------------
# Diurnal base shapes (continuous, sampled directly at the target resolution)
# ---------------------------------------------------------------------------

def _skewed_gaussian(t, amp, mu, sigma, alpha):
    """A single skewed-Gaussian peak (Elkayam 2025, Eq. 1)."""
    z = (t - mu) / sigma
    return amp * np.exp(-0.5 * z**2) * (1.0 + erf(alpha * z / np.sqrt(2.0)))


# Category profiles: list of (amp, mu_hours, sigma_hours, skew) peaks + a flat base.
# The class-differentiated diurnal SHAPES follow the SIMDEUM end-use lineage — sharp
# twin-peak residential (Blokker, Vreeburg & van Dijk 2010, J. Water Resour. Plan.
# Manage. 136(1):19-26) and the broader, flatter non-residential profiles (Blokker,
# Pieterse-Quirijns, Vreeburg & van Dijk 2011, "Simulating nonresidential water
# demand with a stochastic end-use model"). Sampled here directly at the EPS step.
_CATEGORY_PEAKS = {
    # Residential: sharp asymmetric morning peak (~07:30), midday shoulder, broader
    # evening peak (~19:00). Tuned to peak/mean ~2.2 (5-min), night trough ~0.44.
    "residential": (0.30, [(0.85, 7.5, 1.6, 1.6), (0.65, 19.0, 2.6, 0.4), (0.30, 13.0, 2.0, 0.0)]),
    # Commercial: single broad, near-symmetric daytime plateau (~12:30).
    "commercial": (0.20, [(1.00, 12.5, 3.5, 0.0)]),
    # Industrial: near-flat with small shift-change bumps; low diurnal variability.
    "industrial": (0.85, [(0.15, 8.0, 1.5, 0.0), (0.15, 16.0, 1.5, 0.0)]),
}

# Mean municipal demand-category mix (fraction of demand NODES). Residential-dominant,
# consistent with USGS public-supply use (≈58% domestic vs ≈29% non-residential
# commercial/industrial/institutional; renormalised over the three modelled classes
# ≈ 65-70% residential / 30-35% CII). This is the MEAN of the prior, not a per-network
# value (see DEFAULT_CATEGORY_CONCENTRATION).
DEFAULT_CATEGORY_FRACTIONS = {"residential": 0.70, "commercial": 0.20, "industrial": 0.10}

# Per-network spread: each network draws its OWN category fractions from a Dirichlet
# centred on DEFAULT_CATEGORY_FRACTIONS with this concentration, seeded by (network,
# seed). This gives the corpus DISTINCT residential-dominant diurnal shapes
# (commercial-heavier networks peak midday, residential-heavier ones twin-peak) rather
# than one identical aggregate shape — while the DISTRIBUTION (mean + concentration)
# stays the frozen, declared prior, never tuned per network. The invariance ensemble
# varies the seed, so results are reported as invariant over draws from this prior
# (see ../salhab_tunable/docs/demand_category_protocol.md). At κ=12 residential stays the plurality in
# every bundled network and the pairwise diurnal-shape correlation drops to ≈0.84.
DEFAULT_CATEGORY_CONCENTRATION = 12.0

_CATEGORY_ORDER = ("residential", "commercial", "industrial")


def _name_rng(name: str, seed: int, salt: int = 0):
    """A reproducible RNG keyed by (network name, seed, salt) — stable across processes
    (uses a content hash, not Python's salted ``hash``)."""
    import zlib
    return np.random.default_rng(
        np.random.SeedSequence([zlib.crc32(name.encode()), int(seed), int(salt)]))


#: Hard floor on the residential share, applied to EVERY network. The Dirichlet
#: draw below still gives each network its own mix, but
#: residential can never fall below this; commercial and industrial share whatever
#: is left, in the proportion the draw gave them.
#:
#: NOTE this changes the diurnal SHAPE mix only. Category never sets magnitude --
#: ``generate_demand`` takes its level from ``net.base_demand * net.demand_multiplier``
#: and ``preserve_daily_mean`` rescales each node's series back to exactly its base
#: demand. Raising the residential share makes the corpus more twin-peaked; it does
#: not change how much water anyone uses.
RESIDENTIAL_FLOOR = 0.80


def network_fractions(net_name: str, *, seed: int = 0, mean: dict[str, float] | None = None,
                      concentration: float = DEFAULT_CATEGORY_CONCENTRATION,
                      residential_floor: float = RESIDENTIAL_FLOOR) -> dict[str, float]:
    """This network's category fractions: a Dirichlet draw centred on ``mean`` (default
    ``DEFAULT_CATEGORY_FRACTIONS``) with the given ``concentration``, seeded by
    ``(net_name, seed)`` so each network gets a distinct, reproducible residential-
    dominant mix and the corpus shows diverse diurnal shapes.

    ``residential_floor`` (default :data:`RESIDENTIAL_FLOOR` = 0.80) is then applied:
    if the draw puts residential below the floor it is raised to it, and the remaining
    categories are rescaled to fill ``1 - floor`` while KEEPING THEIR RELATIVE
    PROPORTIONS from the draw. A draw already above the floor is left untouched, so
    networks that are naturally more residential stay that way (morganfield draws
    0.8494 and is unaffected). Pass ``residential_floor=0.0`` to reproduce the
    upstream draw without a floor.
    """
    mean = dict(mean if mean is not None else DEFAULT_CATEGORY_FRACTIONS)
    cats = ([c for c in _CATEGORY_ORDER if c in mean]
            + [c for c in mean if c not in _CATEGORY_ORDER])
    total = float(sum(mean.values())) or 1.0
    alpha = float(concentration) * np.array([mean[c] for c in cats]) / total
    f = _name_rng(net_name, seed, salt=0).dirichlet(alpha)
    out = {c: float(f[i]) for i, c in enumerate(cats)}

    floor = float(residential_floor)
    if floor > 0.0 and "residential" in out and out["residential"] < floor:
        others = [c for c in cats if c != "residential"]
        rest = float(sum(out[c] for c in others))
        room = 1.0 - floor
        out["residential"] = floor
        if rest > 0.0:
            for c in others:
                out[c] = out[c] / rest * room
        elif others:                      # degenerate draw: split the remainder evenly
            for c in others:
                out[c] = room / len(others)
    return out


def assign_categories(net: Network, fractions: dict[str, float] | None = None, *,
                      seed: int = 0,
                      concentration: float = DEFAULT_CATEGORY_CONCENTRATION,
                      residential_floor: float = RESIDENTIAL_FLOOR) -> dict[str, str]:
    """Seeded ``{node_id: category}`` assignment over a network's demand nodes.

    With ``fractions=None`` (the default) each network draws its OWN residential-
    dominant fraction vector via :func:`network_fractions` (so the corpus has diverse
    diurnal shapes); pass an explicit ``fractions`` dict to override the draw.

    The assignment itself is a uniform-random STRATIFIED draw: the demand nodes are
    partitioned into exact integer counts matching the fractions (largest-remainder
    rounding) then shuffled, so the realised sector split hits the proportions
    independently of node size or location. The map is a pure, reproducible function of
    ``(network, seed)`` — regenerable byte-for-byte, with no per-node free parameters to
    tune. Size-blind by design: aggregated WDN junctions mix many customer types, so
    category is not inferable from demand magnitude. Feed straight into
    ``generate_demand(categories=...)``.

    ``residential_floor`` (default :data:`RESIDENTIAL_FLOOR` = 0.80) is a DELIBERATE
    DEPARTURE from ``salhab_tunable``, which has no such floor. Pass
    ``residential_floor=0.0`` to reproduce upstream exactly — that is what the
    bit-for-bit parity test does, so the port stays verifiable while the shipped
    corpus uses the floor.
    """
    if fractions is None:
        fractions = network_fractions(net.name, seed=seed, concentration=concentration,
                                      residential_floor=residential_floor)
    fractions = dict(fractions)
    for c in fractions:
        if c not in _CATEGORY_PEAKS:
            raise KeyError(f"unknown demand category {c!r}; have {sorted(_CATEGORY_PEAKS)}")
    cats = list(fractions)

    demand_idx = np.where(net.base_demand > 0)[0]
    node_ids = [net.node_ids[i] for i in demand_idx]
    n = len(node_ids)

    # Largest-remainder (Hamilton) apportionment -> exact integer counts summing to n.
    total = float(sum(fractions.values())) or 1.0
    quota = {c: n * fractions[c] / total for c in cats}
    counts = {c: int(np.floor(quota[c])) for c in cats}
    for c in sorted(cats, key=lambda c: quota[c] - counts[c], reverse=True)[: n - sum(counts.values())]:
        counts[c] += 1

    labels = [c for c in cats for _ in range(counts[c])]
    _name_rng(net.name, seed, salt=7).shuffle(labels)   # independent sub-stream from the draw
    return dict(zip(node_ids, labels))


def diurnal_shape(category: str, t_hours: np.ndarray) -> np.ndarray:
    """Continuous diurnal multiplier for ``category`` at times ``t_hours`` (mod 24).

    Normalised so the 24 h mean equals 1 (an EPANET-style pattern multiplier).
    """
    if category not in _CATEGORY_PEAKS:
        raise KeyError(f"unknown demand category {category!r}; have {sorted(_CATEGORY_PEAKS)}")
    base, peaks = _CATEGORY_PEAKS[category]
    t = np.mod(t_hours, 24.0)
    shape = np.full_like(t, float(base))
    for amp, mu, sigma, alpha in peaks:
        # Add the peak and its wrapped copies so a phase shift near midnight is smooth.
        for offset in (-24.0, 0.0, 24.0):
            shape += _skewed_gaussian(t, amp, mu + offset, sigma, alpha)
    return shape / shape.mean()


# ---------------------------------------------------------------------------
# Demand series container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemandSeries:
    """A per-node demand time series for one diurnal cycle (one realization)."""

    node_ids: tuple[str, ...]          # length n
    demand: np.ndarray                 # (n, S) m^3/s  (absolute nodal withdrawals)
    multiplier: np.ndarray             # (n, S) dimensionless (P_i * M_i, daily mean ~1)
    shape: np.ndarray                  # (n, S) deterministic diurnal pattern P_i (daily mean 1)
    noise: np.ndarray                  # (n, S) stochastic multiplier M_i (E[M]=1; CV scaling law)
    dt_seconds: float
    seed: int
    categories: tuple[str, ...] = field(default=())

    @property
    def n_nodes(self) -> int:
        return self.demand.shape[0]

    @property
    def n_steps(self) -> int:
        return self.demand.shape[1]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def _spatial_chol(net: Network, node_idx, corr_length, jitter=1e-8):
    """Cholesky factor of an exponential spatial correlation matrix from coordinates.

    Returns ``None`` (=> independent nodes) if ``corr_length`` is falsy or no
    coordinates are available.
    """
    if not corr_length:
        return None
    coords = getattr(net, "coordinates", None)
    if coords is None:
        return None
    pts = np.asarray([coords[i] for i in node_idx], dtype=float)
    if not np.all(np.isfinite(pts)):
        return None
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    corr = np.exp(-d / float(corr_length))
    corr[np.diag_indices_from(corr)] = 1.0 + jitter
    return np.linalg.cholesky(corr)


def generate_demand(
    net: Network,
    *,
    dt_seconds: float = 300.0,
    duration_hours: float = 24.0,
    cv_ref: float = 0.15,
    cv_exponent: float = 0.5,
    cv_max: float = 0.6,
    ar1_phi: float = 0.5,
    phase_jitter_minutes: float = 20.0,
    spatial_corr_length: float | None = None,  # in node-coordinate units; None => independent
    categories: dict[str, str] | str | None = "residential",
    preserve_daily_mean: bool = True,
    seed: int = 0,
) -> DemandSeries:
    """Generate one faithful per-node diurnal demand realization for ``net``.

    Parameters
    ----------
    dt_seconds, duration_hours
        Time step (default 300 s = 5 min) and horizon (default 24 h) -> 288 steps.
    cv_ref, cv_exponent, cv_max
        Per-node noise coefficient of variation ``CV_i = clip(cv_ref *
        (Qbar_i / median Qbar)^(-cv_exponent), 0, cv_max)``. ``cv_exponent = 0.5`` is
        the independent-user aggregation law (CV ∝ 1/sqrt(mean demand)); use ~0.3 for
        synchronized-peak regimes.
    ar1_phi
        Lag-1 autocorrelation of the Gaussian noise driver (AR(1)); ~0.5 at 5 min.
    phase_jitter_minutes
        Std-dev of the per-node peak-timing shift (desynchronises nodal peaks).
    spatial_corr_length
        Correlation length L in ``rho(d) = exp(-d/L)`` for the noise (needs node
        coordinates); ``None`` => spatially independent noise.
    categories
        Either one category name for all nodes, or a ``{node_id: category}`` map.
    preserve_daily_mean
        If True, rescale each node's series so its realized daily mean exactly equals
        its base demand level (removes single-realization sampling drift).
    seed
        RNG seed (use ``seed = base + i`` for ensemble member ``i``).
    """
    rng = np.random.default_rng(seed)

    # Demand nodes only (skip the reservoir / zero-demand nodes).
    demand_idx = np.where(net.base_demand > 0)[0]
    node_ids = tuple(net.node_ids[i] for i in demand_idx)
    n = len(demand_idx)
    qbar = net.base_demand[demand_idx] * net.demand_multiplier  # m^3/s, benchmark level

    S = int(round(duration_hours * 3600.0 / dt_seconds))
    t_hours = (np.arange(S) * dt_seconds) / 3600.0

    # Category assignment.
    if isinstance(categories, dict):
        cats = tuple(categories.get(nid, "residential") for nid in node_ids)
    else:
        cats = tuple([categories or "residential"] * n)

    # Deterministic per-node diurnal shape P_i(t), phase-shifted.
    sigma_phase_h = phase_jitter_minutes / 60.0
    phase = rng.normal(0.0, sigma_phase_h, size=n)
    P = np.stack([diurnal_shape(cats[i], t_hours - phase[i]) for i in range(n)], axis=0)

    # Per-node noise CV from the aggregation scaling law.
    q_med = np.median(qbar)
    cv = np.clip(cv_ref * (qbar / q_med) ** (-cv_exponent), 0.0, cv_max)
    sigma_ln = np.sqrt(np.log1p(cv**2))          # log-normal sigma for E[M]=1
    mu_ln = -0.5 * sigma_ln**2

    # AR(1) standard-normal field Z (n, S), optionally spatially correlated.
    chol = _spatial_chol(net, demand_idx, spatial_corr_length)

    def draw_innov():
        z = rng.standard_normal(n)
        return chol @ z if chol is not None else z

    Z = np.empty((n, S))
    Z[:, 0] = draw_innov()                       # stationary start: Var=1, spatial corr Σ
    a = np.sqrt(1.0 - ar1_phi**2)
    for s in range(1, S):
        Z[:, s] = ar1_phi * Z[:, s - 1] + a * draw_innov()

    # Log-normal multiplicative noise, E[M]=1, CV=cv_i  (NORTA map for a lognormal marginal).
    M = np.exp(mu_ln[:, None] + sigma_ln[:, None] * Z)

    multiplier = P * M
    if preserve_daily_mean:
        multiplier = multiplier / multiplier.mean(axis=1, keepdims=True)

    demand = qbar[:, None] * multiplier

    return DemandSeries(
        node_ids=node_ids,
        demand=demand,
        multiplier=multiplier,
        shape=P,
        noise=M,
        dt_seconds=float(dt_seconds),
        seed=int(seed),
        categories=cats,
    )


# Name of the unit fallback pattern written when the source model's legacy
# patterns are dropped; see ``write_epanet(drop_unused_patterns=True)``.
_DEFAULT_PATTERN_NAME = "d_default"


def write_epanet(ds: DemandSeries, source_inp, out_inp, *, passive: bool = True,
                 write_base: bool = False, drop_unused_patterns: bool = False,
                 keep_tanks: bool = False) -> str:
    """Write an EPANET ``.inp`` driving a sub-hourly EPS from a :class:`DemandSeries`.

    Each demand junction gets its own pattern (``ds.multiplier``, daily mean 1) at
    ``ds.dt_seconds``, so EPANET reproduces ``ds.demand`` as
    ``base x multiplier x global mult``.

    ``write_base`` (an extension in this repo -- NOT in the salhab_tunable original)
    also writes the per-junction BASE demand from ``ds``. The upstream default
    (``False``) assumes the source ``.inp``'s base demands already equal the ones the
    series was generated from; that assumption BREAKS whenever the demand was
    reallocated (``network.reallocate_demand_by_length``), because the ``.inp`` still
    concentrates the system demand on its original delivery junctions while ``ds``
    spreads it over every junction. With reallocation on, leaving this False makes the
    written model wrong at every node. Junctions absent from ``ds.node_ids`` are
    asserted to carry no demand and then explicitly zeroed, so the written total
    equals ``ds``'s total.

    ``drop_unused_patterns`` removes any pattern no junction references after the
    rewrite (the source models' legacy diurnal / energy patterns). Downstream code
    that reads ``wn.pattern_name_list[0]`` to infer the pattern length needs this,
    otherwise it picks a stale 24-point hourly pattern instead of the 288-point
    5-minute one.

    With ``passive=True`` (default) the model is first reduced to the framework's
    actuator-free initial state (:func:`netprep.network.passive_model`: no pumps /
    valves / controls) -- this is the "cleaned" network. ``passive=False`` keeps the
    source model's pre-existing actuators.

    ``keep_tanks`` controls what happens to STORAGE. The upstream salhab_tunable
    convention (``False``) freezes every tank into a fixed-head reservoir at its
    initial water surface, because that repo's study is a static snapshot and says
    so explicitly: "tank level dynamics are out of scope until the temporal phase".
    This repo IS the temporal phase -- a 288-step EPS with multi-hour events --
    so freezing storage is wrong here: it makes tanks infinite sources that never
    draw down, which flatters any network whose tanks sit above its reservoirs.
    Pass ``True`` to keep tanks as tanks. salhab_data's own reconciled models keep
    theirs (ky1 2, ky6 3, ky8 5, ky10 13), so this also matches the production
    contract. Note that tanks then seed the reachability prune alongside
    reservoirs, so tank-fed zones are not pruned away.
    """
    import wntr

    from .network import passive_model

    wn = wntr.network.WaterNetworkModel(str(source_inp))
    if passive:
        wn = passive_model(wn, keep_tanks=keep_tanks)
    dt = int(round(ds.dt_seconds))
    wn.options.time.pattern_timestep = dt
    wn.options.time.hydraulic_timestep = dt
    wn.options.time.report_timestep = dt
    wn.options.time.duration = int(round(ds.n_steps * dt))

    # Nodes pruned by the passive reduction (pump-dependent zones) have no place
    # in the written model; passive_model already accounted for them loudly.
    present = set(wn.node_name_list)
    written = set()
    for i, nid in enumerate(ds.node_ids):
        if nid not in present:
            continue
        pat = f"d_{nid}"
        wn.add_pattern(pat, list(ds.multiplier[i]))
        node = wn.get_node(nid)
        if write_base:
            # preserve_daily_mean=True makes multiplier.mean(axis=1) == 1 exactly,
            # so the daily mean of the series IS the base demand qbar_i.
            node.demand_timeseries_list[0].base_value = float(np.mean(ds.demand[i]))
        node.demand_timeseries_list[0].pattern_name = pat
        written.add(nid)

    if write_base:
        # Every junction the series does not cover must carry no demand; otherwise
        # the written model would deliver more than ds specifies.
        for jid in wn.junction_name_list:
            if jid in written:
                continue
            for ts in wn.get_node(jid).demand_timeseries_list:
                if abs(float(ts.base_value or 0.0)) > 1e-12:
                    raise ValueError(
                        f"junction {jid!r} carries base demand {ts.base_value} but is "
                        f"absent from the DemandSeries; refusing to silently drop it"
                    )
                ts.base_value = 0.0

    if drop_unused_patterns:
        used = {ts.pattern_name
                for n in wn.junction_name_list
                for ts in wn.get_node(n).demand_timeseries_list
                if ts.pattern_name}
        # Junction demands are not the only pattern references in an .inp. The
        # [OPTIONS] default demand pattern and the [ENERGY] GLOBAL PATTERN are
        # written from the options object, and WNTR happily emits a name whose
        # pattern we just deleted -- EPANET then aborts with input error 200 on
        # the undefined pattern (verified: the KY models carry
        # "GLOBAL PATTERN ENRG1"). Clear both when they would dangle; the energy
        # pattern is meaningless here anyway, since the passive model has no pumps.
        if wn.options.hydraulic.pattern and wn.options.hydraulic.pattern not in used:
            wn.options.hydraulic.pattern = None
        energy_pat = getattr(wn.options.energy, "global_pattern", None)
        if energy_pat and energy_pat not in used:
            wn.options.energy.global_pattern = None
        # WNTR's pattern registry keeps usage entries for nodes that
        # passive_model already removed, so remove_pattern refuses on a pattern no LIVE
        # junction references. `used` above is computed from live junctions only,
        # so anything absent from it is genuinely unreferenced -- drop its
        # bookkeeping before deleting.
        for pname in [q for q in list(wn.pattern_name_list) if q not in used]:
            try:
                wn._pattern_reg.clear_usage(pname)
            except (AttributeError, KeyError):     # pragma: no cover - WNTR internals
                pass
            wn.remove_pattern(pname)
        # EPANET falls back to a pattern literally named "1" when [OPTIONS] PATTERN
        # is absent, so dropping the source model's legacy "1" without providing a
        # default makes the solver abort with input error 200 (verified). Give it an
        # explicit unit pattern instead. It is appended AFTER the per-node patterns,
        # so pattern_name_list[0] is still a full-length d_<node> pattern for
        # downstream code that infers the horizon from the first pattern.
        wn.add_pattern(_DEFAULT_PATTERN_NAME, [1.0])
        wn.options.hydraulic.pattern = _DEFAULT_PATTERN_NAME

    # WNTR SKIPS the [COORDINATES] section entirely whenever the model carries an
    # [OPTIONS] MAP filename (wntr/epanet/io.py: "if wn.options.graphics.map_filename
    # is None or force_coordinates is True"), assuming the coordinates live in that
    # external map file. A published model can carry a dangling absolute path to the
    # original modeller's map file, and writing it through unchanged silently produces
    # a cleaned model with NO node coordinates at all -- geometry lost, no error raised
    # anywhere. Drop the dangling reference and force the section.
    wn.options.graphics.map_filename = None
    wntr.network.io.write_inpfile(wn, str(out_inp), force_coordinates=True)
    # WNTR stamps the absolute output path on line 1; keep only the file name so a
    # tracked model carries no machine-specific folder name.
    out = Path(out_inp)
    raw = out.read_bytes()
    if raw.startswith(b"; Filename: "):
        out.write_bytes(b"; Filename: " + out.name.encode() + raw[raw.index(b"\n"):])

    return str(out_inp)
