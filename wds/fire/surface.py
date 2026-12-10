"""Rothermel surface fire spread, ported from the US Forest Service Behave library.

The equations are Rothermel (1972) with Albini's (1976) computer-model forms,
as implemented in Behave (github.com/firelab/behave, public domain):
``SurfaceFuelbedIntermediates``, ``SurfaceFireReactionIntensity``,
``SurfaceFire`` and ``FireSize`` (surface fire, no crown fire, no special fuels).
Each step below names the Behave method it ports, so a reader can diff the two.
``tests/test_fire_chain.py`` checks this port against outputs of the compiled
Behave library (``scripts/validation/behave_reference/``).

Internally everything is in Behave's base units (ft, lb, Btu, min); the public
functions take and return SI. ``surface_rates`` runs many fuels, slopes and wind
directions at once: the fuel bed once per model and moisture, the rest on arrays.

Scope, all as in Behave's defaults: the wind limit is off (Andrews et al. 2013);
the wind adjustment factor is the unsheltered one (no canopy) unless given; the
fire shape is Anderson's (1983) length-to-width ratio, capped at 8.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from wds.fire.fuel_models import FuelModel, fuel_model

# Behave constants (SurfaceFuelbedIntermediates::initializeMembers)
_PARTICLE_DENSITY = 32.0        # lb/ft^3, Albini 1976 p. 91
_TOTAL_SILICA = 0.0555
_EFFECTIVE_SILICA = 0.01
_N = 5                          # FuelConstants::MaxParticles
_MAX_DEAD_CLASSES = 4
_MAX_LIVE_CLASSES = 5
_HEAT_LIVE_CLASSES = 3          # NUMBER_OF_LIVE_SIZE_CLASSES in setHeatOfCombustion

# unit conversions
FT_PER_M = 1.0 / 0.3048
FTMIN_PER_MS = 60.0 / 0.3048
FTMIN_PER_MPH = 88.0
KW_PER_M_PER_BTU_FT_S = 3.46414   # Btu/ft/s -> kW/m
KW_PER_M2_PER_BTU_FT2_MIN = 0.18924  # Btu/ft^2/min -> kW/m^2
M_S_PER_FT_MIN = 0.3048 / 60.0


@dataclass(frozen=True)
class SurfaceFire:
    """Surface fire behaviour in the direction of maximum spread (SI)."""
    ros_head_m_s: float           # forward (heading) rate of spread
    ros_back_m_s: float           # backing rate of spread
    ros_flank_m_s: float          # flanking rate of spread
    length_to_width: float        # elliptical fire shape (Anderson 1983, cap 8)
    eccentricity: float
    direction_of_max_spread_deg: float  # clockwise from the wind/slope reference
    fireline_intensity_kw_m: float      # Byram, at the head
    flame_length_m: float               # Byram 1959, at the head
    reaction_intensity_kw_m2: float
    heat_per_unit_area_kj_m2: float
    midflame_wind_m_s: float
    effective_wind_m_s: float

    def ros_towards(self, angle_from_head_rad: float) -> float:
        """Spread rate along a ray from the ignition point, ``angle`` off the heading.

        The ellipse is anchored with the ignition at its rear focus, so the
        perimeter in polar form about the ignition is
        ``R(theta) = R_head (1 - e) / (1 - e cos theta)``
        (Behave ``SurfaceFire::calculateSpreadRateAtVector``, FromIgnitionPoint).
        """
        e = self.eccentricity
        return self.ros_head_m_s * (1.0 - e) / (1.0 - e * math.cos(angle_from_head_rad))


def _wind_ft_min(speed_m_s: float) -> float:
    return float(speed_m_s) * FTMIN_PER_MS


@lru_cache(maxsize=None)
def _fuelbed(fm: FuelModel, moisture: tuple):
    """The fuel bed, which wind and slope leave alone, once per fuel model and moisture:
    ``(reaction intensity, no-wind no-slope rate, sigma, packing, relative packing)``, in
    Behave's units; None for a non-burnable model."""
    m1, m10, m100, m_herb, m_woody = moisture

    # --- setFuelLoad / setMoistureContent / setSAVR (standard fuel models) ---
    load_d = [fm.w1, fm.w10, fm.w100, 0.0, 0.0]
    load_l = [fm.w_herb, fm.w_woody, 0.0, 0.0, 0.0]
    if sum(load_d) + sum(load_l) <= 0.0:
        return None
    moist_d = [m1, m10, m100, m1, 0.0]          # dead herbaceous takes the 1-h moisture
    moist_l = [m_herb, m_woody, 0.0, 0.0, 0.0]
    sav_d = [fm.sav_1h, 109.0, 30.0, fm.sav_herb, 0.0]
    sav_l = [fm.sav_herb, fm.sav_woody, 0.0, 0.0, 0.0]
    depth = fm.depth_ft

    # --- countSizeClasses (before the dynamic transfer, then boosted to max) ---
    n_d = _MAX_DEAD_CLASSES if any(load_d[i] for i in range(_MAX_DEAD_CLASSES)) else 0
    n_l = _MAX_LIVE_CLASSES if any(load_l[i] for i in range(_MAX_LIVE_CLASSES)) else 0

    # --- dynamicLoadTransfer (Scott & Burgan curing of live herbaceous) ---
    if fm.dynamic:
        if moist_l[0] < 0.30:
            load_d[3] = load_l[0]
            load_l[0] = 0.0
        elif moist_l[0] <= 1.20:
            load_d[3] = load_l[0] * (1.333 - 1.11 * moist_l[0])
            load_l[0] -= load_d[3]

    # --- setHeatOfCombustion ---
    heat_d = [fm.heat_dead] * _N
    heat_l = [fm.heat_live if i < _HEAT_LIVE_CLASSES else 0.0 for i in range(_N)]
    silica_d = [_EFFECTIVE_SILICA] * _N
    silica_l = [_EFFECTIVE_SILICA if i < _HEAT_LIVE_CLASSES else 0.0 for i in range(_N)]

    # --- calculateFractionOfTotalSurfaceAreaForLifeStates ---
    def _fractions(load, sav, n):
        area = [0.0] * _N
        for i in range(n):
            area[i] = load[i] * sav[i] / _PARTICLE_DENSITY
        total = sum(area)
        frac = [(area[i] / total if total > 1e-7 else 0.0) if i < n else 0.0 for i in range(_N)]
        bins = [0.0] * 5
        for i in range(_N):
            b = _savr_bin(sav[i])
            if b is not None:
                bins[b] += frac[i]
        sorted_frac = [bins[_savr_bin(sav[i])] if _savr_bin(sav[i]) is not None else 0.0
                       for i in range(_N)]
        return total, frac, sorted_frac

    area_d, frac_d, g_d = _fractions(load_d, sav_d, n_d) if n_d else (0.0, [0.0] * _N, None)
    area_l, frac_l, g_l = _fractions(load_l, sav_l, n_l) if n_l else (0.0, [0.0] * _N, None)
    if g_d is None:
        g_d = [0.0] * _N
    if g_l is None:
        g_l = [0.0] * _N
    f_dead = area_d / (area_d + area_l)
    f_live = 1.0 - f_dead

    # --- setDeadFuelMoistureOfExtinction / calculateLiveMoistureOfExtinction ---
    mx_dead = fm.mx_dead
    mx_live = 0.0
    if n_l != 0:
        fine_dead = 0.0
        wm_fine_dead = 0.0
        for i in range(_N):
            w = load_d[i] * math.exp(-138.0 / sav_d[i]) if sav_d[i] > 1e-7 else 0.0
            fine_dead += w
            wm_fine_dead += w * moist_d[i]
        fine_dead_moisture = wm_fine_dead / fine_dead if fine_dead > 1e-7 else 0.0
        fine_live = sum(load_l[i] * math.exp(-500.0 / sav_l[i])
                        for i in range(n_l) if sav_l[i] > 1e-7)
        ratio = fine_dead / fine_live if fine_live > 1e-7 else 0.0
        mx_live = 2.9 * ratio * (1.0 - fine_dead_moisture / mx_dead) - 0.226
        if mx_live < mx_dead:
            mx_live = mx_dead

    # --- calculateCharacteristicSAVR ---
    w_heat = [0.0, 0.0]
    w_silica = [0.0, 0.0]
    w_moist = [0.0, 0.0]
    w_savr = [0.0, 0.0]
    w_load = [0.0, 0.0]
    total_load = [0.0, 0.0]
    for i in range(_N):
        wn_d = wn_l = 0.0
        if sav_d[i] > 1e-7:
            wn_d = load_d[i] * (1.0 - _TOTAL_SILICA)
            w_heat[0] += frac_d[i] * heat_d[i]
            w_silica[0] += frac_d[i] * silica_d[i]
            w_moist[0] += frac_d[i] * moist_d[i]
            w_savr[0] += frac_d[i] * sav_d[i]
            total_load[0] += load_d[i]
        if sav_l[i] > 1e-7:
            wn_l = load_l[i] * (1.0 - _TOTAL_SILICA)
            w_heat[1] += frac_l[i] * heat_l[i]
            w_silica[1] += frac_l[i] * silica_l[i]
            w_moist[1] += frac_l[i] * moist_l[i]
            w_savr[1] += frac_l[i] * sav_l[i]
            total_load[1] += load_l[i]
        w_load[0] += g_d[i] * wn_d
        w_load[1] += g_l[i] * wn_l
    sigma = f_dead * w_savr[0] + f_live * w_savr[1]

    # --- calculateFuelbedIntermediates: final calculations ---
    bulk_density = (total_load[0] + total_load[1]) / depth
    packing = sum(load_d[i] / (depth * _PARTICLE_DENSITY) + load_l[i] / (depth * _PARTICLE_DENSITY)
                  for i in range(_N))
    rel_packing = packing / (3.348 / sigma ** 0.8189)

    # --- calculateHeatSink ---
    heat_sink = 0.0
    for i in range(_N):
        if sav_d[i] > 1e-7:
            heat_sink += f_dead * frac_d[i] * (250.0 + 1116.0 * moist_d[i]) * math.exp(-138.0 / sav_d[i])
        if sav_l[i] > 1e-7:
            heat_sink += f_live * frac_l[i] * (250.0 + 1116.0 * moist_l[i]) * math.exp(-138.0 / sav_l[i])
    heat_sink *= bulk_density

    # --- calculatePropagatingFlux ---
    prop_flux = (0.0 if sigma < 1e-7 else
                 math.exp((0.792 + 0.681 * math.sqrt(sigma)) * (packing + 0.1)) / (192.0 + 0.2595 * sigma))

    # --- SurfaceFireReactionIntensity::calculateReactionIntensity ---
    aa = 133.0 / sigma ** 0.7913
    s15 = sigma ** 1.5
    gamma = (s15 / (495.0 + 0.0594 * s15)) * rel_packing ** aa * math.exp(aa * (1.0 - rel_packing))
    mx = (mx_dead, mx_live)
    rel_m = 0.0     # Behave carries this across the loop; kept for parity
    ri = 0.0
    for k in range(2):
        if mx[k] > 0.0:
            rel_m = w_moist[k] / mx[k]
        if w_moist[k] >= mx[k] or rel_m > 1.0:
            eta_m = 0.0
        else:
            eta_m = 1.0 - 2.59 * rel_m + 5.11 * rel_m ** 2 - 3.52 * rel_m ** 3
        den = w_silica[k] ** 0.19
        eta_s = 0.0 if den < 1e-6 else min(1.0, 0.174 / den)
        ri += gamma * w_load[k] * w_heat[k] * eta_m * eta_s

    # --- calculateNoWindNoSlopeSpreadRate ---
    r0 = 0.0 if heat_sink < 1e-7 else ri * prop_flux / heat_sink
    return ri, r0, sigma, packing, rel_packing


def surface_fire(
    fuel: FuelModel | int | str,
    moisture: tuple,
    wind_speed_m_s: float = 0.0,
    *,
    wind_height: str = "20ft",
    wind_dir_from_upslope_deg: float = 0.0,
    slope_rise_over_run: float = 0.0,
    wind_adjustment_factor: float | None = None,
) -> SurfaceFire:
    """Surface fire behaviour for one fuel model, moisture set, wind and slope.

    ``moisture`` is (1-h, 10-h, 100-h, live herbaceous, live woody) as fractions,
    e.g. ``MOISTURE_SCENARIOS["D2L2"]``. ``wind_height`` is ``"midflame"``,
    ``"20ft"`` (the US fire-weather standard) or ``"10m"`` (divided by 1.15, as
    Behave does). ``wind_dir_from_upslope_deg`` is the direction the wind pushes
    the fire, clockwise from upslope; on flat ground it only sets the heading.
    """
    fm = fuel if isinstance(fuel, FuelModel) else fuel_model(fuel)
    bed = _fuelbed(fm, tuple(float(x) for x in moisture))
    if bed is None:
        return _no_fire(fm)
    ri, sigma = bed[0], bed[2]
    forward, backing, lb, ecc, azimuth, midflame, eff_wind = (float(v) for v in _head(
        bed, fm.depth_ft, wind_speed_m_s, wind_height, wind_adjustment_factor,
        float(slope_rise_over_run), float(wind_dir_from_upslope_deg)))
    flanking = (forward + backing) / lb * 0.5

    # --- residence time, heat per unit area, Byram intensity and flame length ---
    residence = 0.0 if sigma < 1e-7 else 384.0 / sigma
    hpa = ri * residence                                 # Btu/ft^2
    ib = forward * ri * residence / 60.0                 # Btu/ft/s
    flame = 0.0 if ib < 1e-7 else 0.45 * ib ** 0.46      # ft

    return SurfaceFire(
        ros_head_m_s=forward * M_S_PER_FT_MIN,
        ros_back_m_s=backing * M_S_PER_FT_MIN,
        ros_flank_m_s=flanking * M_S_PER_FT_MIN,
        length_to_width=lb,
        eccentricity=ecc,
        direction_of_max_spread_deg=azimuth,
        fireline_intensity_kw_m=ib * KW_PER_M_PER_BTU_FT_S,
        flame_length_m=flame * 0.3048,
        reaction_intensity_kw_m2=ri * KW_PER_M2_PER_BTU_FT2_MIN,
        heat_per_unit_area_kj_m2=hpa * 11.3565,          # Btu/ft^2 -> kJ/m^2
        midflame_wind_m_s=midflame * M_S_PER_FT_MIN,
        effective_wind_m_s=eff_wind * M_S_PER_FT_MIN,
    )


def surface_rates(fuels, moisture: tuple, wind_m_s: float, slope_rise_over_run, wind_dir_from_upslope_deg) -> tuple:
    """``surface_fire``'s head and backing rates (m/s), length to width and direction of
    maximum spread (clockwise from upslope) at once, for arrays of burnable fuel model
    numbers, slopes and wind directions under one moisture set and 20-ft wind."""
    models, inv = np.unique(fuels, return_inverse=True)
    m = tuple(float(x) for x in moisture)
    beds = np.array([_fuelbed(fuel_model(int(f)), m) for f in models], float).reshape(-1, 5)[inv]
    depth = np.array([fuel_model(int(f)).depth_ft for f in models], float)[inv]
    forward, backing, lb, _, azimuth, _, _ = _head(tuple(beds.T), depth, wind_m_s, "20ft", None,
                                                   slope_rise_over_run, wind_dir_from_upslope_deg)
    return forward * M_S_PER_FT_MIN, backing * M_S_PER_FT_MIN, lb, azimuth


def _head(bed, depth, wind_m_s, wind_height, waf, slope_rise_over_run, wind_dir_from_upslope_deg) -> tuple:
    """The fire a fuel bed (``_fuelbed``) makes under wind and slope, as numbers or arrays
    alike: head and backing rates, length to width, eccentricity, direction of maximum
    spread, midflame and effective wind (Behave's units)."""
    ri, r0, sigma, packing, rel_packing = bed

    # --- calculateMidflameWindSpeed (unsheltered WAF unless given) ---
    wind = _wind_ft_min(wind_m_s)
    if wind_height == "midflame":
        midflame = wind
    elif wind_height in ("20ft", "10m"):
        if wind_height == "10m":
            wind /= 1.15
        waf = waf if waf is not None else 1.83 / np.log((20.0 + 0.36 * depth) / (0.13 * depth))
        midflame = waf * wind
    else:
        raise ValueError(f"wind_height must be midflame, 20ft or 10m, not {wind_height!r}")

    # --- calculateWindFactor / calculateSlopeFactor ---
    wind_c = 7.47 * np.exp(-0.133 * sigma ** 0.55)
    wind_b = 0.02526 * sigma ** 0.54
    wind_e = 0.715 * np.exp(-0.000359 * sigma)
    phi_w = np.where(midflame < 1e-7, 0.0, midflame ** wind_b * wind_c * rel_packing ** -wind_e)
    phi_s = 5.275 * packing ** -0.3 * slope_rise_over_run ** 2

    # --- calculateWindSpeedLimit ---
    wind_limit = 0.9 * ri
    phi_s = np.where((phi_s > 0.0) & (phi_s > wind_limit), wind_limit, phi_s)

    # --- calculateDirectionOfMaxSpread (vector sum of wind and slope) ---
    wd = np.radians(wind_dir_from_upslope_deg)
    x = r0 * phi_s + r0 * phi_w * np.cos(wd)
    y = r0 * phi_w * np.sin(wd)
    forward = r0 + np.hypot(x, y)
    azimuth = np.degrees(np.arctan2(y, x))
    azimuth = np.where(azimuth < -1e-20, azimuth + 360.0, azimuth)
    azimuth = np.where(np.abs(azimuth) < 0.5, 0.0, azimuth)

    # --- calculateEffectiveWindSpeed ---
    with np.errstate(divide="ignore", invalid="ignore"):     # the other branch of each where
        phi_e = forward / r0 - 1.0
        eff_wind = np.where((r0 > 0.0) & (forward > r0),
                            ((phi_e * rel_packing ** wind_e) / wind_c) ** (1.0 / wind_b), 0.0)

    # --- FireSize::calculateFireBasicDimensions (surface fire) ---
    u_mph = eff_wind / FTMIN_PER_MPH
    lb = np.where(u_mph > 1e-7, np.minimum(
        0.936 * np.exp(0.1147 * u_mph) + 0.461 * np.exp(-0.0692 * u_mph) - 0.397, 8.0), 1.0)
    ecc = np.sqrt(np.maximum(lb * lb - 1.0, 0.0)) / lb
    backing = forward * (1.0 - ecc) / (1.0 + ecc)
    return forward, backing, lb, ecc, azimuth, midflame, eff_wind


def _savr_bin(sav: float):
    """Albini's (1976) size subclass of a particle, as Behave sorts them."""
    if sav >= 1200.0:
        return 0
    if sav >= 192.0:
        return 1
    if sav >= 96.0:
        return 2
    if sav >= 48.0:
        return 3
    if sav >= 16.0:
        return 4
    return None


def _no_fire(fm: FuelModel) -> SurfaceFire:
    """Non-burnable fuel (NB models): Behave's skipCalculationForZeroLoad."""
    return SurfaceFire(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
