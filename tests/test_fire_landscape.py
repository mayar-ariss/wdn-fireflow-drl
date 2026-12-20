"""Landscape fire (wds/fire/landscape.py): minimum travel time on fuel, terrain and buildings."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from wds.fire.fuel_models import MOISTURE_SCENARIOS
from wds.fire.landscape import BUILDING, Landscape, LandscapeFire, building_links, hamada
from wds.fire.surface import surface_fire

M = MOISTURE_SCENARIOS["D2L2"]
N = 161
C = (N // 2 + 0.5) * 30.0          # centre of the centre cell


def land(fuel, slope=0, aspect=-1, bldg=None, pairs=None, cell=30.0):
    n = np.shape(fuel)[0] if np.ndim(fuel) else N
    fuel = np.broadcast_to(fuel, (n, n)).copy()
    return Landscape(fuel, np.broadcast_to(slope, (n, n)), np.broadcast_to(aspect, (n, n)), cell, 0.0, n * cell,
                     **({} if bldg is None else buildings(fuel, bldg, pairs, cell)))


def buildings(fuel, bldg, pairs, cell):
    """Landscape's building fields for footprints drawn as ids on the grid (their pixels
    become roofs), as ``load_landscape`` makes them at 10 m."""
    r, c = np.nonzero(bldg)
    fuel[r, c] = BUILDING
    n, ids = int(bldg.max()), bldg[r, c]
    px = np.maximum(np.bincount(ids, minlength=n + 1), 1)
    xy = np.c_[(np.bincount(ids, c, n + 1) / px + 0.5) * cell, len(fuel) * cell - (np.bincount(ids, r, n + 1) / px + 0.5) * cell]
    pairs = np.zeros((0, 3)) if pairs is None else pairs
    standing = np.isin(pairs[:, :2], ids).all(axis=1)
    return {"bldg_px": building_links(r, c, ids, 1, fuel.shape), "bldg_xy": xy,
            "bldg_dim": np.sqrt(np.bincount(ids, minlength=n + 1)) * cell, "bldg_pairs": pairs[standing]}


def fire(lnd, wind, heading, t_stop=1e9, moisture=M, exposure_m=0.0, catch_prob=1.0, at=(C, C)):
    return LandscapeFire(lnd, moisture, wind, heading, 0.0, t_stop, exposure_m, catch_prob).ignite(*at)


def array_of_buildings(n, side_px, gap_px, cell):
    """Square buildings ``side_px`` pixels wide, ``gap_px`` apart, filling an n x n grid;
    and every pair within 30 m, with their footprints' gap."""
    bldg, xy, pitch = np.zeros((n, n), np.int32), [], side_px + gap_px
    for r0 in range(0, n - side_px + 1, pitch):
        for c0 in range(0, n - side_px + 1, pitch):
            xy.append((r0, c0))
            bldg[r0:r0 + side_px, c0:c0 + side_px] = len(xy)
    xy = np.array(xy, float) * cell
    # footprints 30 m apart have corners at most 30 m + a diagonal apart; a dense
    # building x building gap matrix takes seconds on the 6,561-house grids
    ij = cKDTree(xy).query_pairs(30.0 + side_px * cell * 2 ** 0.5, output_type="ndarray")
    i, j = ij[np.lexsort(ij.T[::-1])].T
    gap = np.hypot(*np.maximum(np.abs(xy[i] - xy[j]) - side_px * cell, 0.0).T)
    k = gap <= 30.0
    return bldg, np.c_[i[k] + 1, j[k] + 1, gap[k]]


def ring(d_m, step_deg=15):
    return [(C + d_m * math.sin(math.radians(b)), C + d_m * math.cos(math.radians(b)))
            for b in range(0, 360, step_deg)]


@pytest.mark.parametrize("moisture, wind, tol", [("D2L2", 6.0, 0.05), ("D1L1", 11.0, 0.07)])
def test_uniform_fuel_reproduces_the_behave_ellipse(moisture, wind, tol):
    m = MOISTURE_SCENARIOS[moisture]
    surf = surface_fire("GR2", m, wind)
    for d in (1200.0, 2000.0):
        bearings = np.arange(0.0, 360.0, 5.0)
        got = fire(land(102), wind, 30.0, moisture=m).arrival_s(ring(d, 5))
        want = np.array([d / surf.ros_towards(math.radians(b - 30.0)) for b in bearings])
        # 48 path directions on 30 m cells: the lattice cuts the ellipse's head (L/B 1.6, 2.5)
        err = got / want - 1.0
        assert np.abs(err).max() < tol and abs(err.mean()) < 0.01


def test_non_burnable_cells_stop_the_front_and_exposure_reaches_one_cell_in():
    fuel = np.full((N, N), 102)
    fuel[:, 100:] = 91                                     # built-up, no buildings, from column 100 east
    at = lambda col: [((col + 0.5) * 30.0, C)]             # noqa: E731
    bare = fire(land(fuel), 6.0, 90.0)
    near = fire(land(fuel), 6.0, 90.0, exposure_m=30.0)
    assert np.isfinite(bare.arrival_s(at(99))[0]) and np.isinf(bare.arrival_s(at(100))[0])
    assert near.arrival_s(at(100))[0] == pytest.approx(bare.arrival_s(at(99))[0])
    assert np.isinf(near.arrival_s(at(102))[0])
    # a one-cell firebreak (a road, a creek) holds: no long path step jumps it
    fuel[:, 101:] = 102
    assert np.isinf(fire(land(fuel), 6.0, 90.0).arrival_s([at(c)[0] for c in range(101, 110)])).all()
    # growth stops: nothing past t_stop, and an ignition on non-burnable fuel never spreads
    assert np.isinf(fire(land(102), 6.0, 90.0, t_stop=600.0).arrival_s(ring(2000))).all()
    assert np.isinf(fire(land(91), 6.0, 90.0, exposure_m=30.0).arrival_s(ring(300))).all()


def test_a_windless_fire_runs_upslope_at_behaves_rate():
    # a plane facing south (aspect 180): upslope is north
    up, down = fire(land(102, slope=30, aspect=180), 0.0, 0.0).arrival_s([(C, C + 1500.0), (C, C - 1500.0)])
    surf = surface_fire("GR2", M, 0.0, wind_dir_from_upslope_deg=0.0, slope_rise_over_run=0.3)
    assert up == pytest.approx(1500.0 / surf.ros_head_m_s, rel=0.03)
    assert down == pytest.approx(1500.0 / surf.ros_back_m_s, rel=0.03)


def test_hamada_is_calm_round_and_backs_slower_across_wider_gaps():
    head, back, lb = hamada(14.0, 10.0, 0.0)
    assert head == pytest.approx(back) and lb == pytest.approx(1.0)
    # downwind, a wider gap is a longer jump more than a slower one: Hamada's head
    # rate grows with the gap, so max_gap_m bounds it; the backing rate falls
    b = [hamada(14.0, d, 6.0)[1] for d in (5.0, 10.0, 20.0, 30.0)]
    assert all(x > y for x, y in zip(b, b[1:]))
    head, back, lb = hamada(14.0, 10.0, 12.0)               # above 10 m/s: no HAZUS term
    assert head > 4 * back and 1.0 < lb <= 10.0
    assert hamada(14.0, 10.0, 6.0, fire_resistant=0.5)[0] < hamada(14.0, 10.0, 6.0)[0]


def test_buildings_light_each_other_at_hamadas_rates_only_when_close():
    # 15 m houses 10 m apart on pavement, lit from a patch of grass beside one: fire
    # passes only building to building
    n, cell = 151, 5.0
    for gap_px, burned in ((2, None), (8, 1)):          # 10 m apart; 40 m, past max_gap_m
        bldg, pairs = array_of_buildings(n, 3, gap_px, cell)
        fuel = np.full((n, n), 91)
        r0 = (75 // (3 + gap_px)) * (3 + gap_px)            # the house at the centre...
        fuel[r0 + 1, r0 + 3] = 102                          # ...and grass beside its east wall
        lnd = land(fuel, bldg=bldg, pairs=pairs, cell=cell)
        f = fire(lnd, 6.0, 0.0, at=((r0 + 3.5) * cell, (n - r0 - 1.5) * cell))     # wind to the north
        if burned:
            assert f.buildings_burned(1e9) == burned
            continue
        head, back, _ = hamada(15.0, 10.0, 6.0)
        k = 5                                               # houses: 5 pitches of 25 m
        north, south = bldg[r0 - 5 * k, r0], bldg[r0 + 5 * k, r0]
        assert f.building_arrival_s([north])[0] == pytest.approx(k * 25.0 / head, rel=1e-5)
        assert f.building_arrival_s([south])[0] == pytest.approx(k * 25.0 / back, rel=1e-5)
        assert f.buildings_burned(1e9) == bldg.max() and f.building_arrival_s([0])[0] == np.inf


def test_a_building_bridges_a_firebreak_only_if_it_catches():
    fuel = np.full((N, N), 102)
    fuel[:, 100:103] = 91                                   # a 90 m firebreak...
    bldg = np.zeros((N, N), np.int32)
    bldg[78:83, 100:103] = 1                                # ...a building across it, touching both sides
    east = [((110 + 0.5) * 30.0, C)]
    for p, burns in ((1.0, True), (0.0, False)):
        f = fire(land(fuel, bldg=bldg), 6.0, 90.0, catch_prob=p)
        assert np.isfinite(f.building_arrival_s([1])[0]) == burns
        assert np.isfinite(f.arrival_s(east)[0]) == burns


def test_time_to_a_target_is_the_forward_arrival_from_each_pixel():
    rng = np.random.default_rng(0)
    fuel = rng.choice([102, 165, 91, 98], size=(N, N), p=[0.5, 0.2, 0.2, 0.1])
    slope, aspect = rng.integers(0, 30, (N, N)), rng.integers(-1, 360, (N, N))
    bldg, pairs = array_of_buildings(N, 1, 1, 15.0)        # 1-pixel houses on a quarter of the pixels...
    bldg[rng.random((N, N)) < 0.9] = 0                     # ...a tenth of them standing
    lnd = land(fuel, slope, aspect, bldg=bldg, pairs=pairs, cell=15.0)
    target = [(C / 2 + 200.0, C / 2 + 350.0)]
    f = LandscapeFire(lnd, M, 7.0, 60.0, 100.0, 1e9, exposure_m=30.0, catch_prob=0.5)
    back = f.time_to(target)
    for r, c in zip(*np.nonzero(np.isfinite(back) & (back > 0))):
        if rng.random() < 0.0005:                         # 10 of the ~17,700 pixels that reach it
            f.ignite((c + 0.5) * 15.0, (N - r - 0.5) * 15.0)
            assert f.arrival_s(target)[0] == pytest.approx(100.0 + back[r, c], rel=1e-9)


def _rough(seed=0):
    rng = np.random.default_rng(seed)
    fuel = rng.choice([102, 101, 165, 91], size=(N, N), p=[0.5, 0.25, 0.15, 0.1])
    bldg, pairs = array_of_buildings(N, 1, 1, 15.0)
    bldg[rng.random((N, N)) < 0.9] = 0
    return land(fuel, rng.integers(0, 30, (N, N)), rng.integers(-1, 360, (N, N)), bldg=bldg, pairs=pairs, cell=15.0)


def test_a_steady_wind_cut_into_periods_spreads_as_one():
    # 2-minute periods: steps part-crossed at many boundaries, some across several
    lnd = _rough()
    mid = (N // 2 + 0.5) * 15.0
    one = LandscapeFire(lnd, M, 5.0, 30.0, 0.0, 4 * 3600.0, catch_prob=0.5).ignite(mid, mid)
    cut = LandscapeFire(lnd, M, [5.0] * 120, [30.0] * 120, 0.0, 4 * 3600.0, catch_prob=0.5,
                        period_s=120.0).ignite(mid, mid)
    assert np.isfinite(one.tau).sum() > 1000
    np.testing.assert_allclose(cut.tau, one.tau, rtol=1e-9)
    np.testing.assert_allclose(cut.tau_b, one.tau_b, rtol=1e-9)


def test_a_turning_wind_bends_the_scar_and_time_to_bounds_it():
    lnd = land(102)
    steady = fire(lnd, 6.0, 0.0, t_stop=3 * 3600.0)
    turn = LandscapeFire(lnd, M, 6.0, [0.0, 90.0, 90.0], 0.0, 3 * 3600.0).ignite(C, C)
    (r,), (c,) = lnd.rowcol(np.array([C, C]))
    # one hour north, then east: the scar lies north-east of the ignition, the steady one's due north
    tr, tc = np.argwhere(np.isfinite(turn.tau)).mean(axis=0)
    sr, sc = np.argwhere(np.isfinite(steady.tau)).mean(axis=0)
    assert tr < r - 5 and tc > c + 10 and sr < r - 10 and abs(sc - c) < 0.5
    rng = np.random.default_rng(1)
    target = [(C + 900.0, C + 600.0)]
    bound = turn.time_to(target)
    for rr, cc in zip(*np.nonzero(np.isfinite(bound))):
        if rng.random() < 0.01:
            turn.ignite((cc + 0.5) * 30.0, (N - rr - 0.5) * 30.0)
            assert turn.arrival_s(target)[0] >= bound[rr, cc] * (1 - 1e-9)
