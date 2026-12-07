"""Contract tests for ``netprep``: the cleaned networks and their synthetic demand.

They are FAST (no JAX, no hydraulic solve) and cover the three things that
silently break a demand realization:

  1. the network registry / pin,
  2. demand keying -- the realization follows the salhab_tunable id, never the
     local network name,
  3. the written ``_bare.inp`` reproducing ``base x pattern`` and remaining
     loadable by EPANET.

The cross-repo fidelity check against ``../salhab_tunable`` skips when that repo
is not checked out next to this one.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from scripts.common import epanet_scratch_prefix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

netprep = pytest.importorskip("netprep")

TUNABLE_SRC = ROOT.parent / "salhab_tunable" / "src"
ALL_NETWORKS = sorted(netprep.NETWORKS)


# ---------------------------------------------------------------------------
# Registry / pin
# ---------------------------------------------------------------------------

def test_registry_covers_the_shipped_network():
    assert ALL_NETWORKS == ["morganfield"]


@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_raw_inp_exists(name):
    assert netprep.inp_path(name).exists()


def test_tunable_ids_are_the_corpus_ids():
    assert netprep.tunable_id("morganfield") == "Network-KY3"
    # already-an-id is accepted unchanged (idempotent)
    assert netprep.tunable_id("Network-KY3") == "Network-KY3"
    for foreign in ("ky10", "fountain_run", "Network-KY24"):
        with pytest.raises(KeyError):
            netprep.tunable_id(foreign)


def test_pin_accepts_shipped_networks_and_rejects_foreign():
    from scripts.common import NETWORKS as PINNED, network_name_from_inp
    assert set(PINNED) == set(ALL_NETWORKS)
    for name in ALL_NETWORKS:
        assert network_name_from_inp(f"data/inp/{name}.inp") == name
        assert network_name_from_inp(f"data/inp/{name}_bare.inp") == name
    with pytest.raises(ValueError):
        network_name_from_inp("data/inp/ky10.inp")


# ---------------------------------------------------------------------------
# Demand keying -- the one that fails silently
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_load_names_the_network_by_its_tunable_id(name):
    """``load`` must NOT name the Network with the local slug: the demand
    realization is keyed to the name via crc32, so the local name would give a
    different, silently-wrong realization."""
    assert netprep.load(name).name == netprep.tunable_id(name)


def test_local_name_would_give_a_different_realization():
    """Guards the keying contract above by showing it actually matters."""
    import dataclasses

    net = netprep.load("morganfield")
    mislabelled = dataclasses.replace(net, name="morganfield")
    a = netprep.assign_categories(net, seed=0)
    b = netprep.assign_categories(mislabelled, seed=0)
    assert a != b, "keying is not name-sensitive; the id contract is meaningless"


@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_reallocation_conserves_total_and_loads_every_junction(name):
    net = netprep.load(name)
    before_total = float(np.asarray(net.base_demand).sum())
    before_nodes = int((np.asarray(net.base_demand) > 0).sum())

    out = netprep.reallocate_demand_by_length(net)
    after_total = float(np.asarray(out.base_demand).sum())
    n_junctions = int((~np.asarray(out.source_mask)).sum())
    after_nodes = int((np.asarray(out.base_demand) > 0).sum())

    assert after_total == pytest.approx(before_total, rel=1e-12)
    assert after_nodes == n_junctions >= before_nodes
    assert float(np.asarray(out.base_demand)[np.asarray(out.source_mask)].sum()) == 0.0


@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_demand_is_deterministic(name):
    net = netprep.reallocate_demand_by_length(netprep.load(name))
    cats = netprep.assign_categories(net, seed=0)
    kw = dict(dt_seconds=300.0, duration_hours=24.0, categories=cats, seed=0)
    a = netprep.generate_demand(net, **kw)
    b = netprep.generate_demand(net, **kw)
    assert np.array_equal(a.demand, b.demand)
    assert a.demand.shape[1] == 288
    # preserve_daily_mean=True is what makes base = daily mean exact
    assert np.allclose(a.multiplier.mean(axis=1), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Cross-repo fidelity: the realization must match salhab_tunable bit-for-bit
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not TUNABLE_SRC.exists(),
                    reason="../salhab_tunable not checked out next to this repo")
@pytest.mark.usefixtures("sibling_x64")
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_demand_matches_salhab_tunable_bit_for_bit(name):
    if str(TUNABLE_SRC) not in sys.path:
        sys.path.insert(0, str(TUNABLE_SRC))
    cl_wdn = pytest.importorskip("cl_wdn")
    ldata = pytest.importorskip("local_rule.data")

    tid = netprep.tunable_id(name)
    ours = netprep.reallocate_demand_by_length(netprep.load(name))
    theirs = ldata.reallocate_demand_by_length(cl_wdn.load(tid))

    # `residential_floor=0.0` reproduces upstream exactly. The shipped corpus uses
    # netprep.RESIDENTIAL_FLOOR = 0.80, a DELIBERATE departure that salhab_tunable
    # has no equivalent of; disabling it here keeps this test doing its real job
    # -- proving the PORT is faithful -- rather than asserting a policy the two
    # repos do not share.
    ours_cats = netprep.assign_categories(ours, seed=0, residential_floor=0.0)
    theirs_cats = cl_wdn.assign_categories(theirs, seed=0)
    assert ours_cats == theirs_cats

    kw = dict(dt_seconds=300.0, duration_hours=24.0, seed=0)
    a = netprep.generate_demand(ours, categories=ours_cats, **kw)
    b = cl_wdn.generate_demand(theirs, categories=theirs_cats, **kw)
    assert np.array_equal(a.demand, b.demand), (
        f"{name}: demand realization diverged from salhab_tunable -- the port or "
        f"the RNG stream has drifted, results are not comparable to that corpus")


# ---------------------------------------------------------------------------
# The written cleaned .inp
# ---------------------------------------------------------------------------

def _bare_inp(name: str) -> Path:
    return ROOT / "data" / "inp" / f"{name}_bare.inp"


needs_build = pytest.mark.skipif(
    not all(_bare_inp(n).exists() for n in ALL_NETWORKS),
    reason="bare INPs not built yet — run scripts/data/build_network_demand.py")


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_clean_inp_reproduces_the_demand_series(name):
    """base x pattern must equal the generated series at every node and step.

    Relative tolerance: an .inp is text, and WNTR writes pattern multipliers at
    ~7 significant figures, so ~5e-7 relative is the format's floor, not error.
    """
    wntr = pytest.importorskip("wntr")
    net = netprep.reallocate_demand_by_length(netprep.load(name))
    # The shipped bare model is built from the CAPACITY classification, not the
    # seeded Dirichlet draw -- `build_network_demand.py --category-map-dir
    # data/fireflow`. Rebuilding the expectation the same way is what makes this
    # a parity test with the builder. Junctions absent from the map (assembly
    # flanges, split pseudo-nodes) default to residential, exactly as the
    # builder does.
    cats = netprep.assign_categories(net, seed=0)
    cmap_path = ROOT / "data" / "fireflow" / f"classes_{name}.json"
    if cmap_path.exists():
        cmap = json.loads(cmap_path.read_text(encoding="utf-8"))
        cats = {k: cmap.get(k, "residential") for k in cats}
    ds = netprep.generate_demand(net, dt_seconds=300.0, duration_hours=24.0,
                                 categories=cats, seed=0)
    # NOTE this compares against the SHIPPED <net>_bare.inp, so it only holds while
    # that file was built with the CURRENT classification. Changing it requires
    # a rebuild: `python scripts/data/build_network_demand.py
    # --category-map-dir data/fireflow`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(_bare_inp(name)))

    assert int(wn.options.time.pattern_timestep) == 300
    idx = {n: i for i, n in enumerate(ds.node_ids)}
    worst = 0.0
    for jid in wn.junction_name_list:
        ts = wn.get_node(jid).demand_timeseries_list[0]
        base = float(ts.base_value or 0.0)
        if jid not in idx:
            assert base == 0.0, f"{jid} carries demand but is absent from the series"
            continue
        mult = np.asarray(wn.get_pattern(ts.pattern_name).multipliers, dtype=float)
        want = np.asarray(ds.demand[idx[jid]], dtype=float)
        assert mult.size == ds.n_steps
        worst = max(worst, float(np.max(np.abs(base * mult - want))) /
                    max(float(want.mean()), 1e-30))
    assert worst < 1e-5


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_clean_inp_runs_in_epanet(name):
    """The cleaned model must actually solve.

    Regression guard: dropping the source models' legacy patterns leaves
    ``[ENERGY] GLOBAL PATTERN`` and the ``[OPTIONS]`` default demand pattern
    pointing at deleted patterns, and EPANET then aborts with input error 200.
    """
    wntr = pytest.importorskip("wntr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(_bare_inp(name)))
        # PRIVATE PREFIX: run_sim defaults to file_prefix="temp" and writes
        # temp.inp/.rpt/.bin into the CWD, so a test running beside anything
        # else could read that process's output.
        results = wntr.sim.EpanetSimulator(wn).run_sim(
            file_prefix=epanet_scratch_prefix("test_netprep"))
    pressure = results.node["pressure"][list(wn.junction_name_list)].values
    assert np.isfinite(pressure).all()
    assert pressure.shape[0] == 289          # 288 steps + t=0


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_bare_model_is_stripped_of_all_actuators(name):
    """The deliverable is the BARE SKELETON: no pumps, no valves, no controls.

    Storage is not an actuator and is asserted separately in
    test_written_model_preserves_tanks — a tank frozen to fixed head would be an
    infinite source that never draws down.
    """
    wntr = pytest.importorskip("wntr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = wntr.network.WaterNetworkModel(str(_bare_inp(name)))
    assert list(out.pump_name_list) == []
    assert list(out.valve_name_list) == []
    assert list(out.control_name_list) == []


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_stripping_orphans_no_demand(name):
    """Stripping must not delete a demand node or lose a drop of demand.

    Collocated actuator flanges are contracted into one survivor and separated ones
    are bridged as open pipe, so every junction that carried demand still exists and
    the system total is conserved.
    """
    wntr = pytest.importorskip("wntr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = wntr.network.WaterNetworkModel(str(netprep.inp_path(name)))
        out = wntr.network.WaterNetworkModel(str(_bare_inp(name)))

    raw_demand_nodes = {j for j in raw.junction_name_list
                        if abs(float(raw.get_node(j).base_demand or 0.0)) > 0}
    assert raw_demand_nodes <= set(out.junction_name_list), (
        f"{name}: stripping deleted junction(s) that carried demand")

    net = netprep.reallocate_demand_by_length(netprep.load(name))
    want = float(np.asarray(net.base_demand).sum())
    got = sum(float(out.get_node(j).demand_timeseries_list[0].base_value or 0.0)
              for j in out.junction_name_list)
    assert got == pytest.approx(want, rel=1e-9)


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_written_model_preserves_tanks(name):
    """Every tank in the raw model must survive the cleaning AS A TANK.

    Regression guard: the upstream salhab_tunable convention freezes tanks into
    fixed-head reservoirs at their initial water surface, which is a static-snapshot
    simplification. This package runs a 288-step EPS, so a frozen tank is an
    infinite source that never draws down and flatters the network's compliance.
    """
    wntr = pytest.importorskip("wntr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = wntr.network.WaterNetworkModel(str(netprep.inp_path(name)))
        clean = wntr.network.WaterNetworkModel(str(_bare_inp(name)))

    assert set(clean.tank_name_list) == set(raw.tank_name_list), (
        f"{name}: tanks were not preserved")
    for t in raw.tank_name_list:
        a, b = raw.get_node(t), clean.get_node(t)
        for attr in ("elevation", "init_level", "min_level", "max_level", "diameter"):
            assert float(getattr(a, attr)) == pytest.approx(float(getattr(b, attr)), rel=1e-9), (
                f"{name}: tank {t} attribute {attr} changed")


@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_provenance_sidecar_matches_the_written_file(name):
    import hashlib

    side = ROOT / "data" / "networks" / name / "network_provenance.json"
    assert side.exists(), "run scripts/data/build_network_demand.py"
    rec = json.loads(side.read_text(encoding="utf-8"))

    assert rec["network"] == name
    assert rec["tunable_id"] == netprep.tunable_id(name)
    assert rec["demand"]["keyed_to"] == netprep.tunable_id(name)
    assert rec["demand"]["n_steps"] == 288
    assert rec["demand"]["allocate_all_junctions"] is True

    digest = hashlib.sha256(_bare_inp(name).read_bytes()).hexdigest()
    assert digest == rec["demand_inp_sha256"], (
        f"{name}: {_bare_inp(name).name} changed since the provenance record was "
        f"written — re-run scripts/data/build_network_demand.py")

@needs_build
@pytest.mark.parametrize("name", ALL_NETWORKS)
def test_clean_inp_preserves_node_coordinates(name):
    """Every junction must keep its coordinates through the clean+bake write.

    Regression guard: WNTR skips the whole [COORDINATES] section when the model
    carries an [OPTIONS] MAP filename, so a raw model with a dangling MAP path
    would be written with ZERO coordinates and no error raised anywhere.
    """
    wntr = pytest.importorskip("wntr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = wntr.network.WaterNetworkModel(str(netprep.inp_path(name)))
        clean = wntr.network.WaterNetworkModel(str(_bare_inp(name)))

    assert clean.options.graphics.map_filename is None
    missing = [j for j in clean.junction_name_list
               if tuple(clean.get_node(j).coordinates) == (0.0, 0.0)
               and tuple(raw.get_node(j).coordinates) != (0.0, 0.0)]
    assert not missing, f"{name}: {len(missing)} junction(s) lost coordinates, e.g. {missing[:5]}"


def test_writer_keeps_coordinates_past_a_dangling_map(tmp_path):
    """The dangling-MAP trigger above, rebuilt on morganfield, whose raw model has no
    MAP line: the clean+bake write must drop a dangling MAP and keep every coordinate."""
    wntr = pytest.importorskip("wntr")
    raw = netprep.inp_path("morganfield")
    src = tmp_path / "with_map.inp"
    src.write_text(raw.read_text(encoding="utf-8").replace(
        "[OPTIONS]", "[OPTIONS]\n MAP c:/nowhere/ky20_v.MAP", 1), encoding="utf-8")
    net = netprep.reallocate_demand_by_length(netprep.load("morganfield"))
    ds = netprep.generate_demand(net, dt_seconds=300.0, duration_hours=24.0,
                                 categories=netprep.assign_categories(net, seed=0), seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wn = wntr.network.WaterNetworkModel(str(src))
        # precondition: a plain write of this model really does lose the geometry
        wntr.network.io.write_inpfile(wn, str(tmp_path / "plain.inp"))
        plain = wntr.network.WaterNetworkModel(str(tmp_path / "plain.inp"))
        out = netprep.write_epanet(ds, src, tmp_path / "out.inp", write_base=True,
                                   drop_unused_patterns=True, keep_tanks=True)
        clean = wntr.network.WaterNetworkModel(out)
    assert all(tuple(plain.get_node(j).coordinates) == (0.0, 0.0) for j in plain.junction_name_list)
    assert clean.options.graphics.map_filename is None
    assert not [j for j in clean.junction_name_list
                if tuple(clean.get_node(j).coordinates) == (0.0, 0.0)]
    # the header names the file only, never the folder it was written in
    assert Path(out).read_text(encoding="utf-8").splitlines()[0] == "; Filename: out.inp"
