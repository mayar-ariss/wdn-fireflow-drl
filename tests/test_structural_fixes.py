"""Structural pins.

Each test guards one structural hazard:
  1. a CRASHED run must not mark itself complete (no save_checkpoint + mark_done in `finally`)
  2. `--config` is required, with no network default
  3. a stale observation map must raise rather than load silently (fill sites truncate)
  4. `_normalize_linear_obs` must be bounded (a 500 m isolator would read 13.0)
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import ROOT
from scripts.common import load_config
from scripts.runs import purge_run_dir, should_skip
from wds.envs import env as env_mod
from wds.envs.env import (build_obs_norm, make_env, observation_norm_fingerprint,
                          validate_observation_contract)
from wds.envs.epanet_control import _normalize_linear_obs

CFG = ROOT / "data" / "networks" / "morganfield" / "configs" / "h1_bar.yaml"


# --- 1. crash must not look complete ---------------------------------------
@pytest.mark.parametrize("crashed,interrupted,final,done", [
    (True, False, False, False), (False, True, True, False), (False, False, True, True)])
def test_crash_does_not_write_final_or_mark_done(tmp_path, crashed, interrupted, final, done):
    """final.pkl and .run_hash only on a clean exit; the envs close on every path."""
    from scripts.train_common import finish_run

    class _Env:
        closed = False
        def close(self): self.closed = True

    class _Cursor:
        def coverage(self):
            return {"scenarios_seen": 1, "scenarios_total": 1, "scenario_coverage": 1.0,
                    "scenario_passes": 1.0}

    (tmp_path / "checkpoints").mkdir()
    env = _Env()
    finish_run(tmp_path, "h", env=env, cursor=_Cursor(), crashed=crashed, interrupted=interrupted,
               checkpoint=dict(params={}, opt_state={}, rng=None, env_step=1, update_count=1,
                               action_space="continuous", provenance=None))
    assert env.closed
    assert (tmp_path / "checkpoints" / "final.pkl").exists() == final
    assert (tmp_path / "checkpoints" / ".run_hash").exists() == done


@pytest.mark.parametrize("mod_name", ["scripts.train_ppo", "scripts.train_ppo_cont"])
def test_both_trainers_wrap_up_through_finish_run(mod_name):
    import importlib

    src = inspect.getsource(importlib.import_module(mod_name).main)
    assert "_crashed = True" in src and "crashed=_crashed" in src
    assert "finish_run(" in src[src.index("finally:"):]


# --- 2. network scope ------------------------------------------------------
def test_config_is_required_no_network_default():
    import importlib

    for mod_name in ("scripts.train_ppo", "scripts.train_ppo_cont"):
        src = inspect.getsource(importlib.import_module(mod_name))
        assert "fountain_run" not in src.split("def main")[0] or \
               '"--config", required=True' in src or "'--config', required=True" in src
    from scripts.train_ppo import parse_args
    with pytest.raises(SystemExit):
        parse_args([])          # no --config -> argparse exits


def test_pin_rejects_a_network_outside_the_shipped_set():
    """The pin is the scope: it must reject every name outside the shipped set."""
    from wds.paths import network_name_from_config

    assert network_name_from_config(load_config(CFG)) == "morganfield"
    with pytest.raises(ValueError, match="ships networks"):
        network_name_from_config({"env": {"inp_path": "data/inp/fountain_run.inp"}})


# --- 3. stale observation map must raise, not truncate ---------------------
def test_stale_observation_map_raises():
    """A map built for another design -- here 16 junctions short (282 against
    298) -- must raise at the first reset."""
    stale = json.loads((ROOT / "data/networks/morganfield/specs/observation_map.json")
                       .read_text(encoding="utf-8"))
    stale["features"] = [f for f in stale["features"]
                         if not (f["meta"]["segment"] == "junction_service" and f["i"] >= 282)]
    next(s for s in stale["segments"] if s["name"] == "junction_service")["length"] = 282
    e = make_env(load_config(CFG), observation_map=stale)
    try:
        with pytest.raises(ValueError, match="does not describe the loaded network model"):
            e.reset()
    finally:
        e.close()


def test_canonical_observation_map_passes_contract():
    e = make_env(load_config(CFG))
    try:
        obs, _ = e.reset()
        assert obs.shape == (628,)
        validate_observation_contract(e.core, e.observation_map)
    finally:
        e.close()


# --- 4. normalization ------------------------------------------------------
def test_normalize_linear_obs_is_clipped():
    out = _normalize_linear_obs(np.array([500.0, -500.0, 45.0]), 10.0, 80.0)
    assert out.max() <= 1.0 and out.min() >= -1.0
    assert out[0] == pytest.approx(1.0)        # the 500 m isolator, 13.0 unclipped


def test_observation_norm_is_off_by_default_and_bounded_when_on():
    base = load_config(CFG)
    base["env"].pop("observation_norm", None)   # the shipped env turns it on
    e = make_env(base)
    try:
        obs, _ = e.reset()
        assert e.observation_space.high[0] == np.inf, "norm must default OFF"
        assert obs.max() > 1.5, "unnormalized obs should carry raw metres"
    finally:
        e.close()

    on = copy.deepcopy(base)
    on["env"]["observation_norm"] = {"enabled": True}
    e2 = make_env(on)
    try:
        obs2, _ = e2.reset()
        assert e2.observation_space.high[0] == 1.0
        assert obs2.min() >= -1.0 and obs2.max() <= 1.0
    finally:
        e2.close()


def test_observation_norm_fingerprint_distinguishes_generations():
    omap = json.loads((ROOT / "data/networks/morganfield/specs/observation_map.json")
                      .read_text(encoding="utf-8"))
    assert observation_norm_fingerprint(False, omap) == "none"
    on = observation_norm_fingerprint(True, omap)
    assert on.startswith("sha256:") and on != "none"


# --- 5. purge utility ------------------------------------------------------
def test_purge_run_dir_defeats_should_skip(tmp_path):
    d = tmp_path / "runs" / "morganfield" / "fake_run"
    (d / "checkpoints").mkdir(parents=True)
    (d / "checkpoints" / "final.pkl").write_bytes(b"x")
    (d / "checkpoints" / ".run_hash").write_text("deadbeef", encoding="utf-8")
    assert should_skip(d / "checkpoints", "deadbeef") is True
    info = purge_run_dir(d)
    assert info["hash_removed"] is True
    assert should_skip(d / "checkpoints", "deadbeef") is False


# --- 6. labels_path must be network-pinned ---------------------------------
def test_resolve_labels_path_rejects_foreign_network(monkeypatch):
    """Label files across networks share ALL 5000 scenario ids, so a swapped
    file joins on 100% of rows and raises nothing."""
    import wds.paths as paths
    from wds.paths import resolve_labels_path

    cfg = load_config(ROOT / "data/networks/morganfield/configs/h1_prv_hinge.yaml")
    ok = resolve_labels_path(cfg)
    assert ok is not None and "morganfield" in ok.as_posix()

    FOREIGN = "data/networks/fountain_run/scenarios/train/scenario_labels.json"
    # one shipped network: the pin rejects any other network's path outright...
    with pytest.raises(ValueError, match="references network 'fountain_run'"):
        resolve_labels_path({**cfg, "scenario_sampling": {"labels_path": FOREIGN}})
    # ...so widen it, as adding a network would, to reach the AGREEMENT check below
    monkeypatch.setattr(paths, "NETWORKS", paths.NETWORKS | {"fountain_run"})

    # spelling 1: top level, as the shipped configs write it
    a = copy.deepcopy(cfg)
    a.setdefault("scenario_sampling", {})["labels_path"] = FOREIGN
    with pytest.raises(ValueError, match="points at network 'fountain_run'"):
        resolve_labels_path(a)

    # spelling 2: promoted, as the trainers rewrite it before use
    b = copy.deepcopy(cfg)
    b.pop("scenario_sampling", None)
    b.setdefault("scenarios", {})["sampling"] = {"labels_path": FOREIGN}
    with pytest.raises(ValueError, match="points at network 'fountain_run'"):
        resolve_labels_path(b)


def test_labels_path_readers_all_route_through_the_guard():
    import importlib

    for mod_name in ("scripts.train_ppo", "scripts.train_ppo_cont"):
        src = inspect.getsource(importlib.import_module(mod_name))
        # no reader may index the raw config key directly
        assert 'sampling["labels_path"]' not in src, (
            f"{mod_name} still reads labels_path unguarded")
        assert "resolve_labels_path" in src
