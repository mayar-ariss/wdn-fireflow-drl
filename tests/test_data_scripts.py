"""The scripts that build a network's catalog and corpus, and the sweep over the corpus's assumptions."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import yaml


def test_the_catalog_is_built_from_the_configs_model_and_clock(tiny_cfg, tmp_path, monkeypatch):
    from scripts.data import build_catalog as bc
    from wds.envs import env as env_module
    from wds.envs.catalog import MultiDiscreteActionCatalog

    cfg = copy.deepcopy(tiny_cfg)
    cfg["action_space"]["catalog_path"] = str(tmp_path / "out" / "cat.json")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    days, make = [], env_module.make_env

    def spy(*args, **kwargs):
        env = make(*args, **kwargs)
        reset = env.reset
        env.reset = lambda **kw: (days.append(kw["options"]["scenario"]), reset(**kw))[1]
        return env

    monkeypatch.setattr(env_module, "make_env", spy)
    report = bc.build(str(tmp_path / "cfg.yaml"))
    assert {(d["dt_minutes"], d["horizon_steps"]) for d in days} == {(5, 4)}
    cat = MultiDiscreteActionCatalog.from_json(cfg["action_space"]["catalog_path"])
    assert (tmp_path / "out" / "build_report.json").exists() and cat.hash() == report["catalog_hash"]
    levels = {a: sorted(cat.values[k][cat.valid_mask[k] & np.isfinite(cat.values[k])]) for k, a in enumerate(cat.actuator_ids)}
    assert levels["P"] == pytest.approx(bc.PUMP_LEVELS)
    lethal = [v for a, v, _ in report["screen_lethal"] if a == "V"]
    assert set(levels["V"]).isdisjoint(lethal) and 20.0 in levels["V"] and np.diff(levels["V"]).max() <= 2.6


def test_wind_is_asked_for_in_the_networks_time_zone(tmp_path):
    from types import SimpleNamespace

    from scripts.data.fetch_landscape import fetch_wind

    asked = {}

    def get(url, params, timeout):
        asked.update(params)
        return SimpleNamespace(raise_for_status=lambda: None,
                               text="station,valid,sknt,drct\nX,2020-10-15 13:00,5,180\nX,2020-10-15 14:00,M,M\n")

    meta = fetch_wind(tmp_path, "X", [2020, 2020], "America/Los_Angeles", SimpleNamespace(get=get))
    assert asked["tz"] == meta["tz"] == "America/Los_Angeles" and (tmp_path / "wind.csv").exists()
