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


def test_a_failed_stress_test_exits_with_an_error(tiny_cfg, tmp_path, monkeypatch):
    from scripts.validation import convergence_stress_test as st

    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(tiny_cfg))
    monkeypatch.setattr(st, "runs_dir_for_config", lambda cfg: tmp_path / "net")
    argv = ["--config", str(tmp_path / "cfg.yaml"), "--n", "2"]
    assert st.main(argv) == 0
    monkeypatch.setattr(st, "run_episode", lambda env, spec, rng: {"scenario_id": "s", "converged": False, "error": "x"})
    assert st.main(argv) == 1
    assert json.loads((tmp_path / "net" / "stress_test_results.json").read_text())["n_errors"] == 2


@pytest.fixture
def corpus_config(tmp_path, monkeypatch):
    """The template filled in for the 4-junction model on a grass square, and a runner of the generator."""
    import wntr

    from scripts import ROOT
    from scripts.data import generate_scenarios as gs
    from tests.test_derived_specs import _model
    from wds.fire.landscape import Landscape

    wn, n = _model(), 60
    for k, name in enumerate(wn.node_name_list):
        wn.get_node(name).coordinates = (4000.0 + 200.0 * k, 4000.0)          # feet; the square is 2.4 km
    wntr.network.write_inpfile(wn, str(tmp_path / "m.inp"))
    grass, flat, hours = np.full((n, n), 102), np.zeros((n, n)), np.arange(24 * 5) + 400_000 * 24
    land = Landscape(grass, flat, flat - 1, 40.0, 0.0, n * 40.0,
                     wind_obs=np.c_[hours, np.full(hours.size, 3.0), np.full(hours.size, 180.0)])
    monkeypatch.setattr(gs, "_landscape", lambda net_dir, lc: land)
    cfg = yaml.safe_load((ROOT / "templates" / "scenario_config.yaml").read_text())
    cfg.update(inp_path=str(tmp_path / "m.inp"), episode={"dt_minutes": 5, "horizon_steps": 288})
    cfg["generation"].update(n_train=5, n_val=1, n_eval=1, n_stress=1)
    cfg["fire"]["chain"]["damage"]["service_connections"] = 100
    cfg["fire"]["chain"]["response"]["engines"] = [2, 4]
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(cfg))

    def run(out, workers):
        monkeypatch.setattr("sys.argv", ["generate_scenarios.py", "--config", str(tmp_path / "s.yaml"),
                                         "--output-dir", str(tmp_path / out), "--workers", str(workers)])
        gs.main()
        return tmp_path / out

    return run


@pytest.mark.slow
def test_a_corpus_is_the_same_on_any_number_of_workers(corpus_config):
    from wds.scenarios.library import load_scenarios, load_stamped, scenario_list_hash

    one, two = corpus_config("one", 1), corpus_config("two", 2)
    ids = []
    for split, n in (("train", 5), ("val", 1), ("eval", 1), ("stress", 1)):
        specs = load_scenarios(one / split)
        assert len(specs) == n and all(s.fire["bursts"] for s in specs)
        ids += [s.seed for s in specs]
        for name in ("scenarios.jsonl", "fire_manifest.csv", "scenario_severity.json"):
            assert (one / split / name).read_bytes() == (two / split / name).read_bytes()
        assert len(load_stamped(one / split / "scenario_severity.json", scenario_list_hash(specs))["scenarios"]) == n
    assert len(set(ids)) == 8                      # no split repeats another's fires


@pytest.mark.slow
def test_the_fire_dashboard_replays_a_corpus_and_refuses_a_misspelled_split(corpus_config, tmp_path, monkeypatch, capsys):
    from concurrent.futures import ThreadPoolExecutor

    import rasterio

    from figures.fire_dashboard import make_dashboard as md
    from scripts.data import generate_scenarios as gs

    corpus = corpus_config("corpus", 1)
    cfg = yaml.safe_load((tmp_path / "s.yaml").read_text())
    folder = tmp_path / cfg["fire"]["chain"]["landscape"]["dir"]
    folder.mkdir()
    with rasterio.open(folder / "worldcover.tif", "w", driver="GTiff", height=60, width=60, count=1, dtype="uint8",
                       transform=rasterio.Affine(40, 0, 0, 0, -40, 2400)) as dst:
        dst.write(np.full((1, 60, 60), 30, np.uint8))         # WorldCover's grass
    monkeypatch.setattr(md, "_landscape", gs._landscape)
    monkeypatch.setattr(md, "ProcessPoolExecutor", ThreadPoolExecutor)      # a new process would lose the fake landscape

    def page(splits):
        monkeypatch.setattr("sys.argv", ["make_dashboard.py", "--config", str(tmp_path / "s.yaml"), "--scenarios", str(corpus),
                                         "--splits", splits, "--out", str(tmp_path / "page"), "--workers", "1"])
        md.main()

    page("eval,stress")
    text = (tmp_path / "page" / "fires.js").read_text()
    data = json.loads(text.removeprefix("window.FIRES=").removesuffix(";\n"))
    assert {k: len(v) for k, v in data["splits"].items()} == {"eval": 1, "stress": 1}
    assert all(len(row) == len(data["cols"]) for rows in data["splits"].values() for row in rows)
    assert (tmp_path / "page" / "index.html").exists()
    (corpus / "val" / "scenarios.jsonl").unlink()
    for splits, message in (("eval,stres", "unknown ['stres']"), ("val", "no scenarios.jsonl")):
        with pytest.raises(SystemExit):
            page(splits)
        assert message in capsys.readouterr().err


def test_a_pruned_level_leaves_the_catalog_with_one_hash(tiny_cfg, tmp_path):
    """The file and the reloaded catalog no longer hold the pruned value."""
    from wds.envs.catalog import MultiDiscreteActionCatalog

    catalog = MultiDiscreteActionCatalog.from_json(tiny_cfg["action_space"]["catalog_path"])
    whole = catalog.hash()
    catalog.valid_mask[1, 2] = False
    (tmp_path / "cat.json").write_text(json.dumps(catalog.to_catalog_json()))
    assert MultiDiscreteActionCatalog.from_json(str(tmp_path / "cat.json")).hash() == catalog.hash() != whole


def test_the_sweep_pairs_each_arm_with_the_base(tmp_path, monkeypatch):
    """3 of 4 days survive in the base arm, 1 of 4 with 3 engines: collapse is up by a half."""
    import pandas as pd

    from scripts import ROOT
    from scripts.validation import scenario_sensitivity as sweep

    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        if "eval_baselines.py" in cmd[1]:
            out = sweep.Path(cmd[cmd.index("--output-dir") + 1])
            out.mkdir()
            alive = 3 if out.name == "dn_base" else 1
            rows = [{"scenario_id": f"s{i}", "termination_reason": "horizon" if i < alive else "terminate_below_m",
                     "convergence_failure": False, "survived": i < alive, "zero_violation_day": False} for i in range(4)]
            (out / "baseline_results_md_full.json").write_text(
                json.dumps({"policies": {"do_nothing": {"episode_details": rows}}}))

    monkeypatch.setattr(sweep.subprocess, "run", fake)
    monkeypatch.setattr(sweep, "load_config", lambda p: yaml.safe_load((ROOT / "templates" / "scenario_config.yaml").read_text()))
    assert sweep.main(["--network", "n", "--config", "c.yaml", "--out", str(tmp_path), "--n", "4",
                       "--arms", "engines_3", "--workers", "3"]) == 0
    assert len(calls) == 4 and all(c[c.index("--workers" if "generate" in c[1] else "--num-workers") + 1] == "3" for c in calls)
    t = pd.read_csv(tmp_path / "sensitivity.csv").set_index("arm")
    assert t.d_collapse.to_dict() == {"base": 0.0, "engines_3": 0.5}
    over = yaml.safe_load((tmp_path / "engines_3.yaml").read_text())["generation"]
    assert over["stress_overrides"] == {"chain": {"response": {"engines": [3, 3]}}} and over["n_train"] == 0
