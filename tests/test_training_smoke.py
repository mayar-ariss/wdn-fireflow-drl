"""The real trainer, end to end, on a 4-junction model: env -> network -> buffer ->
GAE -> PPO update -> checkpoint -> final.pkl."""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml


def _write(cfg, path):
    path.write_text(yaml.safe_dump(cfg))
    return ["--config", str(path)]


@pytest.fixture(scope="module")
def trained(tiny_cfg):
    """``(run_dir, rows)``: a finished run and every transition its buffer was given."""
    from rl.buffer import RolloutBufferMD
    from scripts.train_ppo import main

    rows, add = [], RolloutBufferMD.add

    def record(self, **kw):
        rows.append({k: np.array(v) for k, v in kw.items()})
        add(self, **kw)

    out = Path(tiny_cfg["run"]["output_dir"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RolloutBufferMD, "add", record)
        main(_write(tiny_cfg, out.parent / "cfg.yaml"))
    return out / "smoke", rows


@pytest.mark.slow
def test_trainer_runs_two_updates(trained):
    run_dir, _ = trained
    updates = [json.loads(line) for line in (run_dir / "logs" / "metrics.jsonl").read_text().splitlines()]
    assert [u["env_step"] for u in updates] == [12, 24] and all(np.isfinite(u["loss"]) for u in updates)
    ckpts = run_dir / "checkpoints"
    first, final = (pickle.loads((ckpts / n).read_bytes()) for n in ("step_12.pkl", "final.pkl"))
    assert final["env_step"] == 24 and (ckpts / ".run_hash").exists()
    from scripts.provenance import git_state
    assert json.loads((run_dir / "run_spec.json").read_text())["code"] == git_state()
    # the rate follows env steps: full in the first phase, half after half the budget
    assert [float(c["opt_state"].hyperparams["learning_rate"]) for c in (first, final)] == pytest.approx([3e-4, 1.5e-4])
    a, b = (jax.tree_util.tree_leaves(c["params"]) for c in (first, final))
    assert all(np.isfinite(x).all() for x in b) and any((x != y).any() for x, y in zip(a, b))


@pytest.mark.slow
def test_the_buffer_holds_what_the_envs_returned(trained, tiny_cfg):
    """Replay the recorded actions in fresh envs: a reset that pairs a new day's
    observation with the old day's mask, or shifts a reward, trains without an error."""
    from scripts.train_common import ScenarioCursor
    from wds.envs.env import make_env
    from wds.scenarios.library import load_scenarios

    _, rows = trained
    cursor = ScenarioCursor(load_scenarios(tiny_cfg["scenarios"]["train_path"]), seed=tiny_cfg["seed"])
    envs = [make_env(tiny_cfg) for _ in range(2)]
    state = [env.reset(options=o) for env, o in zip(envs, cursor.next_options(2))]
    lone_reset = mask_changed = False
    for row in rows:
        done = []
        for i, env in enumerate(envs):
            np.testing.assert_array_equal(row["obs"][i], state[i][0])
            np.testing.assert_array_equal(row["mask"][i], state[i][1]["action_mask"])
            obs, reward, terminated, truncated, info = env.step(row["action"][i])
            state[i] = (obs, info)
            done.append(terminated or truncated)
            assert bool(row["done"][i]) == done[i] and row["reward"][i] == pytest.approx(reward)
        lone_reset |= sum(done) == 1
        for i in np.flatnonzero(done):
            old = state[i][1]["action_mask"]
            state[i] = envs[i].reset(options=cursor.next_options(1)[0])
            mask_changed |= bool((old != state[i][1]["action_mask"]).any())
    for env in envs:
        env.close()
    assert lone_reset and mask_changed, "the run never reached the case this test is for"


@pytest.mark.slow
def test_a_crashed_run_is_not_marked_complete(tiny_cfg, tmp_path, monkeypatch):
    import rl.ppo
    from scripts import train_ppo

    def _boom(*args, **kwargs):
        raise RuntimeError("update failed")

    monkeypatch.setattr(rl.ppo, "ppo_update", _boom)
    cfg = copy.deepcopy(tiny_cfg)
    cfg["run"]["output_dir"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="update failed"):
        train_ppo.main(_write(cfg, tmp_path / "cfg.yaml"))
    ck = tmp_path / "smoke" / "checkpoints"
    assert not (ck / "final.pkl").exists() and not (ck / ".run_hash").exists()


@pytest.mark.slow
def test_a_policy_is_compared_with_both_baselines_and_across_seeds(trained, tiny_cfg, tmp_path, capsys):
    """train -> bars -> evaluation -> seed summary, on the run above."""
    from scripts import eval_baselines, eval_policy
    from scripts.analysis.run_health import paired_evals
    from scripts.analysis.seed_summary import summarise
    from scripts.paired_stats import headline, verdict_line
    from wds.envs.catalog import MultiDiscreteActionCatalog

    run_dir, _ = trained
    eval_baselines.main([*_write(tiny_cfg, tmp_path / "cfg.yaml"), "--output-dir", str(tmp_path), "--num-workers", "1"])
    bar = tmp_path / "baseline_results_md_full.json"
    rows = {name: p["episode_details"] for name, p in json.loads(bar.read_text())["policies"].items()}
    assert {n: r[0]["actuators_changed_per_step"] for n, r in rows.items()} == {
        "do_nothing": 0.0, "static_posture": 0.5, "max_pumps_valves": 0.5}      # 2 actuators, once in 4 steps

    done = run_dir / "checkpoints" / ".run_hash"
    done.rename(tmp_path / "done")                              # an interrupted run: final.pkl, not marked done
    eval_policy.main(["--run-dir", str(run_dir), "--baseline", str(bar), "--num-workers", "1"])
    unfinished = json.loads((run_dir / "eval_md_eval.json").read_text())
    assert "did not finish training" in capsys.readouterr().out and unfinished["training_finished"] is False
    (tmp_path / "done").rename(done)
    eval_policy.main(["--run-dir", str(run_dir), "--baseline", str(bar), "--num-workers", "2"])      # re-scored, not a cache hit
    ev, printed = json.loads((run_dir / "eval_md_eval.json").read_text()), capsys.readouterr().out
    assert ev["training_finished"] is True and "did not finish" not in printed
    assert ev["per_episode"] == unfinished["per_episode"]                      # 2 workers, 1 worker: same rows, same order

    # the health table reads the checkpoint chosen on val too, and states the same verdict
    chosen = {**ev, "checkpoint": "checkpoints/step_12.pkl", "checkpoint_env_step": 12}
    (run_dir / "eval_md_eval_12.json").write_text(json.dumps(chosen))
    evals = paired_evals(run_dir)
    assert [(e["checkpoint"], e["env_step"]) for e in evals] == [("step_12.pkl", 12), ("final.pkl", 24)]
    assert verdict_line(evals[1]) == verdict_line(headline(ev["paired_vs_do_nothing"])) and verdict_line(evals[1]) in printed

    ret = {str(r["scenario_id"]): r["episode_return"] for r in ev["per_episode"]}
    for name in ("do_nothing", "static_posture"):
        block = ev[f"paired_vs_{name}"]
        assert block["clean"]["n_paired"] == 6 and block["warnings"] == []
        assert block["clean"]["delta_mean"] == pytest.approx(
            np.mean([ret[r["scenario_id"]] - r["episode_return"] for r in rows[name]]))

    # the posture's level: 5 m below the 20 m design
    from wds.envs.catalog import make_posture_action
    catalog = MultiDiscreteActionCatalog.from_json(tiny_cfg["action_space"]["catalog_path"])
    a = make_posture_action(catalog, tiny_cfg["env"]["inp_path"], -5.0)
    assert dict(zip(catalog.actuator_ids, catalog.values[range(2), a])) == pytest.approx({"P": 1.0, "V": 15.0})

    # two more "seeds": the same run with its result shifted by +1 and +2
    files = [run_dir / "eval_md_eval.json"]
    for k in (1, 2):
        d = tmp_path / f"seed{k}"
        d.mkdir()
        spec, doc = json.loads((run_dir / "run_spec.json").read_text()), copy.deepcopy(ev)
        spec["config"]["seed"] = spec["config"]["collection"]["scenario_seed"] = 100 + k
        doc["run_dir"] = str(d)
        doc["paired_vs_static_posture"]["clean"]["delta_mean"] += k
        (d / "run_spec.json").write_text(json.dumps(spec))
        files.append(d / "eval_md_eval.json")
        files[-1].write_text(json.dumps(doc))
    got, base = summarise(files)["static_posture"]["return"], ev["paired_vs_static_posture"]["clean"]["delta_mean"]
    assert got["mean"] == pytest.approx(base + 1.0)
    assert got["ci_high"] - got["mean"] == pytest.approx(4.3027 / 3 ** 0.5, rel=1e-4)      # t(0.975, df 2), sd 1
    good = files[2].read_text()
    files[2].write_text(json.dumps({**json.loads(good), "training_finished": False}))
    with pytest.raises(ValueError, match="did not finish"):
        summarise(files)
    files[2].write_text(good)
    with pytest.raises(ValueError, match="one per seed"):
        summarise([files[0], files[0]])
    spec["config"]["ppo"]["entropy_coef"] = 0.5
    (tmp_path / "seed2" / "run_spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=r"more than the seed: \['ppo'\]"):
        summarise(files)


@pytest.mark.slow
def test_the_checkpoint_is_chosen_on_val(trained, tiny_cfg, monkeypatch):
    import shutil

    from scripts import eval_policy, select_checkpoint

    run_dir, _ = trained
    shutil.copy(tiny_cfg["scenarios"]["eval_path"], tiny_cfg["scenarios"]["val_path"])
    pick = lambda: json.loads((run_dir / "chosen_checkpoint.json").read_text())       # noqa: E731
    select_checkpoint.main(["--run-dir", str(run_dir), "--num-workers", "1"])
    scored = {s["checkpoint"]: s["band_deficit_horizon"] for s in pick()["scores"]}
    for name, file in (("step_12.pkl", "eval_md_val_12.json"), ("final.pkl", "eval_md_val.json")):
        rows = json.loads((run_dir / file).read_text())["per_episode"]
        assert len(rows) == 6 and scored[name] == pytest.approx(np.mean([r["band_deficit_horizon"] for r in rows]))

    # the lowest wins, and of two equal ones the earlier; a higher return does not count
    deficit = {"step_12.pkl": 2.0, "step_24.pkl": 1.0, "final.pkl": 1.0}

    def fake(argv):
        name, out = argv[argv.index("--checkpoint") + 1], run_dir / "fake.json"
        out.write_text(json.dumps({"checkpoint_env_step": 12 if "12" in name else 24 + (name == "final.pkl"),
                                   "per_episode": [{"band_deficit_horizon": deficit[name], "episode_return": deficit[name]}],
                                   "scenario_corpus_hash": "h", "training_finished": True}))
        return out

    monkeypatch.setattr(eval_policy, "main", fake)
    select_checkpoint.main(["--run-dir", str(run_dir), "--checkpoints", "final.pkl,step_12.pkl,step_24.pkl"])
    assert pick()["chosen"] == "step_24.pkl"


def test_the_mechanism_table_keeps_two_networks_apart(tmp_path, capsys):
    from scripts.analysis.run_health import main

    for net, ev in (("a", 0.25), ("b", 0.75)):               # the same run name in both
        logs = tmp_path / net / "arm_s1" / "logs"
        logs.mkdir(parents=True)
        (logs / "metrics.jsonl").write_text("".join(json.dumps({
            "env_step": i, "episode_return_mean": -abs(i - 3.0), "episode_length_mean": 4, "clip_fraction": 0.1,
            "approx_kl": 0.01, "entropy_joint": 1.0, "explained_variance": ev, "value_std": 1.0}) + "\n" for i in range(8)))
    assert main(["--run-glob", str(tmp_path / "*" / "*"), "--min-steps", "0", "--mechanism"]) == 0
    table = capsys.readouterr().out.split("EV pre/post")[1]
    assert "0.25/ 0.25" in table and "0.75/ 0.75" in table
