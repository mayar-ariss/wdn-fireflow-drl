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
    import scripts.train_ppo as train_ppo

    def _boom(*args, **kwargs):
        raise RuntimeError("update failed")

    monkeypatch.setattr(train_ppo, "ppo_update", _boom)
    cfg = copy.deepcopy(tiny_cfg)
    cfg["run"]["output_dir"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="update failed"):
        train_ppo.main(_write(cfg, tmp_path / "cfg.yaml"))
    ck = tmp_path / "smoke" / "checkpoints"
    assert not (ck / "final.pkl").exists() and not (ck / ".run_hash").exists()
