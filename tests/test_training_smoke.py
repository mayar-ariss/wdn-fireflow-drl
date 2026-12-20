"""End-to-end smoke run of the real trainer on the shipped morganfield model, one
tiny run per action space: env -> network -> buffer -> GAE -> PPO update ->
checkpoint (and, continuous only, the greedy probe) -> final.pkl. A crashed run
must leave no final.pkl and no .run_hash, or the re-run would skip it as done.
"""
from __future__ import annotations

import json
import pickle

import jax
import numpy as np
import pytest
import yaml

from scripts import ROOT
from scripts.common import load_config

CONFIGS = ROOT / "data" / "networks" / "morganfield" / "configs"


def _tiny_config(tmp_path, cfg_name):
    """``cfg_name`` shrunk to two PPO updates of 2 envs x 4 steps, written to tmp_path."""
    cfg = load_config(CONFIGS / cfg_name)
    cfg["run"] = {"name": "smoke", "output_dir": str(tmp_path)}
    cfg["ppo"].update(rollout_steps=4, minibatch_size=4, n_epochs=1)
    cfg["collection"].update(num_envs=2, max_env_steps=16)
    cfg["checkpoint"] = {"every_env_steps": 8, "probe_scenarios": 1}
    cfg.pop("scenario_sampling", None)  # its labels are built on the server
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return cfg, tmp_path / "cfg.yaml"


@pytest.mark.slow
@pytest.mark.parametrize("cfg_name", ["h1_bar.yaml", "h1_smoke.yaml"])
def test_trainer_runs_two_updates(tmp_path, cfg_name):
    from scripts.train_ppo import main

    cfg, path = _tiny_config(tmp_path, cfg_name)
    main(["--config", str(path)])

    run_dir = tmp_path / "smoke"
    rows = [json.loads(line) for line in (run_dir / "logs" / "metrics.jsonl").read_text().splitlines()]
    updates = [r for r in rows if "loss" in r]
    assert len(updates) == 2 and all(np.isfinite(r["loss"]) for r in updates)
    assert updates[0]["action_space"] == cfg["action_space"]["type"]
    if cfg["action_space"]["type"] == "continuous":
        # the trainer only logs a warning when the probe raises
        assert any("probe_return_mean" in r for r in rows), "the greedy probe never logged a row"
    final = pickle.loads((run_dir / "checkpoints" / "final.pkl").read_bytes())
    assert final["env_step"] == 16
    assert all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(final["params"]))


@pytest.mark.slow
def test_a_crashed_run_is_not_marked_complete(tmp_path, monkeypatch):
    import scripts.train_ppo as train_ppo

    def _boom(*args, **kwargs):
        raise RuntimeError("update failed")

    monkeypatch.setattr(train_ppo, "ppo_update", _boom)
    _, path = _tiny_config(tmp_path, "h1_bar.yaml")
    with pytest.raises(RuntimeError, match="update failed"):
        train_ppo.main(["--config", str(path)])
    ck = tmp_path / "smoke" / "checkpoints"
    assert not (ck / "final.pkl").exists() and not (ck / ".run_hash").exists()
