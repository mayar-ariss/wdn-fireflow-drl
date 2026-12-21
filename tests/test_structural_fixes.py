"""Structural pins.

Each test guards one structural hazard:
  1. a CRASHED run must not mark itself complete (no save_checkpoint + mark_done in `finally`;
     that `main` forwards the crash is test_training_smoke's crash test)
  2. `--config` is required, with no network default
  3. `_normalize_linear_obs` must be bounded (a 500 m isolator would read 13.0)
  4. `purge_run_dir` defeats the skip check
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.runs import purge_run_dir, should_skip
from wds.envs.epanet_control import _normalize_linear_obs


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
                               action_space="multi_discrete", provenance=None))
    assert env.closed
    assert (tmp_path / "checkpoints" / "final.pkl").exists() == final
    assert (tmp_path / "checkpoints" / ".run_hash").exists() == done


# --- 2. network scope ------------------------------------------------------
def test_config_is_required_no_network_default():
    from scripts.train_common import parse_args
    with pytest.raises(SystemExit):
        parse_args([])          # no --config -> argparse exits


# --- 3. normalization ------------------------------------------------------
def test_normalize_linear_obs_is_clipped():
    out = _normalize_linear_obs(np.array([500.0, -500.0, 45.0]), 10.0, 80.0)
    assert out.max() <= 1.0 and out.min() >= -1.0
    assert out[0] == pytest.approx(1.0)        # the 500 m isolator, 13.0 unclipped


# --- 4. purge utility ------------------------------------------------------
def test_purge_run_dir_defeats_should_skip(tmp_path):
    d = tmp_path / "runs" / "net_a" / "fake_run"
    (d / "checkpoints").mkdir(parents=True)
    (d / "checkpoints" / "final.pkl").write_bytes(b"x")
    (d / "checkpoints" / ".run_hash").write_text("deadbeef", encoding="utf-8")
    assert should_skip(d / "checkpoints", "deadbeef") is True
    info = purge_run_dir(d)
    assert info["hash_removed"] is True
    assert should_skip(d / "checkpoints", "deadbeef") is False
