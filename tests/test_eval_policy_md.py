"""Tests for multi-discrete policy evaluation pipeline."""
from __future__ import annotations

import json

from scripts.eval_policy import (
    EvalResults,
    detect_action_space_type,
)


class TestActionSpaceDetection:
    def test_detects_multi_discrete_from_action_space(self):
        run_spec = {"action_space": {"type": "multi_discrete"}}
        cfg = {}
        assert detect_action_space_type(run_spec, cfg) == "multi_discrete"

    def test_detects_multi_discrete_from_config(self):
        run_spec = {}
        cfg = {"action_space": {"type": "multi_discrete"}}
        assert detect_action_space_type(run_spec, cfg) == "multi_discrete"

    def test_detects_multi_discrete_from_dims(self):
        run_spec = {"dims": {"n_actuators": 16, "max_levels": 16}}
        cfg = {}
        assert detect_action_space_type(run_spec, cfg) == "multi_discrete"

    def test_detects_flat_by_default(self):
        run_spec = {}
        cfg = {}
        assert detect_action_space_type(run_spec, cfg) == "flat"


class TestEvalResults:
    def test_to_dict_contains_md_fields(self):
        results = EvalResults(
            n_episodes=5,
            n_steps_total=120,
            return_mean=-2.5,
            return_std=0.5,
            return_min=-3.0,
            return_max=-2.0,
            mean_actions_changed_per_step=3.5,
        )
        d = results.to_dict()
        assert "mean_actions_changed_per_step" in d
        assert d["mean_actions_changed_per_step"] == 3.5
        assert d["n_episodes"] == 5
        json.dumps(d)  # the eval JSON embeds to_dict(); it must serialise

    def test_to_dict_preserves_per_episode_returns(self):
        results = EvalResults(
            per_episode_returns=[-1.0, -2.0, -3.0],
        )
        d = results.to_dict()
        assert "per_episode_returns" in d
        assert d["per_episode_returns"] == [-1.0, -2.0, -3.0]

    def test_to_dict_empty_returns_omitted(self):
        results = EvalResults()
        d = results.to_dict()
        assert "per_episode_returns" not in d
