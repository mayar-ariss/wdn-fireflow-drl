"""Tests for timestep coupling: step counts derive from the scenario, never a
hard-coded 24."""

from __future__ import annotations



# ---------------------------------------------------------------------------
# Eval baselines max_steps from config
# ---------------------------------------------------------------------------


class TestEvalBaselinesMaxSteps:
    """max_steps must default to None (derived from scenario), not hardcoded 24."""

    def test_md_baseline_default_none(self):
        """eval_baselines.run_episode default max_steps is None."""
        import inspect
        from scripts.eval_baselines import run_episode
        sig = inspect.signature(run_episode)
        default = sig.parameters["max_steps"].default
        assert default is None, f"max_steps default should be None, got {default}"
