"""Tests for timestep coupling.

Verifies identical behavior at dt=60 and correct scaling to sub-hourly
timesteps (dt=15, dt=30).
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Fire temporal profile time scaling
# ---------------------------------------------------------------------------


class TestFireProfileTimeScaling:
    """3-phase fire temporal profile (ramp-up / sustained / knockdown).

    Constants: FIRE_RAMP_UP_HOURS = 0.5, FIRE_KNOCKDOWN_HOURS = 1.0,
               FIRE_KNOCKDOWN_END_MULT = 0.3.
    """

    @staticmethod
    def _get_fire_mult(rel_step: int, duration: int, sph: int) -> float:
        from scripts.data.generate_scenarios import _fire_mult_at_step
        return _fire_mult_at_step(rel_step, duration, sph)

    def test_fire_profile_4h_normal_case(self):
        """4h duration at dt=5min (sph=12): ramp 0→1 over 0.5h, sustained 1.0,
        knockdown 1→0.3 over last 1h."""
        sph = 12
        duration = 48  # 4h at dt=5min

        # t=0 (rel_step=0): ramp start → 0.0
        assert self._get_fire_mult(0, duration, sph) == pytest.approx(0.0)
        # t=0.5h (rel_step=6): ramp complete → 1.0 (sustained starts here)
        assert self._get_fire_mult(6, duration, sph) == pytest.approx(1.0)
        # t=3h (rel_step=36): knockdown just starting → 1.0
        assert self._get_fire_mult(36, duration, sph) == pytest.approx(1.0)
        # t=3.5h (rel_step=42): midpoint of knockdown → 1.0 - 0.5*(1-0.3) = 0.65
        assert self._get_fire_mult(42, duration, sph) == pytest.approx(0.65)
        # Last active step (rel_step=47, t≈3.917h): approaching the 0.3 endpoint
        # t=3.917h, frac = (3.917 - 3.0) / 1.0 = 0.917, mult = 1 - 0.917*0.7 ≈ 0.358
        assert self._get_fire_mult(47, duration, sph) == pytest.approx(0.358, abs=0.01)
        # rel_step == duration: out of burst, returns 0.0
        assert self._get_fire_mult(48, duration, sph) == 0.0

    def test_fire_profile_short_1h_knockdown_priority(self):
        """1h duration at dt=5min: shorter than ramp+knockdown (1.5h).
        Knockdown gets allocated first: knockdown=0.5h, ramp=0.5h, no sustained.
        Fire actually fires (sum of multipliers > 0)."""
        sph = 12
        duration = 12  # 1h
        mults = [self._get_fire_mult(s, duration, sph) for s in range(duration)]
        assert sum(mults) > 0.0, "1h fire should have nonzero integrated demand"
        # knockdown_h = min(1.0, 0.5) = 0.5; ramp_h = 1.0 - 0.5 = 0.5
        # t=0 → ramp start: 0.0
        assert mults[0] == pytest.approx(0.0)
        # t=0.5h (rel_step=6): exactly at knockdown_start_h=0.5, frac=0 → 1.0
        assert mults[6] == pytest.approx(1.0)
        # Last step rel_step=11, t=11/12≈0.917: frac=(0.917-0.5)/0.5≈0.833
        # mult = 1 - 0.833*0.7 ≈ 0.417
        assert mults[11] == pytest.approx(0.417, abs=0.02)

    def test_fire_profile_0_3h_pure_triangle(self):
        """Events shorter than ramp-up (0.5h) collapse to a pure triangle with
        peak at midpoint."""
        sph = 12
        duration = 5  # ~0.417h (still < 0.5h → triangle)
        mults = [self._get_fire_mult(s, duration, sph) for s in range(duration)]
        # duration_h = 5/12 ≈ 0.417, mid = 0.208
        # Expected: 0.0, ~0.4, ~0.8, ~0.86, ~0.58 (rise to peak near rel_step=2, fall to ~0.3)
        assert mults[0] == pytest.approx(0.0)
        # Peak should be near the middle of the array (rel_step=2 here)
        peak_idx = mults.index(max(mults))
        assert 1 <= peak_idx <= 3, f"peak at rel_step={peak_idx}, expected near midpoint"
        # Last step should be on the descent (< peak)
        assert mults[-1] < max(mults)

    def test_fire_profile_beyond_duration(self):
        """rel_step >= duration returns 0.0."""
        assert self._get_fire_mult(48, 48, 12) == 0.0
        assert self._get_fire_mult(10, 10, 1) == 0.0

    def test_fire_profile_dt_equivalence(self):
        """Fire profile at t=1h (inside the sustained phase for a 4h event)
        is the same regardless of dt_minutes."""
        # 4h event at dt=5min → sph=12, duration=48, rel_step=12 is t=1h
        a = self._get_fire_mult(12, 48, 12)
        # 4h event at dt=60min → sph=1, duration=4, rel_step=1 is t=1h
        b = self._get_fire_mult(1, 4, 1)
        assert a == pytest.approx(1.0)
        assert b == pytest.approx(1.0)

    def test_fire_profile_monotonic_ramp_and_knockdown(self):
        """Ramp is non-decreasing on [0, 0.5h); knockdown is non-increasing on
        [duration-1h, duration). Catches linear-interp regressions."""
        sph = 12
        duration = 48  # 4h
        # Ramp region (rel_step 0..6): non-decreasing
        ramp_vals = [self._get_fire_mult(s, duration, sph) for s in range(7)]
        for i in range(1, len(ramp_vals)):
            assert ramp_vals[i] >= ramp_vals[i - 1] - 1e-9
        # Knockdown region (rel_step 36..47): non-increasing
        kd_vals = [self._get_fire_mult(s, duration, sph) for s in range(36, 48)]
        for i in range(1, len(kd_vals)):
            assert kd_vals[i] <= kd_vals[i - 1] + 1e-9

    def test_phase_constants_exposed(self):
        """Constants must be importable at module level (tunable without
        hunting through function bodies)."""
        from scripts.data.generate_scenarios import (
            FIRE_RAMP_UP_HOURS,
            FIRE_KNOCKDOWN_HOURS,
            FIRE_KNOCKDOWN_END_MULT,
        )
        assert FIRE_RAMP_UP_HOURS == 0.5
        assert FIRE_KNOCKDOWN_HOURS == 1.0
        assert FIRE_KNOCKDOWN_END_MULT == 0.3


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
