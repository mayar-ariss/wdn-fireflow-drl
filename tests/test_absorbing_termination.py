"""Absorbing-state reward mode: dying can never be cheaper than surviving.

If a live step in a collapsed network can cost more than an early exit, a
policy learns to collapse the solver and leave, and episode return then rewards
dying early.

With ``step_penalty_clip = C``:
  * the live per-step reward is clipped to [-C, +C];
  * EVERY early termination (pressure_invalid, PDA failure, floor) costs
    exactly -C x remaining steps — terminating is identical to spending the rest
    of the horizon at the worst representable state;
  * the reward_components invariant (sum == reward) still holds.
"""
from pathlib import Path

import pytest

from conftest import burst_scenario, core_env


def _make_env(clip, fire_lps, **kw):
    env = core_env(
        "morganfield",
        service_pressure_min_m=14.0,       # 14 m service floor
        initial_actuation_mode="fixed", initial_tank_mode="full",
        step_penalty_clip=clip, **kw,
    )
    env.reset_with_scenario(burst_scenario("test_absorbing", fire_lps))
    return env


def test_live_step_is_clipped_and_invariant_holds():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    # Income reward: a live step earns in [0, w_b + w_f], so with a tiny
    # clip the LIVE reward clips POSITIVE (+C); guard exits still charge the
    # absorbing penalty.
    CLIP = 1.0
    env = _make_env(CLIP, fire_lps=60.0)         # no terminate_below_m
    try:
        out = env.step(0)
        reward, done, info = float(out[1]), bool(out[2]), out[-1]
        comps = info["reward_components"]
        assert abs(sum(comps.values()) - reward) < 1e-6, "component-sum invariant broken"
        if not done:
            assert abs(reward - CLIP) < 1e-9, (
                f"an income step above the clip must clip to +{CLIP}, got {reward}")
            assert comps["step_clip_correction"] < 0.0, "clip did not bind"
        else:
            remaining = 288 - 1
            assert reward <= -CLIP * remaining + CLIP, (
                f"guard-terminated step {reward} did not carry the absorbing charge")
    finally:
        env.close()


def test_collapse_costs_the_remaining_horizon():
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    CLIP = 25.0
    # 5000 L/s at one junction collapses the network immediately, whichever
    # guard fires first (pressure_invalid / PDA failure / floor termination).
    # Under PDA the 5000 L/s draw floors service pressure at ~0.19 m without
    # crossing below zero on the shipped morganfield design, so the gate sits
    # at 1.0 m: what is under test is the absorbing charge on ANY early exit,
    # not the threshold itself.
    env = _make_env(CLIP, fire_lps=5000.0, terminate_below_m=1.0)
    try:
        done, steps, reward = False, 0, 0.0
        while not done and steps < 5:
            out = env.step(0)
            reward, done, info = float(out[1]), bool(out[2]), out[-1]
            steps += 1
        assert done, "the 5000 L/s fire did not terminate the episode"
        comps = info["reward_components"]
        assert abs(sum(comps.values()) - reward) < 1e-6, "component-sum invariant broken"
        remaining = 288 - steps
        expected_floor = -CLIP * (remaining + 1)   # absorbing penalty alone
        # The terminal step = clipped live income (in [-C, +C]) + absorbing
        # penalty: within one clip-unit either side of -C x remaining.
        assert reward <= -CLIP * remaining + CLIP + 1e-6, (
            f"terminal reward {reward} cheaper than -C x remaining + C")
        assert reward >= expected_floor - CLIP - 1e-6, (
            f"terminal reward {reward} below the absorbing floor {expected_floor} - C")
        # exactly ONE absorbing charge, on whichever guard fired
        terminal_comps = [comps.get("pressure_invalid", 0.0),
                          comps.get("pda_convergence_failure", 0.0),
                          comps.get("early_termination", 0.0),
                          comps.get("terminate_tank", 0.0)]
        charged = [c for c in terminal_comps if c < -1.0]
        assert len(charged) == 1, f"absorbing penalty applied {len(charged)} times: {terminal_comps}"
        print(f"collapse at step {steps}: terminal reward {reward:.1f} "
              f"(absorbing floor {expected_floor:.1f}), reason {info.get('termination_reason')}")
    finally:
        env.close()


def test_dying_never_beats_surviving():
    """The return of an instant collapse must be <= any survivable trajectory's."""
    if not Path("data/networks/morganfield/specs/action_catalog.json").exists():
        pytest.skip("morganfield specs not generated")
    CLIP = 25.0
    # collapse return
    # Under PDA the 5000 L/s draw floors service pressure at ~0.19 m without
    # crossing below zero on the shipped morganfield design, so the gate sits
    # at 1.0 m: what is under test is the absorbing charge on ANY early exit,
    # not the threshold itself.
    env = _make_env(CLIP, fire_lps=5000.0, terminate_below_m=1.0)
    try:
        total_dead, done, steps = 0.0, False, 0
        while not done and steps < 10:
            out = env.step(0)
            total_dead += float(out[1]); done = bool(out[2]); steps += 1
    finally:
        env.close()
    # Income reward: terminating charges -C x remaining while continuing is
    # bounded below by -C per step, so death never strictly beats the worst
    # continuation. Episode-level: a collapsing trajectory (few live income
    # steps + the absorbing charge) stays deeply negative.
    absorbing_floor = -CLIP * (288 - steps)
    assert total_dead <= absorbing_floor + CLIP * steps + 1e-6, (
        "dead return %.1f above absorbing floor %.1f + %.1f live income"
        % (total_dead, absorbing_floor, CLIP * steps))
    assert total_dead < 0, "a collapsed episode must not profit: %.1f" % total_dead
