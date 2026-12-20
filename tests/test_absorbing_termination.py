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
import pytest

from conftest import burst_scenario, core_env


def _make_env(clip, fire_lps, **kw):
    env = core_env(
        "morganfield",
        service_pressure_min_m=14.0,       # 14 m service floor
        step_penalty_clip=clip, **kw,
    )
    env.reset_with_scenario(burst_scenario("test_absorbing", fire_lps))
    return env


def test_live_step_is_clipped_and_invariant_holds():
    # Hinge reward: a live step earns in [-w_b x cap, 0], so with a tiny clip
    # a deficit step clips to -C. A 30 m ceiling puts the quiet design ~12 m
    # over the band, so the clip binds without a fire.
    CLIP = 1.0
    env = _make_env(CLIP, fire_lps=0.0, service_pressure_max_m=30.0)   # no terminate_below_m
    try:
        out = env.step()
        reward, done, info = float(out[1]), bool(out[2]), out[-1]
        comps = info["reward_components"]
        assert not done
        assert abs(sum(comps.values()) - reward) < 1e-6, "component-sum invariant broken"
        assert abs(reward + CLIP) < 1e-9, (
            f"a deficit step beyond the clip must clip to -{CLIP}, got {reward}")
        assert comps["step_clip_correction"] > 0.0, "clip did not bind"
    finally:
        env.close()


def test_collapse_costs_the_remaining_horizon():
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
            out = env.step()
            reward, done, info = float(out[1]), bool(out[2]), out[-1]
            steps += 1
        assert done, "the 5000 L/s fire did not terminate the episode"
        comps = info["reward_components"]
        assert abs(sum(comps.values()) - reward) < 1e-6, "component-sum invariant broken"
        # exactly ONE absorbing charge, on whichever guard fired, of exactly C x remaining
        terminal_comps = [comps.get("pressure_invalid", 0.0),
                          comps.get("pda_convergence_failure", 0.0),
                          comps.get("early_termination", 0.0)]
        charged = [c for c in terminal_comps if c < -1.0]
        assert len(charged) == 1, f"absorbing penalty applied {len(charged)} times: {terminal_comps}"
        assert charged[0] == pytest.approx(-CLIP * (288 - steps)), (
            f"absorbing charge {charged[0]} != -C x remaining ({288 - steps} steps)")
        # the rest of the terminal step is the clipped live income, in [-C, 0]
        assert -CLIP - 1e-6 <= reward - charged[0] <= 1e-6, reward
    finally:
        env.close()

