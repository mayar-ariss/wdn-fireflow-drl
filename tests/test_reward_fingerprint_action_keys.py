"""The reward fingerprint must see reward knobs that live OUTSIDE `env`.

`action_space.deviation_cost` and `action_space.action_cost` subtract from the
reward (`wds/envs/continuous.py`: `reward -= action_cost * n_changed +
deviation_cost * mean|want - design|/scale`) and sit outside
`REWARD_FINGERPRINT_KEYS`, which reads the `env` block only, so they are
stamped through `REWARD_FINGERPRINT_ACTION_KEYS`. Without that, two arms
differing only in `deviation_cost` would stamp identically and the guard
would call their pairing generation-matched.

The knobs are omitted from the payload when zero/absent, so every artifact
that does not use them keeps its stamp. Both halves are pinned here: the
SEPARATION and the NON-DISTURBANCE.
"""
from __future__ import annotations

from scripts.common import (
    REWARD_FINGERPRINT_ACTION_KEYS,
    REWARD_FINGERPRINT_KEYS,
    reward_fingerprint,
)

ENV = {
    "reward_scale": 0.1,
    "step_penalty_clip": 15.0,
    "in_band_bonus_weight": 2.0,
    "fire_reward_weight": 10.0,
    "service_pressure_min_m": 25.0,
    "service_pressure_max_m": 55.0,
}


def test_deviation_cost_changes_the_fingerprint():
    """Same env, different reward: must not stamp alike."""
    r15 = reward_fingerprint(ENV, {"type": "continuous"})
    pv = reward_fingerprint(ENV, {"type": "continuous", "deviation_cost": 0.7})
    assert pv != r15


def test_action_cost_changes_the_fingerprint():
    assert reward_fingerprint(ENV, {"action_cost": 0.05}) != reward_fingerprint(ENV, {})


def test_absent_or_zero_knob_leaves_the_stamp_untouched():
    """NON-DISTURBANCE: an artifact that does not use these knobs must keep its
    stamp, or the guard cries wolf on every pairing."""
    base = reward_fingerprint(ENV)                       # env-only call signature
    assert reward_fingerprint(ENV, None) == base
    assert reward_fingerprint(ENV, {}) == base
    assert reward_fingerprint(ENV, {"type": "continuous"}) == base
    assert reward_fingerprint(ENV, {"deviation_cost": 0.0}) == base
    assert reward_fingerprint(ENV, {"action_cost": 0, "deviation_cost": None}) == base


def test_keyset_prefix_is_not_disturbed():
    """The knobs must NOT enter REWARD_FINGERPRINT_KEYS: that would change the
    keyset prefix for every stamped artifact and make all of them 'not
    comparable', which is the false-alarm failure the prefix prevents."""
    for k in REWARD_FINGERPRINT_ACTION_KEYS:
        assert k not in REWARD_FINGERPRINT_KEYS
    a = reward_fingerprint(ENV, {"deviation_cost": 0.7}).split(":")[0]
    b = reward_fingerprint(ENV).split(":")[0]
    assert a == b, "same keyset -> reported as a DIFFERENT REWARD, not as incomparable"


def test_the_difference_is_reported_as_reward_not_as_incomparable():
    """Payload differs, keyset matches: a reader must be told the rewards
    differ, which is the accurate message, rather than 'different key list'."""
    pv = reward_fingerprint(ENV, {"deviation_cost": 0.7})
    r15 = reward_fingerprint(ENV, {})
    assert pv.split(":")[0] == r15.split(":")[0]
    assert pv.split(":")[1] != r15.split(":")[1]
