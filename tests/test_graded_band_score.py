"""Pins for the graded band score.

The objective is collapse avoidance by keeping pressures inside the band, so the
band term is the objective and not a minor income. These tests pin that the
shipped reward is reproduced EXACTLY when the feature is off, and that no
existing artifact's fingerprint moves.
"""
from __future__ import annotations

import numpy as np
import pytest

from scripts.common import (BAND_SCORE_DEFAULT, REWARD_FINGERPRINT_BAND_KEYS,
                            REWARD_FINGERPRINT_KEYS, reward_fingerprint)


# ---------------------------------------------------------------------------
# the fingerprint must not move for anything already on disk
# ---------------------------------------------------------------------------

def test_band_keys_are_not_in_the_prefix_tuple():
    """Adding them there would re-hash the keyset and move EVERY stamp.

    ``reward_fingerprint`` hashes ``sorted(REWARD_FINGERPRINT_KEYS)`` into the
    prefix, so a key added to that tuple changes the prefix on every artifact
    ever stamped and reports every stored artifact "not comparable" -- the
    false-alarm failure the prefix exists to prevent. Same escape as
    ``REWARD_FINGERPRINT_ACTION_KEYS``.
    """
    for k in REWARD_FINGERPRINT_BAND_KEYS:
        assert k not in REWARD_FINGERPRINT_KEYS


def test_default_config_fingerprint_is_unchanged():
    """A config that never mentions the band score must hash as one naming the default."""
    env = {"reward_scale": 0.1, "in_band_bonus_weight": 2.0, "fire_reward_weight": 10.0,
           "service_pressure_min_m": 25.0, "service_pressure_max_m": 55.0,
           "terminate_below_m": 0.0, "step_penalty_clip": 15.0}
    before = reward_fingerprint(env, None)
    after = reward_fingerprint(dict(env, band_score_mode=BAND_SCORE_DEFAULT), None)
    assert before == after, "naming the default must not move the stamp"


def test_enabling_the_graded_score_moves_the_payload_not_the_keyset():
    env = {"reward_scale": 0.1, "in_band_bonus_weight": 2.0, "fire_reward_weight": 10.0}
    a = reward_fingerprint(env, None)
    b = reward_fingerprint(dict(env, band_score_mode="graded_quantile",
                                band_saturation_m=40.0, band_over_margin_m=25.0,
                                band_quantile=0.05), None)
    assert a != b, "a different reward must stamp differently"
    assert a.split(":")[0] == b.split(":")[0], "the keyset prefix must not move"


# ---------------------------------------------------------------------------
# the scorer itself
# ---------------------------------------------------------------------------

class _Scorer:
    """Minimal stand-in exercising EpanetControlEnv._band_score unbound."""

    def __init__(self, mode, sat=40.0, over=25.0, q=0.05, cap=55.0, frac=0.42):
        self.band_score_mode = mode
        self.band_saturation_m = sat
        self.band_over_margin_m = over
        self.band_quantile = q
        self.service_pressure_max_m = cap
        self.band_fraction = frac

    score = None  # bound below


@pytest.fixture(scope="module")
def scorer_cls():
    from wds.envs.epanet_control import EpanetControlEnv
    _Scorer.score = EpanetControlEnv._band_score
    return _Scorer


def test_indicator_mode_returns_the_count_fraction_untouched(scorer_cls):
    s = scorer_cls("indicator", frac=0.4242)
    assert s.score(np.array([30.0, 40.0, 50.0])) == pytest.approx(0.4242)


def test_graded_score_is_bounded_and_monotone_below_saturation(scorer_cls):
    s = scorer_cls("graded_quantile", q=0.0)          # q=0 -> the minimum
    vals = [s.score(np.full(200, p)) for p in (0.0, 10.0, 20.0, 30.0, 40.0)]
    assert vals[0] == pytest.approx(0.0)
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b > a for a, b in zip(vals, vals[1:])), "must be strictly increasing to saturation"
    assert vals[-1] == pytest.approx(1.0), "reaches 1.0 at the saturation margin"


def test_graded_score_falls_above_the_cap(scorer_cls):
    """Over-pressure must be charged, or the ceiling becomes the argmax."""
    s = scorer_cls("graded_quantile", q=0.0)
    assert s.score(np.full(200, 55.0)) == pytest.approx(1.0)
    assert s.score(np.full(200, 67.5)) == pytest.approx(0.5, abs=1e-6)
    assert s.score(np.full(200, 80.0)) == pytest.approx(0.0)


def test_graded_score_tracks_the_low_quantile_not_the_mean(scorer_cls):
    """Why not a mean: it cannot see a few-node collapse.

    A mean over hundreds of junctions washes out a signal carried by a handful;
    a low quantile does not.
    """
    s = scorer_cls("graded_quantile", q=0.05)
    healthy = np.full(200, 40.0)
    assert s.score(healthy) == pytest.approx(1.0)

    sagging = healthy.copy()
    sagging[:15] = 8.0                      # 7.5 % of nodes in trouble
    assert s.score(sagging) < 0.5, "a low quantile must register a few-node sag"
    assert float(np.mean(sagging)) > 37.0, "...which the mean pressure barely moves"


def test_empty_input_is_zero_not_a_crash(scorer_cls):
    assert scorer_cls("graded_quantile").score(np.array([])) == 0.0
