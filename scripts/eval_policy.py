#!/usr/bin/env python3
"""Evaluate a trained PPO policy, multi-discrete or continuous, on a scenario set.

The track comes from ``action_space.type`` in ``run_spec.json`` or the config.
Multi-discrete: rebuilds the network through the same
``rl.model_factory.build_actor_critic_md`` the trainer used and runs the greedy
policy (per-head argmax under the action mask) through
:class:`wds.envs.env.WDSEnv`. Continuous: rebuilds through
``rl.model_factory.build_actor_critic_cont`` and runs the Gaussian mean through
``wds.envs.continuous.make_continuous_env``. Either way it loads a checkpoint
and scores every scenario of the chosen set.

Usage:
    python scripts/eval_policy.py --run-dir runs/<net>/<run_name>              # all scenarios
    python scripts/eval_policy.py --run-dir runs/<net>/<run_name> --scenario-set stress

Writes ``<run_dir>/eval_md_<scenario_set>.json`` (the layout
``figures/rl/make_rl_figures.py`` reads).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root first on sys.path

import argparse
import hashlib
import json
import math
import pickle
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from scripts import ROOT
from scripts.common import (
    NETWORK, _assert_pinned_network, _guard_network_path, compute_input_hash,
    configure_logging, mark_done, network_name_from_config, resolve_checkpoint,
    design_fingerprint, design_mismatch, resolve_scenario_path, resolve_spec_dir,
    reward_fingerprint, should_skip, code_fingerprint, code_mismatch,
    training_provenance, provenance_drift,
    eval_stack_files
)

#: Source whose content defines what an eval artifact CONTAINS. Stamped, never
#: put in the cache key -- see `code_fingerprint`. It MUST be the shared
#: `eval_stack_files()` tuple and not this script alone: the baseline this is
#: compared against is stamped by eval_baselines.py, so a per-script surface
#: would never match and the warning would fire on every pairing.
_CODE_FILES = eval_stack_files()


# =============================================================================
# Results
# =============================================================================


@dataclass
class EvalResults:
    """Aggregate evaluation metrics for one scenario set."""

    n_episodes: int = 0
    n_steps_total: int = 0
    return_mean: float = float("nan")
    return_std: float = float("nan")
    return_min: float = float("nan")
    return_max: float = float("nan")
    pressure_violation_rate: float = 0.0
    worst_pressure_m: float = float("nan")
    mean_min_pressure_m: float = float("nan")
    fire_delivery_ratio: float = float("nan")
    fire_episodes_with_demand: int = 0
    tank_min_level_frac: float = float("nan")
    tank_critical_rate: float = 0.0
    mean_actions_changed_per_step: float = float("nan")
    mean_leakage_penalty: float = 0.0
    mean_smoothness_penalty: float = 0.0
    length_mean: float = float("nan")
    per_episode_returns: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "n_episodes": self.n_episodes,
            "n_steps_total": self.n_steps_total,
            "return_mean": self.return_mean,
            "return_std": self.return_std,
            "return_min": self.return_min,
            "return_max": self.return_max,
            "pressure_violation_rate": self.pressure_violation_rate,
            "worst_pressure_m": self.worst_pressure_m,
            "mean_min_pressure_m": self.mean_min_pressure_m,
            "fire_delivery_ratio": self.fire_delivery_ratio,
            "fire_episodes_with_demand": self.fire_episodes_with_demand,
            "tank_min_level_frac": self.tank_min_level_frac,
            "tank_critical_rate": self.tank_critical_rate,
            "mean_leakage_penalty": self.mean_leakage_penalty,
            "mean_smoothness_penalty": self.mean_smoothness_penalty,
            "length_mean": self.length_mean,
        }
        if not math.isnan(self.mean_actions_changed_per_step):
            d["mean_actions_changed_per_step"] = self.mean_actions_changed_per_step
        if self.per_episode_returns:
            d["per_episode_returns"] = self.per_episode_returns
        return d


@dataclass
class EpisodeTracker:
    """Per-step metric accumulation for one evaluation episode."""

    ep_return: float = 0.0
    ep_len: int = 0
    violation_steps: int = 0
    min_pressure: float = float("inf")
    tank_min_frac: float = 1.0
    fire_ratios: List[float] = field(default_factory=list)
    band_fractions: List[float] = field(default_factory=list)
    band_quiet: List[float] = field(default_factory=list)
    termination_reason: str = ""
    # objective endpoints: the demand-weighted band deficit per step
    # (metres, >= 0), the cap a dead step is scored at, and the horizon.
    deficits: List[float] = field(default_factory=list)
    hinge_cap_m: float = 25.0
    horizon: int = 288

    def record_step(self, reward: float, info: dict) -> None:
        self.ep_return += reward
        self.ep_len += 1
        if not isinstance(info, dict):
            return
        _d = info.get("band_deficit_m")
        if _d is not None:
            self.deficits.append(float(_d))
        if info.get("hinge_cap_m") is not None:
            self.hinge_cap_m = float(info["hinge_cap_m"])
        min_p = info.get("service_min_pressure_m")
        if min_p is not None:
            self.min_pressure = min(self.min_pressure, float(min_p))
        if int(info.get("service_violation_count", 0) or 0) > 0:
            self.violation_steps += 1
        tank_min = info.get("tank_min_level_frac")
        if tank_min is not None:
            self.tank_min_frac = min(self.tank_min_frac, float(tank_min))
        fire_ratio = info.get("fire_flow_served_ratio")
        fire_req = info.get("fire_injected_total_lps", 0)
        if fire_ratio is not None and fire_req and float(fire_req) > 0:
            self.fire_ratios.append(float(fire_ratio))
        bf = info.get("band_fraction")
        if bf is not None:
            self.band_fractions.append(float(bf))
            # band on QUIET steps only -- the days that needed no action are where
            # a discrimination experiment lives, and a band mean over fire steps
            # is dominated by whether the fire was servable at all
            if not (fire_req and float(fire_req) > 0):
                self.band_quiet.append(float(bf))
        if info.get("termination_reason"):
            self.termination_reason = str(info["termination_reason"])

    def to_dict(self) -> Dict[str, Any]:
        reason = self.termination_reason or "horizon"
        survived = (reason == "horizon") and self.ep_len >= int(self.horizon)
        band_full = float(np.mean(self.band_fractions)) if self.band_fractions else None
        H = float(max(int(self.horizon), 1))
        return {
            "episode_return": self.ep_return,
            "episode_length": self.ep_len,
            "min_pressure_m": self.min_pressure if self.min_pressure < float("inf") else None,
            "violation_steps": self.violation_steps,
            "total_steps": self.ep_len,
            "fire_flow_ratio": float(np.mean(self.fire_ratios)) if self.fire_ratios else None,
            "has_fire": len(self.fire_ratios) > 0,
            "band_full": band_full,
            "band_quiet": float(np.mean(self.band_quiet)) if self.band_quiet else None,
            # objective endpoints. HORIZON-NORMALISED so a dying episode is not scored
            # over fewer (and easier) steps than a surviving one: dead steps
            # count as OUT of band (band_horizon) and at the hinge cap
            # (band_deficit_horizon, metres).
            "band_horizon": (band_full * self.ep_len / H) if band_full is not None else None,
            "band_deficit_live": float(np.mean(self.deficits)) if self.deficits else None,
            "band_deficit_horizon": ((float(np.sum(self.deficits))
                                      + float(self.hinge_cap_m) * max(0.0, H - len(self.deficits))) / H
                                     if self.deficits else None),
            "survived": bool(survived),
            "zero_violation_day": bool(survived and self.band_fractions
                                       and min(self.band_fractions) >= 1.0 - 1e-12),
            "termination_reason": reason,
            "tank_min_frac": self.tank_min_frac,
            # the env emits neither key, so these are always 0.0 -- kept as
            # literals so the schema does not move
            "leakage_penalty_mean": 0.0,
            "smoothness_penalty_mean": 0.0,
        }


_LAST_EPISODES: List[Dict[str, Any]] = []


def _sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial p-value for `wins` of `n` paired comparisons.

    THE MEAN IS THE WRONG STATISTIC WHEN THE DELTAS ARE HEAVY-TAILED, and here
    they are: one solver-collapse episode or a few large rescues can carry most
    of a mean whose CI spans zero while the sign test is decisive.

    Computed with `math.comb` rather than scipy so the eval path keeps its
    dependencies. Ties are counted as losses by the caller, which is
    conservative for a "did it beat the baseline" question.
    """
    if n <= 0:
        return float("nan")
    tail = sum(math.comb(n, k) for k in range(min(wins, n - wins) + 1))
    return min(1.0, 2.0 * tail / (2.0 ** n))


def _paired_delta_stats(vals) -> Dict[str, Any] | None:
    """Mean/CI/median + BOTH sign-test conventions with explicit direction.

    Ties matter (a warm-started policy ties on many scenarios): ties-as-losses
    answers "on a random scenario, does it win?", ties-excluded answers "given
    that it deviated, was it better?". Both are reported; the primary
    convention in this tree is ties-as-losses.
    """
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return None
    se_v = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    wins = int((v > 0).sum())
    losses = int((v < 0).sum())
    ties = int(v.size) - wins - losses
    p_uncond = _sign_test_p(wins, int(v.size))
    p_cond = _sign_test_p(wins, wins + losses) if wins + losses else float("nan")
    return {"n_paired": int(v.size), "delta_mean": float(v.mean()),
            "delta_ci_low": float(v.mean() - 1.96 * se_v),
            "delta_ci_high": float(v.mean() + 1.96 * se_v),
            "delta_median": float(np.median(v)),
            "win_rate": float(wins / v.size),
            "wins": wins, "losses": losses, "ties": ties,
            "tie_fraction": float(ties / v.size),
            "sign_test_p": p_uncond,
            "sign_test_direction": ("for" if wins > v.size - wins else "against"),
            "sign_test_p_ties_excluded": p_cond,
            "sign_test_direction_ties_excluded": ("for" if wins > losses else "against")}


def _survived(row: Dict[str, Any], horizon: int = 288) -> bool | None:
    """Survival from whichever field the row carries; None if undecidable.

    ``termination_reason`` OUTRANKS a stored ``survived`` flag when the two
    disagree, and a SOLVER FAILURE is undecidable rather than a death: under
    ``solver_failure_is_truncation`` the reward does not charge it, so counting
    it as a collapse would make the headline endpoint disagree with the
    objective it is meant to report.
    """
    reason = str(row.get("termination_reason") or "")
    if reason == "pda_failure":
        return None
    if reason:
        return reason == "horizon"
    if row.get("survived") is not None:
        return bool(row["survived"])
    if row.get("early_termination") is not None:
        return not bool(row["early_termination"])
    n = row.get("episode_length", row.get("steps"))
    if n is not None:
        return int(n) >= int(horizon)
    return None


def paired_endpoints(policy_rows: List[Dict[str, Any]], baseline_rows: List[Dict[str, Any]],
                     horizon: int = 288, exclude_ids: set | None = None) -> Dict[str, Any]:
    """The endpoints the OBJECTIVE is stated on, paired by scenario id -- not
    the return.

    * ``band_deficit_horizon`` -- demand-weighted band deficit (metres), dead
      steps at the hinge cap; delta = baseline - policy so POSITIVE = better.
    * ``band_horizon`` -- two-sided count compliance x L/horizon (dead steps
      out of band); delta = policy - baseline.
    * ``survival`` -- exact McNemar on the discordant pairs.
    * ``zero_violation_days`` -- count of days fully in band AND survived.
    * ``band_full_both_survive`` -- band_full on the scenarios BOTH sides
      survive (equal lengths, so no conditioning artifact).

    An endpoint the baseline does not carry is reported as UNAVAILABLE with the
    re-measurement instruction, never silently skipped.
    """
    ref = {str(r.get("scenario_id")): r for r in baseline_rows if r.get("scenario_id") is not None}
    out: Dict[str, Any] = {"n_baseline": len(ref), "horizon": int(horizon)}
    # THE SAME ONE-SIDED EXCLUSION THE RETURN PATH APPLIES. A baseline episode
    # whose solve failed is a broken REFERENCE, and scoring it as a death hands
    # the policy up to a full cap of deficit delta plus a phantom rescue on that
    # scenario. A failed POLICY episode is a real outcome and is KEPT.
    _drop = {str(s) for s in (exclude_ids or set())}
    _drop |= {sid for sid, r in ref.items() if _survived(r, horizon) is None}
    pairs = [(p, ref[str(p.get("scenario_id"))]) for p in policy_rows
             if str(p.get("scenario_id")) in ref and str(p.get("scenario_id")) not in _drop]
    out["n_paired"] = len(pairs)
    out["baseline_failures_excluded"] = len(
        _drop & {str(p.get("scenario_id")) for p in policy_rows} & set(ref))
    if not pairs:
        out["skipped"] = ("no scenario ids in common" if not ref else
                          "every paired scenario was excluded as a broken baseline reference")
        return out

    def _bh(r):
        v = r.get("band_horizon")
        if v is None:
            bf = r.get("band_full")
            n = r.get("episode_length", r.get("steps"))
            if bf is not None and n is not None and not (isinstance(bf, float) and np.isnan(bf)):
                return float(bf) * int(n) / float(horizon)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)

    def _why(vals, field: str, how: str) -> Dict[str, str]:
        """An honest reason: too few PAIRS is not the same as a bar that lacks
        the field, and reporting the second when the first is true sends a
        reader to re-measure a bar that is fine."""
        if len(pairs) < 5:
            return {"unavailable": f"only {len(pairs)} paired scenario(s)"}
        if not vals:
            return {"unavailable": f"one side carries no {field} -- {how}"}
        return {"unavailable": f"only {len(vals)} of {len(pairs)} pairs carry {field}"}

    d_band = [(_bh(p) - _bh(b)) for p, b in pairs if _bh(p) is not None and _bh(b) is not None]
    out["band_horizon"] = (_paired_delta_stats(d_band) if len(d_band) >= 5 else
                           _why(d_band, "band_full/band_horizon",
                                "re-run eval_baselines.py --force"))

    def _dh(r):
        v = r.get("band_deficit_horizon")
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    d_def = [(_dh(b) - _dh(p)) for p, b in pairs if _dh(p) is not None and _dh(b) is not None]
    out["band_deficit_horizon"] = (_paired_delta_stats(d_def) if len(d_def) >= 5 else
                                   _why(d_def, "band_deficit_horizon",
                                        "re-run eval_baselines.py --force under this env"))
    if len(d_def) >= 5:
        out["band_deficit_horizon"]["policy_mean_m"] = float(np.mean([_dh(p) for p, _ in pairs if _dh(p) is not None]))
        out["band_deficit_horizon"]["baseline_mean_m"] = float(np.mean([_dh(b) for _, b in pairs if _dh(b) is not None]))

    sv = [(_survived(p, horizon), _survived(b, horizon)) for p, b in pairs]
    sv = [(a, b) for a, b in sv if a is not None and b is not None]
    if sv:
        pol_only = sum(1 for a, b in sv if a and not b)
        base_only = sum(1 for a, b in sv if b and not a)
        both = sum(1 for a, b in sv if a and b)
        neither = sum(1 for a, b in sv if not a and not b)
        k = pol_only + base_only
        out["survival"] = {
            "n": len(sv), "policy_survivors": pol_only + both, "baseline_survivors": base_only + both,
            "policy_only": pol_only, "baseline_only": base_only, "both": both, "neither": neither,
            # exact two-sided McNemar on the discordants == exact binomial sign test
            "mcnemar_p": _sign_test_p(pol_only, k) if k else float("nan"),
            "direction": ("for" if pol_only > base_only else ("against" if base_only > pol_only else "tie")),
            # the smallest p attainable with k discordants all one way; a row
            # with p at its floor is UNDERPOWERED, not negative
            "attainable_p_floor": (min(1.0, 2.0 / (2.0 ** k)) if k else float("nan")),
        }
        # band_full on scenarios BOTH survive: equal lengths, so the comparison
        # is not conditioned on how long each side lived
        both_bf = [(float(p["band_full"]) - float(b["band_full"])) for p, b in pairs
                   if _survived(p, horizon) and _survived(b, horizon)
                   and p.get("band_full") is not None and b.get("band_full") is not None]
        out["band_full_both_survive"] = (_paired_delta_stats(both_bf) if len(both_bf) >= 5
                                         else {"unavailable": f"only {len(both_bf)} both-survive pairs"})
        # a POLICY episode that ended in a solver failure is neither a survival
        # nor a collapse; it is reported, never silently counted as either
        out["policy_solver_truncations"] = sum(
            1 for p, _ in pairs if str(p.get("termination_reason") or "") == "pda_failure")
    zv_p = [p.get("zero_violation_day") for p, _ in pairs]
    zv_b = [b.get("zero_violation_day") for _, b in pairs]
    if any(x is not None for x in zv_p) or any(x is not None for x in zv_b):
        out["zero_violation_days"] = {
            "policy": int(sum(1 for x in zv_p if x)),
            "baseline": (int(sum(1 for x in zv_b if x)) if any(x is not None for x in zv_b) else None),
            "n": len(pairs)}
    return out


def default_baseline_path(cfg: Dict[str, Any]):
    """``runs/<net>/baselines_md/baseline_results_md_full.json``, or None.

    NOT CWD-relative: resolved by the caller against :data:`ROOT`. Left
    CWD-relative, an eval launched from any other directory would write a JSON
    whose paired block is empty, indistinguishable from "no baseline".
    """
    try:
        return Path("runs") / network_name_from_config(cfg) / "baselines_md" / "baseline_results_md_full.json"
    except Exception:                                            # noqa: BLE001
        return None


def _severity_strata(episodes: List[Dict[str, Any]], sev: Dict[str, Any]) -> Dict[str, Any]:
    """Outcome by CONTINUOUS severity band and by the overload label.

    Bands are on peak fire draw in L/s. Under the uniform 500 gpm per-node draw
    they mostly reproduce the tiers on eval, and only fires knocked down before
    reaching their cap fall between them.

    The ``conveyance_limited`` row is the OVERLOAD STRATUM. Those scenarios are
    kept in the evaluation and reported separately rather than dropped, so
    behaviour under genuine overload -- where no schedule can serve the request
    -- stays visible as evidence of graceful degradation.
    """
    import numpy as _np

    bands = [(0, 60), (60, 120), (120, 200), (200, 1e9)]
    out: Dict[str, Any] = {"by_peak_draw_lps": {}, "overload": {}}
    for lo, hi in bands:
        ids = [e for e in episodes
               if lo <= float((sev.get(str(e.get("scenario_id"))) or {}).get("peak_draw_lps") or 0.0) < hi]
        if not ids:
            continue
        rets = [float(e.get("episode_return", 0.0)) for e in ids]
        lens = [int(e.get("episode_length", 0)) for e in ids]
        out["by_peak_draw_lps"][f"{lo:.0f}-{'inf' if hi > 1e8 else f'{hi:.0f}'}"] = {
            "n": len(ids), "return_mean": float(_np.mean(rets)),
            "return_median": float(_np.median(rets)),
            "length_mean": float(_np.mean(lens)),
            # via _survived: termination_reason outranks a stored flag, and a
            # SOLVER FAILURE is undecidable (None) rather than a death -- a bare
            # length comparison would hard-code the horizon and score every one
            # as a death
            "survived": int(sum(1 for e in ids if _survived(e) is True))}
    for flag in (True, False):
        ids = [e for e in episodes
               if bool((sev.get(str(e.get("scenario_id"))) or {}).get("conveyance_limited")) is flag]
        if not ids:
            continue
        out["overload"]["conveyance_limited" if flag else "within_supply"] = {
            "n": len(ids),
            "return_mean": float(_np.mean([float(e.get("episode_return", 0.0)) for e in ids])),
            # via _survived: termination_reason outranks a stored flag, and a
            # SOLVER FAILURE is undecidable (None) rather than a death -- a bare
            # length comparison would hard-code the horizon and score every one
            # as a death
            "survived": int(sum(1 for e in ids if _survived(e) is True))}
    return out


def paired_vs_do_nothing(episode_results: List[Dict[str, Any]], cfg: Dict[str, Any],
                         baseline_path: str = "", catalog_hash: str = "",
                         env_cfg: Dict[str, Any] | None = None,
                         corpus_hash: str = "",
                         corpus_path: str = "") -> Dict[str, Any]:
    """Common-random-numbers comparison: policy return minus do-nothing return,
    joined PER SCENARIO ID against a do-nothing ``*_full.json``.

    The scenario lottery is the dominant return-variance term; pairing subtracts
    it, so the crossing criterion becomes a paired test instead of a difference
    of noisy means.

    IT IS ALSO THE ONLY HONEST COMPARISON HERE. A policy evaluated on a prefix
    of the eval set and a bar measured on the full set describe different tier
    mixes, so a difference of their means can reverse sign. Joining by id cannot
    make that mistake.

    THE BASELINE MUST BE MEASURED UNDER THE SAME REWARD. Returns are not
    comparable across rewards, and ``runs/<net>/baselines_md/`` is whatever was
    measured last. Pass ``--baseline`` explicitly when that directory is not the
    bar measured under this run's reward.

    Never returns a silent ``{}``: when it cannot pair, it says why, so an
    unpopulated block is visible instead of looking like "no baseline exists".
    """
    import json as _json
    from pathlib import Path as _Path

    if not episode_results:
        return {"skipped": "no episodes"}
    try:
        # `scripts.common`, not a bare `import common`: the bare form only
        # resolves when this file is run AS A SCRIPT (its own directory ends up
        # on sys.path), so importing the module — from a test, or from another
        # script — silently disables the pairing.
        net = network_name_from_config(cfg)
    except Exception as exc:                                    # noqa: BLE001
        return {"skipped": f"cannot resolve network from config: {exc}"}

    base = _Path(baseline_path) if baseline_path else default_baseline_path(cfg)
    if base is None:
        return {"skipped": "no baseline path could be resolved"}
    if not base.exists():
        return {"skipped": f"baseline not found: {base}"}
    try:
        doc = _json.loads(base.read_text())
        details = doc["policies"]["do_nothing"].get("episode_details") or []
    except Exception as exc:                                    # noqa: BLE001
        return {"skipped": f"cannot read {base}: {exc}", "baseline_file": str(base)}

    # REWARD GUARD. Returns are not comparable across rewards, and
    # eval_policy replays the run's FROZEN config while eval_baselines uses
    # whatever env.yaml says when it runs, so the two can describe different
    # rewards. This warns rather than refuses, so a bar without the stamp stays
    # usable.
    warnings: list = []
    # NOTES are conditions a reader should know about that are NOT evidence of a
    # problem: either provably harmless here, or simply UNCHECKABLE. Keeping
    # them out of `warnings` is what stops the warning list from becoming
    # something everyone skips -- and an ABSENT stamp is the single largest
    # source of that noise, since an artifact produced without a stamp lacks it
    # and would otherwise fire on every pairing forever. "Absent is not matching"
    # still holds: the condition is REPORTED, just not as a detected mismatch.
    notes: list = []
    want_rf = (reward_fingerprint(env_cfg or {}, cfg.get("action_space"))
               if env_cfg is not None else None)
    got_rf = doc.get("reward_fingerprint")
    if want_rf is not None:
        if got_rf is None:
            notes.append("baseline predates reward_fingerprint; generation match UNVERIFIED "
                         "-- re-run eval_baselines.py to stamp it")
        elif got_rf != want_rf:
            # "<keyset>:<payload>". A differing KEYSET means the two stamps were
            # produced by different versions of REWARD_FINGERPRINT_KEYS and simply
            # cannot be compared -- that is not evidence of a different reward.
            want_ks = want_rf.split(":")[0] if ":" in want_rf else None
            got_ks = got_rf.split(":")[0] if ":" in got_rf else None
            if want_ks is None or got_ks is None or want_ks != got_ks:
                warnings.append(f"reward fingerprints NOT COMPARABLE (different keyset: "
                                f"policy {want_rf} vs baseline {got_rf}) -- re-stamp the "
                                "baseline with the current eval_baselines.py to check the "
                                "generation; this is NOT itself evidence of a mismatch")
            else:
                warnings.append(f"REWARD GENERATION MISMATCH: policy {want_rf} vs baseline "
                                f"{got_rf} -- these returns are on different scales, the "
                                "delta is meaningless")
    # THE DESIGN IS NOT PART OF THE REWARD FINGERPRINT. Two artifacts measured
    # on different physical models of the same network carry identical reward
    # stamps and pair silently, which counts design differences as rescues.
    _got_df = doc.get("design_fingerprint")
    dm = design_mismatch(design_fingerprint(env_cfg or {}), _got_df)
    if dm:
        # An ABSENT stamp is unverifiable, not wrong. A DETECTED difference is
        # wrong, and only that is a warning.
        (notes if not _got_df else warnings).append(dm)
    # NEITHER FINGERPRINT SEES THE CODE. The eval cache key covers config +
    # checkpoint + baseline only, so a correctness fix to the stamping or metric
    # logic leaves every stored artifact stale and a re-run silently no-ops.
    # This does not gate anything -- it makes the staleness visible so a reader
    # knows which side to re-run with --force.
    _got_cf = doc.get("code_fingerprint")
    cm = code_mismatch(code_fingerprint(*_CODE_FILES), _got_cf)
    if cm:
        (notes if not _got_cf else warnings).append(cm)

    # THE CORPUS THE TWO SIDES SCORED. `paired_vs_do_nothing` joins by scenario
    # id, and ids are not unique ACROSS corpora: two different corpora that both
    # use `eval_00215` pair silently. The join key cannot detect that; a content
    # hash on both sides can.
    # THE DEMAND MODEL IS PART OF THE DYNAMICS. PDA and DDA bars of the same
    # design and corpus differ sharply in survival on this network;
    # `REWARD_FINGERPRINT_DYNAMICS_DEFAULTS` separates them in the fingerprint,
    # and this reports it in words as well.
    _want_dm = str((env_cfg or {}).get("demand_model", "PDA")).upper()
    _got_dm = doc.get("demand_model")
    if _got_dm is None:
        notes.append("baseline carries no demand_model stamp; PDA vs DDA agreement is "
                     "UNVERIFIED -- re-run eval_baselines.py --force to stamp it")
    elif str(_got_dm).upper() != _want_dm:
        warnings.append(f"DEMAND MODEL MISMATCH: policy scored {_want_dm}, baseline scored "
                        f"{str(_got_dm).upper()}. Do-nothing survival differs sharply between "
                        "PDA and DDA on this design, so this pairing reports the demand "
                        "model as a treatment effect.")
    _got_ch = doc.get("scenario_corpus_hash")
    if corpus_hash and _got_ch and corpus_hash != _got_ch:
        warnings.append(
            f"SCENARIO CORPUS MISMATCH: policy scored {corpus_hash[:23]}..., baseline "
            f"scored {_got_ch[:23]}.... Scenario ids are shared across corpora, so this "
            f"pairing joined rows that are not the same scenario. Re-measure the bar on "
            f"{doc.get('scenario_corpus_path') or 'this corpus'}.")
    elif corpus_hash and not _got_ch:
        # An unstamped bar carries no hash, so agreement cannot be CHECKED --
        # only assumed. That assumption is defensible when the policy scored the
        # network's canonical corpus, because that is what an unstamped bar
        # scored. It is NOT defensible when the policy scored a VARIANT corpus
        # (a truncated-horizon or re-generated one): the ids are identical, the
        # join succeeds on every row, and the two sides describe different
        # episodes. A truncated horizon also rescales both the absorbing charge
        # and the live income, so the delta is in different units.
        _pp = str(corpus_path or "").replace("\\", "/")
        _canon = "/scenarios/" in _pp or _pp.endswith("/scenarios")
        if _pp and not _canon:
            warnings.append(
                "SCENARIO CORPUS UNVERIFIABLE AND THE POLICY SCORED A VARIANT CORPUS "
                f"({_pp}): the baseline predates scenario_corpus_hash, so agreement "
                "cannot be checked, and a variant corpus shares scenario ids with the "
                "canonical one -- the join will succeed on rows that are not the same "
                "episode. Re-measure the bar on this corpus before reading the delta.")
        else:
            notes.append("baseline predates scenario_corpus_hash; the two sides are "
                         "assumed to have scored the same corpus but this is UNVERIFIED")
    if catalog_hash and doc.get("action_catalog_md_hash") not in (None, catalog_hash):
        # This function pairs against the DO-NOTHING arm, which is all-hold
        # (level index 0 on every head) and therefore never reads a level
        # VALUE. Its only catalog dependence is the NUMBER of heads, and a
        # different head count comes from a different design -- which `dm`
        # above already checks. So with the designs agreeing this difference
        # cannot reach the bar, and it is a note rather than a warning; a
        # warning on every paired block is one every reader learns to skip.
        # NOT true of max_pumps_valves, which selects the TOP level of each
        # head and is fully catalog-dependent.
        msg = (f"action catalog differs: policy {catalog_hash[:16]} vs "
               f"baseline {str(doc.get('action_catalog_md_hash'))[:16]}")
        if dm is None:
            notes.append(msg + " -- BENIGN here: the do-nothing bar is "
                         "all-hold and catalog-independent, and the design "
                         "fingerprints match so the head count agrees")
        else:
            warnings.append(msg + " -- and the design could not be confirmed "
                            "identical, so the head count is not verified")

    ref = {str(e.get("scenario_id")): float(e.get("episode_return")) for e in details
           if e.get("scenario_id") is not None and e.get("episode_return") is not None}
    if not ref:
        return {"skipped": f"{base} carries no per-episode returns "
                           "(re-run eval_baselines.py to get episode_details)",
                "baseline_file": str(base)}

    tier_of = {str(e.get("scenario_id")): e.get("tier") for e in details}
    # A BASELINE CONVERGENCE FAILURE MAKES ITS EPISODE UNCOMPARABLE. EPANET's PDA
    # solve is numerically unreliable below the baseline's own
    # `convergence_failure_threshold` (-20 m), and eval_baselines already excludes
    # such episodes from its headline `return_mean`. A failed baseline episode
    # scores very negative and hands the policy a large delta for doing nothing
    # special, which moves the paired mean and inflates its CI while the median
    # and win rate barely move -- they are robust, the mean is not.
    #
    # THE EXCLUSION IS ONE-SIDED, deliberately. A failed BASELINE is a broken
    # reference and its episode is dropped; a failed POLICY is a real outcome and
    # its episode is KEPT, penalty and all. Dropping both would let a policy erase
    # its own collapses.
    # A bar stamped `convergence_failure_threshold: None` was measured with
    # the SOLVER'S OWN STATUS as the failure rule; no pressure threshold is
    # applied to it (under DDA a real collapse reads far below -20 m and the
    # threshold would discard real deaths as "failures").
    _thr_raw = doc.get("convergence_failure_threshold", -20.0)
    thr = float(_thr_raw) if _thr_raw is not None else None
    base_failed = {str(e.get("scenario_id")) for e in details
                   if e.get("convergence_failure")
                   or (thr is not None and e.get("worst_pressure_raw") is not None
                       and float(e["worst_pressure_raw"]) < thr)}
    deltas, clean, by_tier, policy_failed = [], [], {}, 0
    for r in episode_results:
        sid = str(r.get("scenario_id"))
        if sid not in ref:
            continue
        d = float(r["episode_return"]) - ref[sid]
        deltas.append(d)
        mp = r.get("min_pressure_m")
        if thr is not None and mp is not None and float(mp) < thr:
            policy_failed += 1
        elif thr is None and str(r.get("termination_reason") or "") == "pda_failure":
            policy_failed += 1
        if sid not in base_failed:
            clean.append(d)
            by_tier.setdefault(tier_of.get(sid), []).append(d)
    unmatched = len(episode_results) - len(deltas)
    if len(deltas) < 5:
        return {"skipped": f"only {len(deltas)} of {len(episode_results)} episodes "
                           f"have a baseline twin in {base.name}",
                "baseline_file": str(base), "n_baseline_episodes": len(ref)}

    # PER TIER, because an aggregate can hide a reversal: a policy can gain on
    # tier 1 and lose on tiers 2 and 3 while the aggregate, carried by the easy
    # fires, reads positive.
    per_tier = {}
    for t, vals in sorted(by_tier.items(), key=lambda kv: (kv[0] is None, kv[0])):
        v = np.asarray(vals, dtype=np.float64)
        se_t = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
        per_tier[str(t)] = {"n": int(v.size), "delta_mean": float(v.mean()),
                            "delta_ci_low": float(v.mean() - 1.96 * se_t),
                            "delta_ci_high": float(v.mean() + 1.96 * se_t)}
    return {
        "warnings": warnings,
        "notes": notes,
        # The endpoints the OBJECTIVE is stated on -- band deficit, band
        # compliance, survival -- paired by scenario id. The return delta below
        # is kept, but it is NOT the headline under a collapse-avoidance-by-band
        # objective: a positive return delta can coexist with band BELOW
        # do-nothing on nearly every quiet day.
        "endpoints": paired_endpoints(
            episode_results, details,
            horizon=int((env_cfg or {}).get("horizon_steps", 288)),
            exclude_ids=base_failed),
        # The HEADLINE figure: baseline-convergence-failure episodes removed.
        "clean": _paired_delta_stats(clean),
        "convergence": {"threshold_m": thr,
                        "baseline_failures_excluded": len(base_failed & set(ref) &
                                                          {str(r.get("scenario_id"))
                                                           for r in episode_results}),
                        "policy_failures_kept": int(policy_failed)},
        "per_tier": per_tier,
        "n_policy_episodes": len(episode_results),
        "n_baseline_episodes": len(ref),
        "n_unmatched": int(unmatched),
        # The ALL-EPISODES figure (baseline convergence failures included),
        # from the same helper as `clean` above. Restricted to these six keys
        # deliberately: the artifact does not carry wins/losses/ties or the
        # sign tests at the TOP level, and widening it here would change the
        # schema of every stored eval JSON rather than simplify anything.
        **{k: v for k, v in _paired_delta_stats(deltas).items()
           if k in ("n_paired", "delta_mean", "delta_ci_low", "delta_ci_high",
                    "delta_median", "win_rate")},
        "baseline_file": str(base),
    }


def aggregate_episode_results(episode_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summary statistics over ``EpisodeTracker.to_dict()`` rows."""
    if not episode_results:
        return {}
    returns = [r["episode_return"] for r in episode_results]
    lengths = [r["episode_length"] for r in episode_results]
    total_steps = sum(r["total_steps"] for r in episode_results)
    min_pressures = [r["min_pressure_m"] for r in episode_results if r["min_pressure_m"] is not None]
    fire_ratios = [r["fire_flow_ratio"] for r in episode_results if r["fire_flow_ratio"] is not None]
    tank_fracs = [r["tank_min_frac"] for r in episode_results]
    return {
        "n_episodes": len(episode_results),
        "n_steps_total": total_steps,
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "pressure_violation_rate": sum(r["violation_steps"] for r in episode_results) / max(total_steps, 1),
        "worst_pressure_m": float(np.min(min_pressures)) if min_pressures else float("nan"),
        "mean_min_pressure_m": float(np.mean(min_pressures)) if min_pressures else float("nan"),
        "fire_delivery_ratio": float(np.mean(fire_ratios)) if fire_ratios else float("nan"),
        "fire_episodes_with_demand": len(fire_ratios),
        "tank_min_level_frac": float(np.min(tank_fracs)) if tank_fracs else float("nan"),
        # the env does not emit a tanks-below-critical count, so this is always
        # 0.0 -- kept as a literal so the schema does not move
        "tank_critical_rate": 0.0,
        "mean_leakage_penalty": float(np.mean([r["leakage_penalty_mean"] for r in episode_results])),
        "mean_smoothness_penalty": float(np.mean([r["smoothness_penalty_mean"] for r in episode_results])),
        "length_mean": float(np.mean(lengths)),
        "per_episode_returns": [float(r) for r in returns],
    }


def print_eval_summary(results: Dict[str, Any], title: str, scenario_set: str, *, extra_lines: Optional[List[str]] = None) -> None:
    nan = float("nan")
    print(f"\n{'=' * 60}\nEVALUATION SUMMARY ({title} on {scenario_set})\n{'=' * 60}")
    print(f"\nReturns:\n  Mean:  {results.get('return_mean', nan):.2f} +/- {results.get('return_std', nan):.2f}")
    print(f"  Range: [{results.get('return_min', nan):.2f}, {results.get('return_max', nan):.2f}]")
    viol_pct = results.get("pressure_violation_rate", 0.0) * 100
    print(f"\nPressure Constraints: [{'PASS' if viol_pct == 0 else 'FAIL'}]")
    print(f"  Violation rate: {viol_pct:.1f}%")
    print(f"  Worst pressure: {results.get('worst_pressure_m', nan):.1f}m")
    print(f"  Mean min:       {results.get('mean_min_pressure_m', nan):.1f}m")
    fire_eps = results.get("fire_episodes_with_demand", 0)
    if fire_eps > 0:
        print(f"\nFire Response:\n  Delivery ratio: {results.get('fire_delivery_ratio', nan) * 100:.0f}%")
        print(f"  Episodes w/ fire: {fire_eps}/{results.get('n_episodes', 0)}")
    tank_min = results.get("tank_min_level_frac", nan)
    if np.isfinite(tank_min):
        print(f"\nTank Management:\n  Min level: {tank_min * 100:.0f}%")
        print(f"  Critical rate: {results.get('tank_critical_rate', 0.0) * 100:.1f}%")
    for line in extra_lines or []:
        print(line)
    print(f"\nEpisodes: {results.get('n_episodes', 0)}, Total steps: {results.get('n_steps_total', 0)}")
    print(f"Mean episode length: {results.get('length_mean', nan):.1f}\n{'=' * 60}\n")


# =============================================================================
# Run-directory plumbing
# =============================================================================


def detect_action_space_type(run_spec: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    """``"continuous"`` / ``"multi_discrete"`` when the run spec or config says
    so, else ``"flat"``."""
    for holder in (run_spec.get("action_space", {}), cfg.get("action_space", {})):
        if isinstance(holder, dict) and holder.get("type") == "continuous":
            return "continuous"
        if holder == "multi_discrete" or (isinstance(holder, dict) and holder.get("type") == "multi_discrete"):
            return "multi_discrete"
    dims = run_spec.get("dims", {})
    if "n_actuators" in dims and "max_levels" in dims:
        return "multi_discrete"
    return "flat"


def load_contract(run_dir: Path, filename: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A contract JSON from the run dir, else the config's ``env.spec_dir``."""
    candidates = [run_dir / filename]
    if cfg:
        candidates.append(resolve_spec_dir(cfg) / filename)
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Contract not found: {filename}")


def resolve_scenario_root(run_dir: Path, cfg: Dict[str, Any], scenario_set: str) -> Path:
    """``run_scenarios_<set>.json`` snapshot in the run dir, else ``scenarios.<set>_path``."""
    snapshot = run_dir / f"run_scenarios_{scenario_set}.json"
    if snapshot.exists():
        return snapshot
    return resolve_scenario_path(cfg, scenario_set, filename=None)


def load_eval_scenarios(root: Path) -> list:
    """Scenarios from a JSONL directory/file or a JSON snapshot list."""
    from wds.scenarios.library import load_scenarios
    from wds.scenarios.scenario_spec import ScenarioSpec

    if root.suffix.lower() == ".json" and root.is_file():
        payload = json.loads(root.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [ScenarioSpec.from_dict(item) for item in payload]
    return load_scenarios(root)


def _warm_start_bias_from_cfg(cfg: Dict[str, Any], action_spec):
    """Mirror of ``scripts.train_ppo_cont._warm_start_bias`` (imported lazily so
    the evaluator does not pull in the trainer's module-level JAX setup)."""
    from scripts.train_ppo_cont import _warm_start_bias

    return _warm_start_bias(cfg, action_spec)


def load_policy_cont(ckpt_path: Path, cfg: Dict[str, Any], action_spec):
    """``(params, apply_fn, action_fn)`` for a CONTINUOUS checkpoint.

    Greedy is the Gaussian's mode; the mask argument is ignored (a continuous
    policy has none -- the rate limit is applied to the action by the env).
    """
    from rl.model_factory import build_actor_critic_cont
    from rl.networks_cont import eval_action_cont

    with open(ckpt_path, "rb") as f:
        params = pickle.load(f)["params"]
    flat = params.get("params", params)
    network = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=action_spec.n, spec_dir=resolve_spec_dir(cfg),
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)),
        # the warm-start bias is part of the MODULE, not the parameters, so the
        # evaluator must rebuild with the same one or the policy it scores is
        # not the policy that trained
        mean_init_bias=_warm_start_bias_from_cfg(cfg, action_spec),
        use_embedding_norm="embedding_norm" in flat,
        use_critic_skip="obs_compress" in flat)

    # JITTED. Evaluation calls this once per env step at batch 1, where eager
    # dispatch of the MLP costs about 10x the jitted call.
    #
    # IT IS NOT BIT-IDENTICAL TO THE EAGER PATH. XLA contracts operations the
    # eager path rounds separately, so returns shift by ~1e-7 relative.
    #
    # WHY IT IS ACCEPTABLE HERE: greedy evaluation takes the Gaussian MEAN, not a
    # sample, so no RNG path is involved, and paired deltas are compared at
    # whole-point resolution against a between-checkpoint noise floor five orders
    # of magnitude larger. THE RESIDUAL RISK IS EPISODE LENGTH: a last-bit
    # difference near the termination threshold could end an episode one step
    # earlier or later, which the absorbing charge magnifies.
    import jax as _jax

    _applied = _jax.jit(lambda p, obs: network.apply(p, obs, train=False))

    def apply_fn(p, obs):
        return _applied(p, obs)

    def action_fn(output, mask=None):
        return eval_action_cont(output.mean)

    return params, apply_fn, action_fn


def load_policy(run_dir: Path, ckpt_path: Path, cfg: Dict[str, Any], catalog):
    """``(params, apply_fn, action_fn)`` for a checkpoint, rebuilt through the trainer's factory."""
    import jax.numpy as jnp

    from rl.model_factory import build_actor_critic_md
    from rl.networks import eval_action_md

    with open(ckpt_path, "rb") as f:
        params = pickle.load(f)["params"]

    # Feature flags are read off the parameter tree so older checkpoints load.
    params_flat = params.get("params", params)
    has_embedding_norm = "embedding_norm" in params_flat
    has_critic_skip = "obs_compress" in params_flat
    has_per_type_heads = any(k.startswith("policy_logits_nv") for k in params_flat)
    if not has_embedding_norm:
        print("Note: Checkpoint predates embedding_norm, using legacy mode")
    if not has_critic_skip:
        print("Note: Checkpoint predates critic skip connection, using legacy mode")

    network = build_actor_critic_md(
        cfg.get("network", {}),
        n_actuators=catalog.n_actuators,
        max_levels=catalog.max_levels,
        action_nvec=catalog.action_nvec if has_per_type_heads else None,
        spec_dir=resolve_spec_dir(cfg),
        use_embedding_norm=has_embedding_norm,
        use_critic_skip=has_critic_skip,
    )

    def apply_fn(p, obs):
        return network.apply(p, obs, train=False)

    def action_fn(output, mask):
        return eval_action_md(output.logits, jnp.asarray(mask))

    return params, apply_fn, action_fn


# =============================================================================
# Evaluation loop
# =============================================================================


def evaluate(scenarios: list, env, params, apply_fn, action_fn) -> EvalResults:
    """Greedy rollouts of ``params`` on every scenario (one env, sequential)."""
    import jax.numpy as jnp

    episode_results: List[Dict[str, Any]] = []
    actions_changed_counts: List[float] = []

    for idx, spec in enumerate(scenarios):
        spec_dict = spec.to_dict(include_hash=True) if hasattr(spec, "to_dict") else spec
        obs, info = env.reset(options={"scenario": spec_dict})
        mask = info.get("action_mask")          # None on the continuous track
        tracker = EpisodeTracker(horizon=int(spec_dict.get("horizon_steps", 288)))
        ep_actions_changed: List[int] = []

        for _ in range(int(spec_dict.get("horizon_steps", 1000))):
            output = apply_fn(params, jnp.asarray(obs[None, :]))
            action_np = np.asarray(
                action_fn(output, mask[None, :, :]) if mask is not None
                else action_fn(output))[0]  # (K,)
            obs, reward, terminated, truncated, info = env.step(action_np)
            # MD: level index 0 is hold. Continuous: the env reports how many
            # settings actually moved (a sub-threshold delta is not an
            # actuation), which is the same quantity.
            ep_actions_changed.append(int(info["n_actuators_changed"])
                                      if "n_actuators_changed" in info
                                      else int(np.sum(action_np != 0)))
            mask = info.get("action_mask")
            tracker.record_step(float(reward), info)
            if terminated or truncated:
                break

        _row = tracker.to_dict()
        _row["scenario_id"] = str(spec_dict.get("scenario_id", idx))
        episode_results.append(_row)
        if ep_actions_changed:
            actions_changed_counts.append(float(np.mean(ep_actions_changed)))
        if (idx + 1) % 5 == 0 or idx == len(scenarios) - 1:
            print(f"  Episode {idx + 1}/{len(scenarios)}: return={tracker.ep_return:.2f}")

    agg = aggregate_episode_results(episode_results)
    global _LAST_EPISODES
    _LAST_EPISODES = episode_results
    if not agg:
        return EvalResults()
    return EvalResults(
        mean_actions_changed_per_step=float(np.mean(actions_changed_counts)) if actions_changed_counts else float("nan"),
        **{k: v for k, v in agg.items()},
    )


def main(argv=None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate a multi-discrete or continuous PPO policy on a scenario set.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing checkpoints and run_spec.json.")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if the cache says up-to-date. The cache key covers "
                             "config.yaml + checkpoint + baseline only and is BLIND TO CODE, so a "
                             "correctness fix to the stamping or metric logic cannot invalidate it "
                             "-- without this flag the re-run silently no-ops and the stale artifact "
                             "survives. Equivalent manual lever: delete "
                             "<run-dir>/.<output-stem>.hash")
    parser.add_argument("--checkpoint", default="", help="Specific checkpoint path (defaults to final.pkl / latest).")
    # DEFAULT IS ALL SCENARIOS, deliberately: the eval prefix is not
    # representative of the full set's tier mix, so a prefix evaluated against
    # a full-set do-nothing bar is biased and can reverse sign. Evaluate the
    # whole set, or pair per scenario id -- see `paired_vs_do_nothing`.
    parser.add_argument("--n-episodes", type=int, default=0, help="Episodes to evaluate (0 = all scenarios, the default).")
    parser.add_argument("--scenario-set", default="eval", choices=["eval", "stress", "train"])
    parser.add_argument("--baseline", default="",
                        help="do-nothing baseline_results_md_full.json for the PAIRED comparison. "
                             "Default runs/<net>/baselines_md/...; pass a bar measured under this "
                             "run's reward explicitly when that directory holds a different one.")
    parser.add_argument("--output", default="", help="Output JSON path (default: run_dir/eval_md_<scenario_set>.json).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    # A NON-DEFAULT CHECKPOINT GETS ITS OWN FILE. Writing every evaluation to
    # eval_md_<set>.json means evaluating an earlier checkpoint silently DESTROYS
    # the final's result, and the two are then indistinguishable in the tree.
    # The suffixed name is the convention the summariser expects
    # (eval_md_<set>_<step>.json).
    if args.output:
        output_path = Path(args.output)
    else:
        stem = f"eval_md_{args.scenario_set}"
        m = re.search(r"step_(\d+)", Path(args.checkpoint).name) if args.checkpoint else None
        if m:
            stem += f"_{int(m.group(1))}"
        output_path = run_dir / f"{stem}.json"
    run_spec_path = run_dir / "run_spec.json"
    if not run_spec_path.exists():
        raise FileNotFoundError(f"run_spec.json not found in {run_dir}")
    run_spec = json.loads(run_spec_path.read_text(encoding="utf-8"))
    cfg = run_spec.get("config", {})

    # Resolve the checkpoint and the baseline BEFORE the fingerprint, and resolve
    # the baseline against ROOT rather than the CWD -- every other path in this
    # file does, and a CWD-relative default silently produces an empty paired
    # block for anyone who runs from elsewhere.
    ckpt_path = resolve_checkpoint(run_dir, args.checkpoint or None, algorithm="ppo")
    baseline_path = Path(args.baseline) if args.baseline else default_baseline_path(cfg)
    if baseline_path is not None and not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path

    # Skip if the results are newer than the inputs. THE EVAL PARAMETERS AND THE
    # BASELINE'S BYTES ARE PART OF THE FINGERPRINT: without the parameters,
    # changing --n-episodes hits the cache and the re-run silently does nothing;
    # without the baseline's CONTENT, re-measuring do-nothing into the same path
    # leaves every eval paired against the previous bar. `ckpt_path`, not
    # `sorted(glob)[-1]`, because the lexicographically last checkpoint is
    # usually not the one being evaluated.
    eval_hash = hashlib.sha256(
        "|".join([compute_input_hash(run_dir / "config.yaml", ckpt_path,
                                     *( [baseline_path] if baseline_path else [] )),
                  str(args.n_episodes), args.scenario_set, str(args.seed)]).encode()
    ).hexdigest()[:16]
    if not args.force and should_skip(output_path, eval_hash, label=f"eval {run_dir.name}"):
        print("  (pass --force to re-run anyway; the cache key does not cover the eval CODE)")
        return

    print(f"Evaluating: {run_dir.name}")

    # Network pin: a foreign checkout's run must fail loud, not evaluate.
    _assert_pinned_network(run_spec.get("water_network", NETWORK), "run_spec.water_network")

    space = detect_action_space_type(run_spec, cfg)
    if space not in ("multi_discrete", "continuous"):
        print("ERROR: run does not use a supported action space (flat-track runs are not supported).")
        return
    is_cont = space == "continuous"

    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import catalog_path_from_config, make_env

    obs_map = load_contract(run_dir, "observation_map.json", cfg)
    catalog_path = run_dir / "action_catalog_md.json"
    if not catalog_path.exists():
        catalog_path = catalog_path_from_config(cfg)
    catalog = MultiDiscreteActionCatalog.from_json(str(catalog_path))

    action_spec = None
    if is_cont:
        from wds.envs.continuous import ContinuousActionSpec

        sp = run_dir / "action_spec_cont.json"
        if not sp.exists():
            sp = Path(cfg["action_space"]["continuous_spec"])
            if not sp.is_absolute():
                sp = ROOT / sp
        action_spec = ContinuousActionSpec.from_json(sp)
        print(f"Observation dim: {obs_map['obs_dim']}, continuous action dims: {action_spec.n}")
    else:
        print(f"Observation dim: {obs_map['obs_dim']}, Actuators: {catalog.n_actuators}, "
              f"Max levels: {catalog.max_levels}")

    print(f"Checkpoint: {ckpt_path.name}")

    scenario_root = resolve_scenario_root(run_dir, cfg, args.scenario_set)
    print(f"Scenario corpus: {scenario_root}")
    scenarios = load_eval_scenarios(scenario_root)
    if not scenarios:
        raise ValueError("No scenarios found")
    eval_scenarios = scenarios[: args.n_episodes] if args.n_episodes > 0 else scenarios
    print(f"Scenarios: {len(scenarios)} available, evaluating {len(eval_scenarios)}")

    # THE CORPUS CONTENT IS AN INVISIBLE INPUT unless it is hashed here. The
    # eval cache key covers config + checkpoint + baseline, and the config names
    # the corpus by PATH -- so a corpus regenerated in place changes the result
    # while every stamp and key stays put. The trainers compute exactly this
    # hash; this is its sibling on the evaluation side. STAMPED, not keyed:
    # putting it in the cache key would change the key FORMULA and invalidate
    # every stored evaluation at once, the same reason `code_fingerprint` and
    # `train_hash` are not keyed on content.
    from wds.scenarios.library import scenario_list_hash
    _corpus = {"scenario_corpus_path": str(scenario_root),
               "scenario_corpus_hash": scenario_list_hash(scenarios),
               "scenario_corpus_n": len(scenarios),
               "scenario_corpus_evaluated_hash": (scenario_list_hash(eval_scenarios)
                                                  if len(eval_scenarios) != len(scenarios)
                                                  else scenario_list_hash(scenarios))}

    # CONTINUOUS SEVERITY BESIDE THE ORDINAL TIER. Tier CAPS burning nodes, and a
    # fire knocked down before its front reaches the cap burns fewer, so the
    # draw a tier asks for still varies within the tier. A result stratified by
    # tier alone mixes fires of different size.
    #
    # `conveyance_limited` rides along as the OVERLOAD STRATUM: kept in the
    # evaluation rather than filtered out of it, so graceful degradation under
    # genuine overload stays visible instead of being silently excluded.
    from wds.scenarios.severity import scenario_severity
    _sev = {}
    try:
        _sevfile = (scenario_root if scenario_root.is_dir() else scenario_root.parent) / "scenario_severity.json"
        _stored = (json.loads(_sevfile.read_text(encoding="utf-8")) or {}).get("scenarios", {})             if _sevfile.is_file() else {}
    except Exception:                                           # noqa: BLE001
        _stored = {}
    for _sp in eval_scenarios:
        _d = _sp.to_dict() if hasattr(_sp, "to_dict") else _sp
        _sid = str(_d.get("scenario_id"))
        _sev[_sid] = {**scenario_severity(_d),
                      **{k: v for k, v in (_stored.get(_sid) or {}).items()
                         if k in ("supply_ratio", "conveyance_limited", "supply_ratio_flow")}}

    # WERE THESE WEIGHTS TRAINED ON THE DESIGN AND CORPUS NOW ON DISK? The run's
    # frozen config names both by path, so if either is rewritten in place a
    # run directory can re-serve checkpoints trained on the old content with
    # nothing in the artifact saying so.
    _drift = provenance_drift(
        (run_spec.get("contracts") or {}),
        training_provenance(cfg, {f"{args.scenario_set}_scenarios_hash":
                                  _corpus["scenario_corpus_hash"],
                                  f"{args.scenario_set}_corpus_hash":
                                  _corpus["scenario_corpus_hash"]}))
    # UNVERIFIED and DRIFT are different claims and must not print alike: a run
    # dir without the design stamp cannot be checked, and treating "cannot
    # check" as a warning would train readers to ignore the line that matters.
    for _m in _drift:
        _hard = ("DRIFT" in _m)
        print(f"  {'[!]' if _hard else '[.]'} {_m}")

    if is_cont:
        from wds.envs.continuous import make_continuous_env

        params, apply_fn, action_fn = load_policy_cont(ckpt_path, cfg, action_spec)
        env = make_continuous_env(cfg, observation_map=obs_map, spec=action_spec)
    else:
        params, apply_fn, action_fn = load_policy(run_dir, ckpt_path, cfg, catalog)
        env = make_env(cfg, observation_map=obs_map, catalog=catalog)

    t0 = time.time()
    results = evaluate(eval_scenarios, env, params, apply_fn, action_fn)
    env.close()
    print(f"Evaluation completed in {time.time() - t0:.1f}s")

    paired = paired_vs_do_nothing(_LAST_EPISODES, cfg, str(baseline_path) if baseline_path else "",
                                  catalog_hash=catalog.hash(), env_cfg=cfg.get("env", {}),
                                  corpus_hash=_corpus["scenario_corpus_hash"],
                                  corpus_path=str(_corpus.get("scenario_corpus_path") or ""))
    output = {
        "run_dir": str(run_dir),
        "algorithm": "ppo",
        "action_space_type": space,
        "action_catalog_md_hash": catalog.hash(),
        **({"action_spec_cont_hash": action_spec.hash(),
            "n_continuous_actions": action_spec.n} if is_cont else {}),
        "checkpoint": str(ckpt_path),
        "scenario_set": args.scenario_set,
        "n_scenarios_available": len(scenarios),
        "seed": args.seed,
        "reward_fingerprint": reward_fingerprint(cfg.get("env", {}), cfg.get("action_space")),
        "code_fingerprint": code_fingerprint(*_CODE_FILES),
        "design_fingerprint": design_fingerprint(cfg.get("env", {})),
        "demand_model": str(cfg.get("env", {}).get("demand_model", "PDA")).upper(),
        **_corpus,
        # What the CHECKPOINT was trained on, and how it differs from what this
        # evaluation just ran on. Empty list == verified agreement.
        "training_provenance": (run_spec.get("contracts") or {}),
        "provenance_drift": _drift,
        "results": results.to_dict(),
        "paired_vs_do_nothing": paired,
        # band_full / band_quiet / termination_reason: without them a band
        # experiment's PRIMARY endpoint is not recoverable from this file, and
        # survival would have to be inferred from episode_length.
        "per_episode": [{"scenario_id": r.get("scenario_id"),
                         "episode_return": r.get("episode_return"),
                         "episode_length": r.get("episode_length"),
                         "band_full": r.get("band_full"),
                         "band_quiet": r.get("band_quiet"),
                         # objective endpoints
                         "band_horizon": r.get("band_horizon"),
                         "band_deficit_live": r.get("band_deficit_live"),
                         "band_deficit_horizon": r.get("band_deficit_horizon"),
                         "survived": r.get("survived"),
                         "zero_violation_day": r.get("zero_violation_day"),
                         "termination_reason": r.get("termination_reason"),
                         "min_pressure_m": r.get("min_pressure_m"),
                         "fire_flow_ratio": r.get("fire_flow_ratio"),
                         # Continuous severity beside the tier; see above.
                         "peak_draw_lps": _sev.get(str(r.get("scenario_id")), {}).get("peak_draw_lps"),
                         "tier": _sev.get(str(r.get("scenario_id")), {}).get("tier"),
                         "supply_ratio": _sev.get(str(r.get("scenario_id")), {}).get("supply_ratio"),
                         "conveyance_limited": _sev.get(str(r.get("scenario_id")), {}).get("conveyance_limited")}
                        for r in _LAST_EPISODES],
        "severity_strata": _severity_strata(_LAST_EPISODES, _sev),
    }
    output_path.write_text(json.dumps(output, indent=2))
    mark_done(output_path, eval_hash)
    print(f"\nResults saved to: {output_path}")

    extra = []
    if np.isfinite(results.mean_actions_changed_per_step):
        n_heads = action_spec.n if is_cont else catalog.n_actuators
        extra += ["\nControl Activity:", f"  Actions changed/step: {results.mean_actions_changed_per_step:.1f} / {n_heads}"]
    # The PAIRED delta is the crossing criterion, so print it: an unpaired
    # difference of means across mismatched scenario subsets can reverse sign,
    # and a number left only in the JSON goes unread.
    if paired.get("n_paired"):
        # The VERDICT is read off the CLEAN set: a baseline that failed to
        # converge is a broken reference, not a win for the policy.
        head = paired.get("clean") or paired
        conv = paired.get("convergence", {})
        crossed = "CROSSED" if head["delta_ci_low"] > 0 else (
            "not crossed" if head["delta_ci_high"] < 0 else "inconclusive (CI spans 0)")
        extra += [
            "\nPaired vs do-nothing (common random numbers, joined by scenario_id):",
            f"  delta_mean: {head['delta_mean']:+.2f}  "
            f"95% CI [{head['delta_ci_low']:+.2f}, {head['delta_ci_high']:+.2f}]  -> {crossed}",
            f"  median: {head['delta_median']:+.2f}   win rate: {head['win_rate']:.1%}   "
            f"W/L/T: {head.get('wins','?')}/{head.get('losses','?')}/{head.get('ties','?')}"
            f" (ties {head.get('tie_fraction', float('nan')):.0%})   "
            f"sign-test p: {head.get('sign_test_p', float('nan')):.2e} "
            f"{head.get('sign_test_direction','?')} [ties as losses]; "
            f"{head.get('sign_test_p_ties_excluded', float('nan')):.2e} "
            f"{head.get('sign_test_direction_ties_excluded','?')} [ties excluded]   "
            f"n_paired: {head['n_paired']} of {paired['n_policy_episodes']} episodes",
            f"  baseline: {paired['baseline_file']}",
        ]
        if conv.get("baseline_failures_excluded"):
            # `threshold_m` is None on a bar whose rule is the solver's own
            # status. Formatting None with :g raises, which would kill the whole
            # printed block after the JSON is already written.
            _rule = (f"< {conv['threshold_m']:g} m" if conv.get("threshold_m") is not None
                     else "solver status: termination_reason == pda_failure")
            extra += [
                f"  excluded {conv['baseline_failures_excluded']} episode(s) whose BASELINE "
                f"failed to converge ({_rule}) -- unreliable reference;",
                f"    including them the mean would read {paired['delta_mean']:+.2f} "
                f"[{paired['delta_ci_low']:+.2f}, {paired['delta_ci_high']:+.2f}]",
            ]
        if conv.get("policy_failures_kept"):
            extra.append(f"  {conv['policy_failures_kept']} POLICY episode(s) failed to "
                         "converge and are KEPT (a collapse is a real outcome)")
        if paired.get("n_unmatched"):
            extra.append(f"  WARNING: {paired['n_unmatched']} episode(s) had no baseline twin")
        if paired.get("per_tier"):
            extra.append("  per tier (an aggregate can hide a reversal):")
            for t, d in paired["per_tier"].items():
                extra.append(f"    tier {t}: n={d['n']:3d}  delta {d['delta_mean']:+.2f}  "
                             f"[{d['delta_ci_low']:+.2f}, {d['delta_ci_high']:+.2f}]")
        ep = paired.get("endpoints") or {}
        if ep.get("n_paired"):
            extra.append("\n  OBJECTIVE ENDPOINTS, paired by scenario id (positive = policy better):")

            def _line(name, d, unit=""):
                if not d or "unavailable" in d:
                    extra.append(f"    {name}: UNAVAILABLE -- {(d or {}).get('unavailable', '?')}")
                    return
                extra.append(
                    f"    {name}: {d['delta_mean']:+.4f}{unit} [{d['delta_ci_low']:+.4f}, "
                    f"{d['delta_ci_high']:+.4f}]  median {d['delta_median']:+.4f}  "
                    f"W/L/T {d['wins']}/{d['losses']}/{d['ties']}  p {d['sign_test_p']:.2e} "
                    f"{d['sign_test_direction']} [ties as losses]")
            _line("band deficit (m, horizon-normalised)", ep.get("band_deficit_horizon"), " m")
            if ep.get("band_deficit_horizon") and "policy_mean_m" in ep["band_deficit_horizon"]:
                extra.append(f"      policy {ep['band_deficit_horizon']['policy_mean_m']:.4f} m vs "
                             f"do-nothing {ep['band_deficit_horizon']['baseline_mean_m']:.4f} m")
            _line("band compliance (horizon-normalised)", ep.get("band_horizon"))
            _line("band_full on both-survive days", ep.get("band_full_both_survive"))
            sv = ep.get("survival")
            if sv:
                extra.append(
                    f"    survival: policy {sv['policy_survivors']} vs do-nothing "
                    f"{sv['baseline_survivors']} of {sv['n']}  discordant {sv['policy_only']}/"
                    f"{sv['baseline_only']} (policy-only/baseline-only)  McNemar p "
                    f"{sv['mcnemar_p']:.2e} {sv['direction']}  (attainable floor "
                    f"{sv['attainable_p_floor']:.2e})")
            zv = ep.get("zero_violation_days")
            if zv:
                extra.append(f"    zero-violation days: policy {zv['policy']} vs do-nothing "
                             f"{zv['baseline']} of {zv['n']}")
        for w in paired.get("warnings", []):
            extra.append(f"  WARNING: {w}")
        for n in paired.get("notes", []):
            extra.append(f"  note: {n}")
    else:
        extra += ["\nPaired vs do-nothing: UNAVAILABLE — "
                  f"{paired.get('skipped', 'unknown reason')}"]
    print_eval_summary(results.to_dict(), "PPO Multi-Discrete", args.scenario_set, extra_lines=extra)


if __name__ == "__main__":
    main()
