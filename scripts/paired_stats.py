"""Paired statistics of a policy against a baseline, joined by scenario id.

The research result lives here: sign tests, paired deltas, survival and the
band endpoints the objective is stated on. ``scripts/eval_policy.py`` reads
the files and runs the mismatch checks; this module only computes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np


def mean_ci(vals) -> Tuple[float, float, float]:
    """``(mean, ci_low, ci_high)``: normal-approximation 95 % CI on the sample
    std (ddof=1). One value has no interval (NaN bounds); none has no mean either."""
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return (float("nan"),) * 3
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
    return (m, m - 1.96 * se, m + 1.96 * se)


def seed_ci(vals) -> Tuple[float, float, float]:
    """``(mean, ci_low, ci_high)`` over training seeds: a Student t 95 % interval, since
    ``mean_ci``'s 1.96 is far too narrow for a handful of values. Needs two."""
    from scipy.stats import t

    v = np.asarray(vals, dtype=np.float64)
    half = float(t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
    return float(v.mean()), float(v.mean()) - half, float(v.mean()) + half


def horizon_endpoints(bands, defs, n_steps: int, horizon: int, cap: float,
                      reason: str) -> Dict[str, Any]:
    """One episode's objective endpoints from its per-step band fractions and
    band deficits (metres).

    Horizon-normalised so a dying episode is not scored over fewer steps: dead
    steps count as out of band and at the hinge ``cap``, whatever ended the
    episode, a solver failure included. An empty series gives None.
    """
    H = float(max(int(horizon), 1))
    survived = reason == "horizon" and n_steps >= int(horizon)
    return {
        "survived": bool(survived),
        "band_horizon": float(np.mean(bands)) * len(bands) / H if bands else None,
        "band_deficit_live": float(np.mean(defs)) if defs else None,
        "band_deficit_horizon": ((float(np.sum(defs)) + float(cap) * max(0.0, H - len(defs))) / H
                                 if defs else None),
        "zero_violation_day": bool(survived and bands and min(bands) >= 1.0 - 1e-12),
    }


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial p-value for `wins` of `n` paired comparisons.

    Used because the deltas are heavy-tailed: one collapse or a few rescues can
    carry a mean whose CI spans zero. `math.comb` avoids a scipy dependency.
    `n` is wins + losses: a tie carries no direction.
    """
    if n <= 0:
        return float("nan")
    tail = sum(math.comb(n, k) for k in range(min(wins, n - wins) + 1))
    return min(1.0, 2.0 * tail / (2.0 ** n))


def paired_delta_stats(vals) -> Dict[str, Any] | None:
    """Mean/CI/median plus the exact sign test over the non-tied pairs, with direction.

    Ties are left out because the best policy ties on every day do-nothing already
    keeps in band: counted as losses, they call a policy that never loses worse.
    ``win_rate`` is over all pairs; read it beside ``tie_fraction``.
    """
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return None
    mean, lo, hi = mean_ci(v)
    wins = int((v > 0).sum())
    losses = int((v < 0).sum())
    ties = int(v.size) - wins - losses
    return {"n_paired": int(v.size), "delta_mean": mean,
            "delta_ci_low": lo, "delta_ci_high": hi,
            "delta_median": float(np.median(v)),
            "win_rate": float(wins / v.size),
            "wins": wins, "losses": losses, "ties": ties,
            "tie_fraction": float(ties / v.size),
            "sign_test_p": sign_test_p(wins, wins + losses),
            "sign_test_direction": "for" if wins > losses else ("against" if losses > wins else "tie")}


def verdict(e: Dict[str, Any]) -> str:
    """The mean alone can call a tail-carried result a crossing; name which statistics agree."""
    sure = e["sign_test_p"] < 0.05                  # False on NaN: nothing but ties
    if e["delta_ci_low"] > 0:
        if sure and e["sign_test_direction"] == "for":
            return "CROSSED (mean and sign test agree)"
        return "crossed on the MEAN only, TAIL-CARRIED" + (" -- sign test is AGAINST" if sure else "")
    return "not crossed" if e["delta_ci_high"] < 0 else "inconclusive (CI spans 0)"


def headline(block: Dict[str, Any]) -> Dict[str, Any]:
    """The paired band deficit of a ``paired_vs_*`` block (positive = better), or ``{"unavailable": why}``.

    Never the return: a solver failure can end a day uncharged, so a crashed day scores
    well on it, while the band deficit counts the missing steps at the cap.
    """
    ends = block.get("endpoints") or {}
    return ends.get("band_deficit_horizon") or {
        "unavailable": block.get("skipped") or ends.get("skipped") or "the file carries no band deficit"}


def verdict_line(head: Dict[str, Any]) -> str:
    """:func:`headline` in one line; every script that states a result prints this one."""
    if "unavailable" in head:
        return f"UNAVAILABLE -- {head['unavailable']}"
    return (f"band deficit cut by {head['delta_mean']:+.2f} m [{head['delta_ci_low']:+.2f}, {head['delta_ci_high']:+.2f}]  "
            f"n={head['n_paired']}  med {head['delta_median']:+.2f}  W/L/T {head['wins']}/{head['losses']}/{head['ties']}  "
            f"p={head['sign_test_p']:.2g}  -> {verdict(head)}")


def survived(row: Dict[str, Any]) -> bool | None:
    """Survival from ``termination_reason``; None if undecidable.

    A solver failure is undecidable, not a death: under
    ``solver_failure_is_truncation`` the reward does not charge it.
    """
    reason = str(row.get("termination_reason") or "")
    return None if reason in ("", "pda_failure") else reason == "horizon"


def paired_endpoints(policy_rows: List[Dict[str, Any]], baseline_rows: List[Dict[str, Any]],
                     horizon: int, exclude_ids: set | None = None) -> Dict[str, Any]:
    """The endpoints the objective is stated on, paired by scenario id -- not
    the return.

    * ``band_deficit_horizon`` -- demand-weighted band deficit (metres), dead
      steps at the hinge cap; delta = baseline - policy so POSITIVE = better.
    * ``band_horizon`` -- two-sided count compliance x L/horizon (dead steps
      out of band); delta = policy - baseline.
    * ``survival`` -- exact McNemar on the discordant pairs.
    * ``zero_violation_days`` -- count of days fully in band AND survived.
    * ``band_full_both_survive`` -- band_full on the scenarios BOTH sides
      survive (equal lengths, so no conditioning artifact).

    An endpoint the baseline does not carry is reported as unavailable with the
    re-measurement instruction, never silently skipped.
    """
    ref = {str(r.get("scenario_id")): r for r in baseline_rows if r.get("scenario_id") is not None}
    out: Dict[str, Any] = {"n_baseline": len(ref), "horizon": int(horizon)}
    # One-sided, as on the return path: a failed baseline solve is a broken
    # reference and is dropped; a failed policy episode is a real outcome and is kept.
    _drop = {str(s) for s in (exclude_ids or set())}
    _drop |= {sid for sid, r in ref.items() if survived(r) is None}
    pairs = [(p, ref[str(p.get("scenario_id"))]) for p in policy_rows
             if str(p.get("scenario_id")) in ref and str(p.get("scenario_id")) not in _drop]
    out["n_paired"] = len(pairs)
    out["baseline_failures_excluded"] = len(
        _drop & {str(p.get("scenario_id")) for p in policy_rows} & set(ref))
    if not pairs:
        out["skipped"] = ("no scenario ids in common" if not ref else
                          "every paired scenario was excluded as a broken baseline reference")
        return out

    def _value(r, key):
        v = r.get(key)
        return None if v is None or np.isnan(v) else float(v)

    _bh, _dh = (lambda r: _value(r, "band_horizon")), (lambda r: _value(r, "band_deficit_horizon"))

    def _why(vals, field: str, how: str) -> Dict[str, str]:
        """Why an endpoint is unavailable; too few pairs is not a missing field."""
        if len(pairs) < 5:
            return {"unavailable": f"only {len(pairs)} paired scenario(s)"}
        if not vals:
            return {"unavailable": f"one side carries no {field} -- {how}"}
        return {"unavailable": f"only {len(vals)} of {len(pairs)} pairs carry {field}"}

    d_band = [(_bh(p) - _bh(b)) for p, b in pairs if _bh(p) is not None and _bh(b) is not None]
    out["band_horizon"] = (paired_delta_stats(d_band) if len(d_band) >= 5 else
                           _why(d_band, "band_horizon",
                                "re-run eval_baselines.py --force"))

    d_def = [(_dh(b) - _dh(p)) for p, b in pairs if _dh(p) is not None and _dh(b) is not None]
    out["band_deficit_horizon"] = (paired_delta_stats(d_def) if len(d_def) >= 5 else
                                   _why(d_def, "band_deficit_horizon",
                                        "re-run eval_baselines.py --force under this env"))
    if len(d_def) >= 5:
        out["band_deficit_horizon"]["policy_mean_m"] = float(np.mean([_dh(p) for p, _ in pairs if _dh(p) is not None]))
        out["band_deficit_horizon"]["baseline_mean_m"] = float(np.mean([_dh(b) for _, b in pairs if _dh(b) is not None]))

    sv = [(survived(p), survived(b)) for p, b in pairs]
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
            "mcnemar_p": sign_test_p(pol_only, k) if k else float("nan"),
            "direction": ("for" if pol_only > base_only else ("against" if base_only > pol_only else "tie")),
            # the smallest p attainable with k discordants all one way; a row
            # with p at its floor is underpowered, not negative
            "attainable_p_floor": (min(1.0, 2.0 / (2.0 ** k)) if k else float("nan")),
        }
        # band_full on scenarios both survive: equal lengths, so the comparison
        # is not conditioned on how long each side lived
        both_bf = [(float(p["band_full"]) - float(b["band_full"])) for p, b in pairs
                   if survived(p) and survived(b)
                   and p.get("band_full") is not None and b.get("band_full") is not None]
        out["band_full_both_survive"] = (paired_delta_stats(both_bf) if len(both_bf) >= 5
                                         else {"unavailable": f"only {len(both_bf)} both-survive pairs"})
        # a policy solver failure is neither a survival nor a collapse; report it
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


def do_nothing_strata(policy_rows: List[Dict[str, Any]], baseline_rows: List[Dict[str, Any]],
                      horizon: int, exclude_ids: set | None = None) -> Dict[str, Any]:
    """The paired endpoints within each do-nothing outcome: ``clean`` (survived
    in band all day), ``deficit`` (survived, left the band) and ``collapse``.

    The severity strata. What do-nothing did is controller-independent and sees
    every cause of stress (fire draw, leaks, pump power loss); the fire-draw
    label sees only the first. A baseline solver failure falls in no stratum.
    """
    group: Dict[str, str] = {}
    for b in baseline_rows:
        s = survived(b)
        if s is not None:
            group[str(b.get("scenario_id"))] = (
                "collapse" if not s else ("clean" if b.get("zero_violation_day") else "deficit"))
    out: Dict[str, Any] = {}
    for g in ("clean", "deficit", "collapse"):
        ids = {sid for sid, v in group.items() if v == g}
        if ids:
            out[g] = paired_endpoints([p for p in policy_rows if str(p.get("scenario_id")) in ids],
                                      [b for b in baseline_rows if str(b.get("scenario_id")) in ids],
                                      horizon=horizon, exclude_ids=exclude_ids)
    return out


def severity_strata(episodes: List[Dict[str, Any]], sev: Dict[str, Any]) -> Dict[str, Any]:
    """Outcome by overload label. The severity strata proper are
    :func:`do_nothing_strata`, which need the bar.

    The ``conveyance_limited`` row is the overload stratum: kept and reported
    separately rather than dropped, so behaviour where no schedule can serve
    the request stays visible.
    """
    out: Dict[str, Any] = {"overload": {}}
    for flag in (True, False):
        ids = [e for e in episodes
               if bool((sev.get(str(e.get("scenario_id"))) or {}).get("conveyance_limited")) is flag]
        if not ids:
            continue
        out["overload"]["conveyance_limited" if flag else "within_supply"] = {
            "n": len(ids),
            "return_mean": float(np.mean([float(e.get("episode_return", 0.0)) for e in ids])),
            # via survived(): a bare length test would hard-code the horizon and
            # score solver failures as deaths
            "survived": int(sum(1 for e in ids if survived(e) is True))}
    return out
