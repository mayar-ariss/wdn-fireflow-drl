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

Writes ``<run_dir>/eval_md_<scenario_set>.json``.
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
from scripts.paired_stats import (do_nothing_strata, paired_delta_stats, paired_endpoints,
                                  severity_strata)
from scripts.common import configure_logging
from scripts.provenance import (
    design_fingerprint, design_mismatch, reward_fingerprint, code_fingerprint, code_mismatch,
    training_provenance, provenance_drift, eval_stack_files
)
from scripts.runs import compute_input_hash, mark_done, resolve_checkpoint, should_skip
from wds.paths import (
    NETWORK, _assert_pinned_network, _guard_network_path, network_name_from_config,
    resolve_scenario_path, resolve_spec_dir
)

#: Stamped, never keyed (see `code_fingerprint`). Shared with eval_baselines.py
#: so the paired stamps match.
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
            # quiet steps only: over fire steps the band mean mostly measures
            # whether the fire was servable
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
            # horizon-normalised so a dying episode is not scored over fewer steps:
            # dead steps count as out of band and at the hinge cap (metres)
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


def default_baseline_path(cfg: Dict[str, Any]):
    """``runs/<net>/baselines_md/baseline_results_md_full.json``, or None.

    Relative to the repo root; the caller resolves it against :data:`ROOT`, since a
    CWD-relative path would silently leave the paired block empty.
    """
    try:
        return Path("runs") / network_name_from_config(cfg) / "baselines_md" / "baseline_results_md_full.json"
    except Exception:                                            # noqa: BLE001
        return None


def paired_vs_do_nothing(episode_results: List[Dict[str, Any]], cfg: Dict[str, Any],
                         baseline_path: str = "", catalog_hash: str = "",
                         env_cfg: Dict[str, Any] | None = None,
                         corpus_hash: str = "") -> Dict[str, Any]:
    """Common-random-numbers comparison: policy return minus do-nothing return,
    joined PER SCENARIO ID against a do-nothing ``*_full.json``.

    Pairing subtracts the scenario lottery, the dominant variance term, and
    cannot compare different tier mixes as a difference of means can. The
    baseline must be measured under the same reward; pass ``--baseline`` when
    ``runs/<net>/baselines_md/`` holds another.

    Never returns a silent ``{}``: when it cannot pair, it says why, so an
    unpopulated block is visible instead of looking like "no baseline exists".
    """
    import json as _json
    from pathlib import Path as _Path

    if not episode_results:
        return {"skipped": "no episodes"}
    try:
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

    # The eval replays the run's frozen config while the bar uses the current
    # env_hinge.yaml, so the rewards can differ. Warns rather than refuses.
    warnings: list = []
    # Notes: harmless or uncheckable conditions (mostly absent stamps), kept out
    # of `warnings` so warnings stay worth reading.
    notes: list = []
    want_rf = (reward_fingerprint(env_cfg or {}, cfg.get("action_space"))
               if env_cfg is not None else None)
    got_rf = doc.get("reward_fingerprint")
    if want_rf is not None and got_rf != want_rf:
        # "<keyset>:<payload>". A differing keyset (or no stamp) means the two
        # cannot be compared -- that is not evidence of a different reward.
        want_ks = want_rf.split(":")[0] if ":" in want_rf else None
        got_ks = got_rf.split(":")[0] if got_rf and ":" in got_rf else None
        if want_ks is None or got_ks is None or want_ks != got_ks:
            warnings.append(f"reward fingerprints NOT COMPARABLE (different keyset: "
                            f"policy {want_rf} vs baseline {got_rf}) -- re-stamp the "
                            "baseline with the current eval_baselines.py to check the "
                            "generation; this is NOT itself evidence of a mismatch")
        else:
            warnings.append(f"REWARD GENERATION MISMATCH: policy {want_rf} vs baseline "
                            f"{got_rf} -- these returns are on different scales, the "
                            "delta is meaningless")
    # The reward fingerprint does not cover the design; see `design_fingerprint`.
    _got_df = doc.get("design_fingerprint")
    dm = design_mismatch(design_fingerprint(env_cfg or {}), _got_df)
    if dm:
        # An absent stamp is a note; only a detected difference is a warning.
        (notes if not _got_df else warnings).append(dm)
    # Neither fingerprint sees the code; this makes stale artifacts visible.
    _got_cf = doc.get("code_fingerprint")
    cm = code_mismatch(code_fingerprint(*_CODE_FILES), _got_cf)
    if cm:
        (notes if not _got_cf else warnings).append(cm)

    # Scenario ids repeat across corpora, so only a content hash detects a
    # corpus mismatch.
    _got_ch = doc.get("scenario_corpus_hash")
    if corpus_hash and corpus_hash != _got_ch:
        warnings.append(
            f"SCENARIO CORPUS MISMATCH: policy scored {corpus_hash[:23]}..., baseline "
            f"scored {str(_got_ch)[:23]}.... Scenario ids are shared across corpora, so this "
            f"pairing joined rows that are not the same scenario. Re-measure the bar on "
            f"{doc.get('scenario_corpus_path') or 'this corpus'}.")
    if catalog_hash and doc.get("action_catalog_md_hash") not in (None, catalog_hash):
        # The do-nothing bar is all-hold, so its only catalog dependence is the
        # head count, which matching designs fix: a note then, not a warning.
        # Not true of max_pumps_valves, which is fully catalog-dependent.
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
    # A failed baseline episode is a broken reference that would hand the policy
    # a free delta, so it is dropped from `clean`. One-sided: a failed policy
    # episode is a real outcome and is kept. A bar stamped
    # `convergence_failure_threshold: None` uses the solver's status, no threshold.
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

    # Per tier, because an aggregate can hide a reversal.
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
        # The objective's endpoints, paired by scenario id. The return delta is
        # not the headline: it can be positive while band is worse.
        "endpoints": paired_endpoints(
            episode_results, details,
            horizon=int((env_cfg or {}).get("horizon_steps", 288)),
            exclude_ids=base_failed),
        # The same endpoints by what do-nothing did on each scenario: the severity strata.
        "by_do_nothing_outcome": do_nothing_strata(
            episode_results, details,
            horizon=int((env_cfg or {}).get("horizon_steps", 288)),
            exclude_ids=base_failed),
        # The headline figure: baseline-convergence-failure episodes removed.
        "clean": paired_delta_stats(clean),
        "convergence": {"threshold_m": thr,
                        "baseline_failures_excluded": len(base_failed & set(ref) &
                                                          {str(r.get("scenario_id"))
                                                           for r in episode_results}),
                        "policy_failures_kept": int(policy_failed)},
        "per_tier": per_tier,
        "n_policy_episodes": len(episode_results),
        "n_baseline_episodes": len(ref),
        "n_unmatched": int(unmatched),
        # The all-episodes figure (baseline failures included); six keys only,
        # to keep the stored schema.
        **{k: v for k, v in paired_delta_stats(deltas).items()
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


def load_policy_cont(ckpt_path: Path, cfg: Dict[str, Any], action_spec):
    """``(params, apply_fn, action_fn)`` for a CONTINUOUS checkpoint.

    Greedy is the Gaussian's mode; the mask argument is ignored (a continuous
    policy has none -- the rate limit is applied to the action by the env).
    """
    from rl.model_factory import build_actor_critic_cont
    from rl.networks_cont import eval_action_cont

    with open(ckpt_path, "rb") as f:
        params = pickle.load(f)["params"]
    network = build_actor_critic_cont(
        cfg.get("network", {}), n_actions=action_spec.n, spec_dir=resolve_spec_dir(cfg),
        init_log_std=float(cfg.get("ppo", {}).get("init_log_std", -1.2)),
        min_log_std=float(cfg.get("ppo", {}).get("min_log_std", -1.9)))

    # Jitted: ~10x faster than eager at batch 1. Not bit-identical (~1e-7
    # relative, far below checkpoint noise), but near the termination threshold
    # it can move an episode's end by one step.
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

    network = build_actor_critic_md(
        cfg.get("network", {}),
        n_actuators=catalog.n_actuators,
        max_levels=catalog.max_levels,
        action_nvec=catalog.action_nvec,
        spec_dir=resolve_spec_dir(cfg),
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
    # Default 0 = all scenarios: a prefix has a different tier mix than the
    # full-set bar and can reverse sign.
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

    # A non-default checkpoint gets its own file (eval_md_<set>_<step>.json, the
    # summariser's convention) so it cannot overwrite the final's result.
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

    # Resolve both before the fingerprint; the baseline against ROOT, not the CWD.
    ckpt_path = resolve_checkpoint(run_dir, args.checkpoint or None, algorithm="ppo")
    baseline_path = Path(args.baseline) if args.baseline else default_baseline_path(cfg)
    if baseline_path is not None and not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path

    # The eval parameters and the baseline's bytes are keyed, so changing
    # --n-episodes or re-measuring the bar re-runs. `ckpt_path`, not the
    # lexicographically last checkpoint.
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

    # The config names the corpus by path, so hash its content. Stamped, not
    # keyed, like `code_fingerprint`.
    from wds.scenarios.library import scenario_list_hash
    _corpus = {"scenario_corpus_path": str(scenario_root),
               "scenario_corpus_hash": scenario_list_hash(scenarios),
               "scenario_corpus_n": len(scenarios),
               "scenario_corpus_evaluated_hash": (scenario_list_hash(eval_scenarios)
                                                  if len(eval_scenarios) != len(scenarios)
                                                  else scenario_list_hash(scenarios))}

    # Continuous severity beside the tier, since the draw still varies within a
    # tier. `conveyance_limited` marks the overload stratum, kept, not filtered.
    from wds.scenarios.severity import scenario_severity
    from wds.scenarios.library import load_stamped
    _sev = {}
    _sevfile = (scenario_root if scenario_root.is_dir() else scenario_root.parent) / "scenario_severity.json"
    # refused when computed from another corpus: it would label other fires
    _stored = (load_stamped(_sevfile, _corpus["scenario_corpus_hash"]).get("scenarios", {})
               if _sevfile.is_file() else {})
    for _sp in eval_scenarios:
        _d = _sp.to_dict() if hasattr(_sp, "to_dict") else _sp
        _sid = str(_d.get("scenario_id"))
        _sev[_sid] = {**scenario_severity(_d),
                      **{k: v for k, v in (_stored.get(_sid) or {}).items()
                         if k in ("supply_ratio", "conveyance_limited", "supply_ratio_flow")}}

    # Were these weights trained on the design and corpus now on disk? The
    # frozen config names both only by path.
    _drift = provenance_drift(
        (run_spec.get("contracts") or {}),
        training_provenance(cfg, {f"{args.scenario_set}_scenarios_hash":
                                  _corpus["scenario_corpus_hash"],
                                  f"{args.scenario_set}_corpus_hash":
                                  _corpus["scenario_corpus_hash"]}))
    # Drift prints as [!], unverified as [.]: "cannot check" is not a mismatch.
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
                                  corpus_hash=_corpus["scenario_corpus_hash"])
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
        **_corpus,
        # What the checkpoint was trained on, and how it differs from what this
        # evaluation just ran on. Empty list == verified agreement.
        "training_provenance": (run_spec.get("contracts") or {}),
        "provenance_drift": _drift,
        "results": results.to_dict(),
        "paired_vs_do_nothing": paired,
        # per-episode endpoints, so band and survival are recoverable from this file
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
        "severity_strata": severity_strata(_LAST_EPISODES, _sev),
    }
    output_path.write_text(json.dumps(output, indent=2))
    mark_done(output_path, eval_hash)
    print(f"\nResults saved to: {output_path}")

    extra = []
    if np.isfinite(results.mean_actions_changed_per_step):
        n_heads = action_spec.n if is_cont else catalog.n_actuators
        extra += ["\nControl Activity:", f"  Actions changed/step: {results.mean_actions_changed_per_step:.1f} / {n_heads}"]
    # Print the paired delta, the crossing criterion; a number left only in the
    # JSON goes unread.
    if paired.get("n_paired"):
        # The verdict uses the clean set: a failed baseline is a broken reference.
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
            # `threshold_m` is None under the solver-status rule; :g on None raises.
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
            extra.append("  by do-nothing outcome (severity strata):")
            for g, d in (paired.get("by_do_nothing_outcome") or {}).items():
                dd, sv = d.get("band_deficit_horizon") or {}, d.get("survival") or {}
                extra.append(
                    f"    {g:8s} n={d.get('n_paired', 0):3d}  band deficit delta "
                    + (f"{dd['delta_mean']:+.4f} m [{dd['delta_ci_low']:+.4f}, {dd['delta_ci_high']:+.4f}]"
                       if "delta_mean" in dd else dd.get("unavailable", "n/a"))
                    + (f"  survival {sv['policy_survivors']} vs {sv['baseline_survivors']}" if sv else ""))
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
