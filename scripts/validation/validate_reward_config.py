#!/usr/bin/env python
"""Preflight validation for reward configuration in emergency mode.

This script validates that a training configuration has appropriate settings
for emergency (wildfire) scenarios where life safety > operational efficiency.

Usage:
    python scripts/validation/validate_reward_config.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml
    python scripts/validation/validate_reward_config.py --config data/networks/morganfield/configs/3_gnn_ppo_no_skip_md.yaml

Exit codes:
    0 - Configuration looks good for emergency mode
    1 - Errors found (must fix before training)
"""

from __future__ import annotations


# --- repo-root bootstrap -------------------------------------------------
# Running this file as `python scripts/.../x.py` puts the script's own
# directory (not the repo root) on sys.path; if another checkout of this
# framework is pip-installed in the active environment, absolute imports
# (scripts/wds/rl) would silently resolve there. Pin this
# repo's root to the front of sys.path so this repo always imports
# itself.
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# -------------------------------------------------------------------------

import argparse
import sys
from pathlib import Path
from typing import List

from scripts.common import load_config


def validate_emergency_config(config_path: str) -> tuple[List[str], List[str]]:
    """Check config for emergency mode appropriateness.

    Returns:
        Tuple of (errors, warnings)
    """
    config = load_config(Path(config_path))

    env = config.get("env", {})
    warnings: List[str] = []
    errors: List[str] = []

    # === THE LIVE REWARD (income indicator / demand-weighted hinge) ===
    #
    # Check only keys `EpanetControlEnv` actually reads. A preflight that fails
    # on a correct config is worse than no preflight: it trains people to
    # ignore it.

    mode = str(env.get("band_score_mode", "indicator"))
    floor = env.get("service_pressure_min_m")
    cap = env.get("service_pressure_max_m")

    if floor is None:
        errors.append("ERROR: service_pressure_min_m not set - the band floor is the reward")
    if cap is None:
        errors.append("ERROR: service_pressure_max_m not set - the band ceiling is the reward")
    if floor is not None and cap is not None and float(cap) <= float(floor):
        errors.append(f"ERROR: service_pressure_max_m ({cap}) <= service_pressure_min_m ({floor})")

    # THE DOMINANCE ARITHMETIC, the invariant the env itself raises on: dying
    # must never be cheaper than surviving. `EpanetControlEnv` asserts this at
    # construction; checking it here means a config fails at preflight rather
    # than three minutes into a run.
    charge = env.get("absorbing_charge_per_step", env.get("step_penalty_clip"))
    clip = env.get("step_penalty_clip")
    if mode == "demand_weighted_hinge":
        live_min = float(env.get("in_band_bonus_weight", 1.0)) * float(env.get("hinge_cap_m", 25.0))
        if clip is not None:
            live_min = min(live_min, float(clip))
        if charge is None:
            errors.append("ERROR: absorbing_charge_per_step unset under the hinge reward")
        elif float(charge) + 1e-9 < live_min:
            errors.append(
                f"ERROR: absorbing_charge_per_step ({charge}) < the worst attainable live "
                f"step ({live_min:g}) - an early death would be CHEAPER than surviving")
        if float(env.get("fire_reward_weight", 0.0)) != 0.0:
            warnings.append(
                "WARNING: fire_reward_weight != 0 under the hinge reward - the fire is "
                "already priced through the demand weights, so this double-counts it")
    else:
        live_max = (float(env.get("in_band_bonus_weight", 2.0))
                    + float(env.get("fire_reward_weight", 10.0)))
        if clip is not None and float(clip) < live_max:
            warnings.append(
                f"WARNING: step_penalty_clip ({clip}) < the live reward maximum ({live_max:g}) "
                "- the clip BINDS and silently truncates the income it is meant to bound")
        if float(env.get("in_band_bonus_weight", 0.0)) == 0.0:
            errors.append("ERROR: in_band_bonus_weight is 0 - band compliance is unpriced")

    # PDA is part of the contract: a required pressure below the band floor means
    # the reward scores a band the delivery physics does not enforce.
    if str(env.get("demand_model", "PDA")).upper() == "PDA":
        req = env.get("pda_required_pressure")
        if req is None:
            warnings.append("WARNING: pda_required_pressure not set; the env default is used")
        elif floor is not None and abs(float(req) - float(floor)) > 1e-9:
            warnings.append(
                f"WARNING: pda_required_pressure ({req}) != service_pressure_min_m ({floor}) "
                "- the delivery threshold and the scored floor disagree")

    if env.get("terminate_below_m") is None:
        warnings.append("WARNING: terminate_below_m not set - no collapse gate")

    # keys that are not EpanetControlEnv parameters: set here, read nowhere,
    # dropped by make_env
    retired = [k for k in ("negative_pressure_weight", "energy_cost_weight",
                           "switching_cost_weight", "tank_reserve_weight",
                           "over_pressure_weight", "fire_penalty_weight",
                           "fire_penalty_normalization", "leakage_weight",
                           "smoothness_weight", "restoration_shaping_weight")
               if k in env]
    if retired:
        warnings.append(
            f"WARNING: {len(retired)} unused reward key(s) present and IGNORED by the env "
            f"({', '.join(retired)}) - make_env filters by signature and drops them")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate reward config for emergency mode")
    parser.add_argument("--config", default="data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml", help="Path to config file")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        return 1

    print(f"Reward Config Validation: {config_path}")

    errors, warnings = validate_emergency_config(str(config_path))

    if errors:
        print(f"\n{'!'*60}")
        print("ERRORS (must fix before training):")
        for e in errors:
            print(f"  {e}")

    if warnings:
        print(f"\n{'!'*60}")
        print("WARNINGS (review before training):")
        for w in warnings:
            print(f"  {w}")

    if not errors and not warnings:
        print("\n" + "="*60)
        print("PASS: Configuration looks good for emergency mode")
        print("="*60)
    elif errors:
        print(f"\n{'!'*60}")
        print("FAIL: Fix errors before proceeding with training")
        print(f"{'!'*60}")
        return 1
    else:
        print(f"\n{'='*60}")
        print("PASS with warnings: Review warnings before proceeding")
        print(f"{'='*60}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
