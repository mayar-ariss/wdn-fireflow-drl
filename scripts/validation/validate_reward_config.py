#!/usr/bin/env python
"""Preflight validation for reward configuration in emergency mode.

Usage:
    python scripts/validation/validate_reward_config.py --config data/networks/morganfield/configs/h1_bar.yaml

Exit codes:
    0 - Configuration looks good for emergency mode
    1 - Errors found (must fix before training)
"""

from __future__ import annotations


# --- repo-root bootstrap -------------------------------------------------
# Pin this repo's root first so a pip-installed checkout cannot shadow scripts/wds/rl.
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

    # Live reward (demand-weighted hinge). Check only keys EpanetControlEnv reads,
    # so a correct config never fails.

    floor = env.get("service_pressure_min_m")
    cap = env.get("service_pressure_max_m")

    if floor is None:
        errors.append("ERROR: service_pressure_min_m not set - the band floor is the reward")
    if cap is None:
        errors.append("ERROR: service_pressure_max_m not set - the band ceiling is the reward")
    if floor is not None and cap is not None and float(cap) <= float(floor):
        errors.append(f"ERROR: service_pressure_max_m ({cap}) <= service_pressure_min_m ({floor})")

    # Dominance: dying must never be cheaper than surviving (the env asserts it too;
    # this fails at preflight instead of mid-run).
    if float(env.get("in_band_bonus_weight", 1.0)) <= 0.0:
        errors.append("ERROR: in_band_bonus_weight <= 0 - band compliance is unpriced")
    charge = env.get("absorbing_charge_per_step", env.get("step_penalty_clip"))
    clip = env.get("step_penalty_clip")
    live_min = float(env.get("in_band_bonus_weight", 1.0)) * float(env.get("hinge_cap_m", 25.0))
    if clip is not None:
        live_min = min(live_min, float(clip))
    if charge is None:
        errors.append("ERROR: absorbing_charge_per_step unset under the hinge reward")
    elif float(charge) + 1e-9 < live_min:
        errors.append(
            f"ERROR: absorbing_charge_per_step ({charge}) < the worst attainable live "
            f"step ({live_min:g}) - an early death would be CHEAPER than surviving")

    # a PDA required pressure off the band floor scores a band the physics does not enforce
    req = env.get("pda_required_pressure")
    if req is None:
        warnings.append("WARNING: pda_required_pressure not set; the env default is used")
    elif floor is not None and abs(float(req) - float(floor)) > 1e-9:
        warnings.append(
            f"WARNING: pda_required_pressure ({req}) != service_pressure_min_m ({floor}) "
            "- the delivery threshold and the scored floor disagree")

    if env.get("terminate_below_m") is None:
        warnings.append("WARNING: terminate_below_m not set - no collapse gate")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate reward config for emergency mode")
    parser.add_argument("--config", default="data/networks/morganfield/configs/h1_bar.yaml", help="Path to config file")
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
