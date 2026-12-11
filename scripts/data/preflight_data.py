"""Pre-training data validation.

Verifies that all required files and artifacts are in place before launching
a training run.

Usage:
    python scripts/data/preflight_data.py --config data/networks/morganfield/configs/h1_bar.yaml

Exit codes:
    0  All checks passed.
    1  One or more checks failed (missing files, etc.).
    2  Config file not found or unparseable.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root first on sys.path

import argparse
import json
from typing import Any, Dict, List

import yaml

from scripts import ROOT
from scripts.common import load_config
from wds.paths import resolve_scenario_path, resolve_spec_dir
from wds.scenarios.library import load_scenarios


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _CheckResult:
    """Accumulator for pass/fail results."""

    def __init__(self) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.errors: List[str] = []

    def ok(self, label: str, detail: str = "") -> None:
        suffix = f" ({detail})" if detail else ""
        print(f"    {label} {'.' * max(1, 50 - len(label))} OK{suffix}")
        self.passed += 1

    def fail(self, label: str, reason: str, hint: str = "") -> None:
        print(f"    {label} {'.' * max(1, 50 - len(label))} FAIL")
        print(f"      {reason}")
        if hint:
            print(f"      Hint: {hint}")
        self.failed += 1
        self.errors.append(reason)

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


# ---------------------------------------------------------------------------
# Check groups
# ---------------------------------------------------------------------------

def _check_inp(cfg: Dict[str, Any], r: _CheckResult) -> Path | None:
    """Check that the INP file exists."""
    env_cfg = cfg.get("env", {})
    inp_rel = str(env_cfg.get("inp_path", "")).strip()
    if not inp_rel:
        r.fail("INP file", "env.inp_path is not set in config",
               "Set env.inp_path in the training config")
        return None
    inp_path = ROOT / inp_rel
    if inp_path.exists():
        r.ok("INP file", str(inp_rel))
        return inp_path
    else:
        r.fail("INP file", f"not found: {inp_rel}",
               "Check that the INP file exists at the configured path")
        return None


def _check_spec_files(cfg: Dict[str, Any], spec_dir: Path, r: _CheckResult) -> None:
    """Check all required spec JSON files, and the customer file the env loads."""
    if not spec_dir.is_dir():
        r.fail("env.spec_dir", f"not found: {spec_dir}")
        return
    customers = str(cfg.get("env", {}).get("customer_junctions_path", ""))
    required = [
        ("observation_map.json", spec_dir / "observation_map.json",
         lambda d: f"obs_dim={d.get('obs_dim', '?')}"),
        (Path(customers).name or "env.customer_junctions_path", ROOT / customers,
         lambda d: f"{len(d.get('junction_ids', []))} junctions"),
        ("graph_spec.json", spec_dir / "graph_spec.json", None),
        ("multi_discrete/action_catalog_md.json", spec_dir / "multi_discrete/action_catalog_md.json", None),
    ]

    for filename, path, detail_fn in required:
        if not path.is_file():
            r.fail(filename, "file not found")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            detail = detail_fn(data) if detail_fn else ""
            r.ok(filename, detail)
        except Exception as e:
            r.fail(filename, f"invalid JSON: {e}")


def _check_actuator_spec(network_dir: Path, r: _CheckResult) -> None:
    """Check actuator_spec.yaml: an ``actuators`` list whose entries carry ``id`` and ``type``."""
    path = network_dir / "actuator_spec.yaml"
    if not path.exists():
        r.fail(path.name, "file not found")
        return
    try:
        data = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("actuators")
        if not isinstance(data, list) or not data:
            r.fail(path.name, "'actuators' is empty or not a list")
        elif not all(isinstance(a, dict) and "id" in a and "type" in a for a in data):
            r.fail(path.name, "every actuator needs 'id' and 'type'")
        else:
            r.ok(path.name, f"{len(data)} actuators")
    except Exception as e:
        r.fail(path.name, f"failed to load: {e}")


def _check_scenarios(cfg: Dict[str, Any], network_dir: Path, r: _CheckResult) -> None:
    """Check scenario splits; stress is optional."""
    for split, required in (("train", True), ("eval", True), ("stress", False)):
        try:
            path = resolve_scenario_path(cfg, split)
            if not path.exists():
                if required:
                    r.fail(f"scenarios/{split}", f"not found: {path}",
                           f"python scripts/data/generate_scenarios.py --config {network_dir}/scenario_config.yaml")
                continue
            specs = load_scenarios(path)
        except Exception as e:
            r.fail(f"scenarios/{split}", f"validation error: {e}")
            continue
        if specs:
            r.ok(f"scenarios/{split}", f"{len(specs)} scenarios")
        elif required:
            r.fail(f"scenarios/{split}", f"{path.name} is empty")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-training data validation. Checks that all required "
                    "files and artifacts are in place."
    )
    parser.add_argument(
        "--config",
        default="data/networks/morganfield/configs/h1_bar.yaml",
        help="Path to training config YAML (default: the pinned morganfield "
             "MLP config)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.exists():
        print(f"Config file not found: {config_path}", file=sys.stderr)
        return 2

    try:
        cfg = load_config(config_path)
    except Exception as e:
        print(f"Failed to parse config: {e}", file=sys.stderr)
        return 2

    spec_dir = resolve_spec_dir(cfg)
    network_dir = spec_dir.parent  # data/networks/{network}/

    print(f"\nPreflight: {network_dir.relative_to(ROOT)}")
    r = _CheckResult()

    # 1. INP file
    print("  INP:")
    _check_inp(cfg, r)

    # 2. Spec files
    print("  Specs:")
    _check_spec_files(cfg, spec_dir, r)

    # 3. Actuator design
    print("  Design:")
    _check_actuator_spec(network_dir, r)

    # 4. Scenarios
    print("  Scenarios:")
    _check_scenarios(cfg, network_dir, r)

    # Summary
    print()
    if r.all_passed:
        print(f"PREFLIGHT PASSED ({r.passed} checks)")
        return 0
    else:
        print(f"PREFLIGHT FAILED ({r.failed} failed, {r.passed} passed)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
