"""Pre-training data validation.

Verifies that all required files and artifacts are in place before launching
a training run. Designed to run after onboard_network.py.

Usage:
    python scripts/data/preflight_data.py --config data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml

Exit codes:
    0  All checks passed.
    1  One or more checks failed (missing files, etc.).
    2  Config file not found or unparseable.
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
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from scripts import ROOT
from scripts.common import load_config, network_name_from_inp, resolve_spec_dir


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


def _check_spec_files(spec_dir: Path, r: _CheckResult) -> None:
    """Check all required spec JSON files."""
    required = [
        ("observation_map.json", lambda d: f"obs_dim={d.get('obs_dim', '?')}"),
        ("action_catalog.json", lambda d: f"n_actions={d.get('n_actions', '?')}"),
        ("customer_junctions.json", lambda d: f"{len(d.get('junction_ids', []))} junctions"),
        ("graph_spec.json", None),
        ("multi_discrete/action_catalog_md.json", None),
    ]

    for filename, detail_fn in required:
        path = spec_dir / filename
        if not path.exists():
            r.fail(filename, "file not found",
                   f"python scripts/data/onboard_network.py --inp <INP> --output-dir {spec_dir.parent}")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            detail = detail_fn(data) if detail_fn else ""
            r.ok(filename, detail)
        except Exception as e:
            r.fail(filename, f"invalid JSON: {e}")


def _check_salhab_artifacts(network_dir: Path, r: _CheckResult) -> None:
    """Check required salhab_data YAML artifacts."""
    # (filename, list_key for nested format, required entry key, optional entry key, detail fn)
    checks = [
        ("actuator_spec.yaml", "actuators", "id", "type", lambda d: f"{len(d)} actuators"),
        ("demand_metadata.yaml", "junctions", "junction_id", "zone", lambda d: f"{len(d)} junctions"),
    ]

    for filename, list_key, required_key, optional_key, detail_fn in checks:
        path = network_dir / filename
        if not path.exists():
            r.fail(filename, "file not found",
                   f"Run salhab_data pipeline, then copy artifacts to {network_dir}")
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f)
            # Accept both bare list and nested {metadata..., <list_key>: [...]}
            if isinstance(raw, list):
                data = raw
            elif isinstance(raw, dict) and list_key in raw:
                data = raw[list_key]
            else:
                r.fail(filename, f"expected a list or dict with '{list_key}' key")
                continue
            if not isinstance(data, list) or not data:
                r.fail(filename, "entry list is empty or not a list")
                continue
            # Check first entry has expected keys
            first = data[0]
            if not isinstance(first, dict):
                r.fail(filename, f"first entry is {type(first).__name__}, expected dict")
                continue
            if required_key not in first:
                r.fail(filename, f"first entry missing required key '{required_key}'")
                continue
            if optional_key and optional_key not in first:
                r.fail(filename, f"first entry missing expected key '{optional_key}'")
                continue
            r.ok(filename, detail_fn(data))
        except Exception as e:
            r.fail(filename, f"failed to load: {e}")


def _check_scenarios(cfg: Dict[str, Any], network_dir: Path, r: _CheckResult) -> None:
    """Check scenario splits."""
    scenarios_cfg = cfg.get("scenarios", {})
    scenarios_dir = network_dir / "scenarios"

    splits = [
        ("train", True),
        ("eval", True),
        ("stress", False),  # optional
    ]

    for split, required in splits:
        # Resolve path: config override or default
        path_key = f"{split}_path"
        if path_key in scenarios_cfg:
            jsonl_path = ROOT / scenarios_cfg[path_key]
            split_dir = jsonl_path.parent
        else:
            split_dir = scenarios_dir / split
            jsonl_path = split_dir / "scenarios.jsonl"

        if not split_dir.exists():
            if required:
                r.fail(f"scenarios/{split}", "directory not found",
                       f"python scripts/data/onboard_network.py --inp <INP> --output-dir {network_dir}")
            continue

        if not jsonl_path.exists():
            if required:
                r.fail(f"scenarios/{split}", f"scenarios.jsonl not found in {split_dir}")
            continue

        # Count and validate first record
        try:
            count = 0
            first_line = ""
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if not first_line:
                        first_line = line
                    count += 1

            if count == 0:
                if required:
                    r.fail(f"scenarios/{split}", "scenarios.jsonl is empty")
                continue

            obj = json.loads(first_line)
            missing_keys = [
                k for k in ("scenario_id", "seed", "dt_minutes", "horizon_steps", "demand", "fire")
                if k not in obj
            ]
            if missing_keys:
                r.fail(f"scenarios/{split}",
                       f"first record missing keys: {missing_keys}")
                continue

            # Check index file
            index_path = split_dir / "scenarios_index.json"
            if not index_path.exists():
                r.fail(f"scenarios/{split}", "scenarios_index.json not found")
                continue

            json.loads(index_path.read_text(encoding="utf-8"))  # validate JSON
            r.ok(f"scenarios/{split}", f"{count} scenarios")

        except Exception as e:
            r.fail(f"scenarios/{split}", f"validation error: {e}")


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
        default="data/networks/morganfield/configs/1_mlp_ppo_small_md.yaml",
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

    # Resolve paths.  resolve_spec_dir reads cfg["env"]["spec_dir"] and
    # raises when unset.  When the configured dir is
    # missing on disk, derive from the INP path: data/networks/{network}/specs.
    spec_dir = resolve_spec_dir(cfg)
    if not spec_dir.exists():
        env_cfg = cfg.get("env", {})
        inp_rel = str(env_cfg.get("inp_path", "")).strip()
        if inp_rel:
            net_name = network_name_from_inp(inp_rel)
            candidate = ROOT / "data" / "networks" / net_name / "specs"
            if candidate.exists():
                spec_dir = candidate
    network_dir = spec_dir.parent  # data/networks/{network}/

    print(f"\nPreflight: {network_dir.relative_to(ROOT)}")
    r = _CheckResult()

    # 1. INP file
    print("  INP:")
    _check_inp(cfg, r)

    # 2. Spec files
    print("  Specs:")
    _check_spec_files(spec_dir, r)

    # 3. Upstream salhab_data artifacts
    print("  Upstream:")
    _check_salhab_artifacts(network_dir, r)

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
