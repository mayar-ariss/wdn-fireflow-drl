"""Fingerprints stamped into runs, baselines and evaluations (reward, design,
code, graph, scored junction set) and the checks that compare them, so a
policy and the do-nothing bar it is paired with can be verified to share a
reward, a design and a corpus instead of being paired on trust.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from wds.paths import ROOT, resolve_scenario_path


def code_fingerprint(*paths: Path | str) -> str:
    """Stable short hash of the source that produced an artifact, ``"code:<16>"``.

    Stamped into evals and baselines because their cache key is blind to code.
    Deliberately not in the cache key, where a docstring edit would invalidate
    every cache; it reports a mismatch and ``--force`` acts on it. Absent is not
    matching: an unstamped artifact has unverified code provenance. A missing
    file makes the prefix ``code!``.
    """
    if not paths:
        raise ValueError("code_fingerprint() requires at least one path")
    h = hashlib.sha256()
    missing = []
    for p in sorted(str(x) for x in paths):
        pp = Path(p)
        h.update(pp.name.encode())
        if pp.exists():
            h.update(pp.read_bytes())
        else:
            # Fail closed: skipping it (as `compute_input_hash` does) would make
            # every all-missing stamp compare equal.
            h.update(b"<MISSING>")
            missing.append(pp.name)
    return ("code!" if missing else "code:") + h.hexdigest()[:16]


def git_state() -> Dict[str, Any] | None:
    """The commit of this code and whether ``rl``, ``scripts`` or ``wds`` differ from it, new files
    included; None outside a git checkout."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"),
                "uncommitted_changes": bool(git("status", "--porcelain", "--", "rl", "scripts", "wds"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def eval_stack_files() -> tuple:
    """The eval stack's source files, the same tuple for every producer.

    `eval_policy.py` and `eval_baselines.py` must stamp the same set, or their
    paired stamps never match. Covers the eval driver and `wds/envs/`, where the
    reward and the physics are; not `rl/`, which a baseline does not run.
    """
    here = Path(__file__).resolve().parent
    return (*(here / f for f in ("common.py", "provenance.py", "paired_stats.py", "episodes.py",
                                 "eval_policy.py", "eval_baselines.py")),
            *sorted((here.parent / "wds" / "envs").glob("*.py")))


def code_mismatch(a: str | None, b: str | None) -> str | None:
    """Human-readable reason two artifacts are not code-comparable, else None.

    Mirrors :func:`design_mismatch`: an absent stamp reports unverified rather
    than passing silently.
    """
    if not a or not b:
        return ("code fingerprint absent on one side; the two artifacts may have "
                "been produced by different versions of the eval code (provenance "
                "UNVERIFIED -- re-run with --force to stamp)")
    if a != b:
        return (f"CODE MISMATCH: {a} vs {b}. These artifacts were produced by "
                f"different eval or env code, so a field present in one may be missing, "
                f"stale or differently defined in the other. Re-run the older side "
                f"with --force.")
    return None


def graph_spec_hash(graph_spec: Dict[str, Any] | None) -> str | None:
    """Content hash of the graph a GNN trunk is built from, or None (no GNN).

    The graph fully determines a GNN model, and a valve resize changes
    ``edge_attr`` with ids and counts unchanged, which no shape check catches.
    """
    if graph_spec is None:
        return None
    return "sha256:" + hashlib.sha256(json.dumps(graph_spec, sort_keys=True).encode()).hexdigest()[:16]


def customer_set_hash(env_cfg: Dict[str, Any]) -> str | None:
    """Content hash of the junction set the reward is scored on; None when the
    config names no file. A named file that cannot be read raises.

    The scored set is part of the reward, so it is hashed by content, not path.
    """
    p = env_cfg.get("customer_junctions_path")
    if not p:
        return None
    ids = json.loads((ROOT / p).read_text(encoding="utf-8"))
    if isinstance(ids, dict):
        ids = ids.get("junction_ids") or ids.get("customer_junctions") or []
    return hashlib.sha256(json.dumps(sorted(map(str, ids))).encode()).hexdigest()[:16]


#: Every ``env`` key that shapes the reward or the dynamics it is measured on.
#: Runs whose fingerprints differ have returns on different scales.
REWARD_FINGERPRINT_KEYS = (
    "reward_scale", "reward_clip", "step_penalty_clip", "absorbing_charge_per_step",
    "service_pressure_min_m", "service_pressure_max_m", "terminate_below_m",
    "in_band_bonus_weight", "hinge_cap_m", "hinge_weight_floor_lps",
    "solver_failure_is_truncation",
    "pda_required_pressure", "pda_minimum_pressure", "pda_pressure_exponent",
)


def design_fingerprint(env_cfg: Dict[str, Any]) -> str:
    """Stable short hash of the physical model an artifact was measured on.

    Hashes the bytes of ``env.inp_path``: actuators, setpoints, baked-in demand
    and the demand multiplier. The reward fingerprint does not cover the design,
    so without this two designs of one network would pair silently.

    Returns ``"missing"`` when the config names no model and ``"absent:<name>"``
    when it names one that is not on disk, so a stamp is always writable and a
    comparison can say WHY it could not check rather than failing closed.
    """
    inp = (env_cfg or {}).get("inp_path")
    if not inp:
        return "missing"
    q = ROOT / inp
    if not q.is_file():
        return f"absent:{q.name}"
    return "inp:" + hashlib.sha256(q.read_bytes()).hexdigest()[:16]


def training_provenance(cfg: Dict[str, Any],
                        scenario_hashes: Dict[str, str] | None = None) -> Dict[str, Any]:
    """The design and corpus a training run was fed, for ``run_spec.contracts``.

    ``train_hash`` covers the same files but cannot say which one changed;
    :func:`provenance_drift` can. Callers pass the corpus hashes they computed; this adds the
    design fingerprint and the paths.
    """
    env = (cfg or {}).get("env", {}) or {}
    out: Dict[str, Any] = {
        "design_fingerprint": design_fingerprint(env),
        "inp_path": str(env.get("inp_path", "") or ""),
    }
    for split in ("train", "val", "eval", "stress"):
        try:
            out[f"{split}_scenarios_path"] = str(resolve_scenario_path(cfg, split, filename=None))
        except Exception:                                       # noqa: BLE001
            # A split with no corpus (often `stress`) is normal.
            pass
    out.update(scenario_hashes or {})
    return out


def provenance_drift(recorded: Dict[str, Any] | None,
                     current: Dict[str, Any] | None,
                     splits: tuple = ("train", "val", "eval", "stress")) -> list:
    """Messages naming each stamped input whose content changed since training.

    Compares a ``run_spec.contracts`` block against a fresh
    :func:`training_provenance` over ``splits``; [] when every shared key agrees. Absent is not
    matching: a missing stamp yields an unverified note, not silence.
    """
    msgs: list = []
    if not recorded:
        return ["training provenance absent; the design "
                "and corpus these weights were trained on are UNVERIFIED"]
    current = current or {}

    a, b = recorded.get("design_fingerprint"), current.get("design_fingerprint")
    if a and b and a != b:
        msgs.append(f"DESIGN DRIFT: these weights were trained on design {a}, but "
                    f"{current.get('inp_path') or 'the model now on disk'} hashes to "
                    f"{b}. The model was rewritten in place after training.")
    elif not a:
        msgs.append("design fingerprint absent from run_spec; the design these "
                    "weights were trained on is UNVERIFIED")

    for split in splits:
        # `*_corpus_hash`, not `*_scenarios_hash`: on the train split the
        # latter hashes the oversampled slot list, not the corpus.
        k = f"{split}_corpus_hash"
        x, y = recorded.get(k), current.get(k)
        if x and y and x != y:
            msgs.append(f"CORPUS DRIFT ({split}): trained against {x[:23]}..., "
                        f"the corpus now at {current.get(f'{split}_scenarios_path') or 'that path'} "
                        f"hashes to {y[:23]}...")
        elif x and not y:
            # A missing comparand is "could not check", never a match.
            msgs.append(f"corpus check ({split}) NOT RUN: the run records "
                        f"{x[:23]}... but this check was not given the current hash")
        elif not x and y:
            msgs.append(f"corpus check ({split}) NOT POSSIBLE: this run records no "
                        f"`{split}_corpus_hash`, so the corpus it trained on is UNVERIFIED")
    return msgs


def design_mismatch(a: str | None, b: str | None) -> str | None:
    """Human-readable reason two artifacts are not design-comparable, else None.

    Unknown stamps (``missing``/``absent:``/``None``) return a could-not-check
    message, never ``None``.
    """
    if not a or not b:
        return "design fingerprint absent on one side; design match UNVERIFIED"
    if a.startswith("absent:") or b.startswith("absent:") or "missing" in (a, b):
        return f"design fingerprint not computable ({a} vs {b}); match UNVERIFIED"
    if a != b:
        return (f"DESIGN MISMATCH: {a} vs {b}. These artifacts were measured on "
                f"different physical models, so a paired delta subtracts two "
                f"different systems. Re-measure the baseline on this design.")
    return None


def _with_defaults(env_cfg: Dict[str, Any], keys) -> Dict[str, Any]:
    """``keys`` of an ``env`` block; an absent one takes the default the env runs with, so
    leaving a key out and setting it to its default stamp alike."""
    import inspect

    from wds.envs.epanet_control import EpanetControlEnv

    defaults = {k: v.default for k, v in
                inspect.signature(EpanetControlEnv.__init__).parameters.items()}
    defaults.update(reward_scale=1.0, reward_clip=None)   # WDSEnv's own defaults
    return {k: env_cfg.get(k, defaults.get(k)) for k in keys}


def label_stamp(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """What decides who survives in ``scenario_labels.json``: the model, the scored junctions,
    the posture's levels and the settings that end a day. Reward weights do not, so arms
    that differ in them share labels."""
    from wds.envs.catalog import MultiDiscreteActionCatalog
    from wds.envs.env import catalog_path_from_config

    env = cfg["env"]
    return {"design_fingerprint": design_fingerprint(env), "customer_set_sha": customer_set_hash(env),
            "action_catalog_md_hash": MultiDiscreteActionCatalog.from_json(str(catalog_path_from_config(cfg))).hash(),
            **_with_defaults(env, ("terminate_below_m", "pda_required_pressure", "pda_minimum_pressure",
                                   "pda_pressure_exponent"))}


def reward_fingerprint(env_cfg: Dict[str, Any]) -> str:
    """Stable short hash of the reward-defining keys of an ``env`` block.

    The scored junction set enters by content (:func:`customer_set_hash`).

    Returned as ``"<keyset>:<payload>"``: a differing keyset means the two
    stamps cannot be compared, which is reported apart from a reward mismatch.
    """
    payload = _with_defaults(env_cfg, REWARD_FINGERPRINT_KEYS)
    payload["customer_set_sha"] = customer_set_hash(env_cfg)
    keyset = hashlib.sha256(
        json.dumps(sorted(REWARD_FINGERPRINT_KEYS)).encode()).hexdigest()[:6]
    body = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return f"{keyset}:{body}"
