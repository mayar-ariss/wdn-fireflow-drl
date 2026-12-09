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

from wds.paths import resolve_scenario_path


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


def eval_stack_files() -> tuple:
    """The eval stack's source files, the same tuple for every producer.

    `eval_policy.py` and `eval_baselines.py` must stamp the same set, or their
    paired stamps never match. Covers the eval driver only, not `wds/envs/*` or
    `rl/*`.
    """
    here = Path(__file__).resolve().parent
    return tuple(here / f for f in ("common.py", "provenance.py", "paired_stats.py",
                                    "eval_policy.py", "eval_baselines.py"))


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
                f"different eval code, so a field present in one may be missing, "
                f"stale or differently defined in the other. Re-run the older side "
                f"with --force.")
    return None


def graph_spec_hash(spec_dir: Path | str) -> str | None:
    """Content hash of the graph a GNN trunk is built from, or None.

    The graph fully determines a GNN model, and a valve resize changes
    ``edge_attr`` with ids and counts unchanged, which no shape check catches.
    """
    import hashlib as _h

    from rl.model_factory import graph_spec_file

    p = graph_spec_file(spec_dir)
    if not p.exists():
        return None
    return "sha256:" + _h.sha256(p.read_bytes()).hexdigest()[:16]


def customer_set_hash(env_cfg: Dict[str, Any]) -> str | None:
    """Content hash of the junction set the reward is scored on, or None.

    The scored set is part of the reward, so it is hashed by content, not path.
    """
    from scripts import ROOT as _ROOT

    p = env_cfg.get("customer_junctions_path")
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = _ROOT / path
    try:
        ids = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                            # noqa: BLE001
        return None
    if isinstance(ids, dict):
        ids = ids.get("junction_ids") or ids.get("customer_junctions") or []
    return hashlib.sha256(json.dumps(sorted(map(str, ids))).encode()).hexdigest()[:16]


#: Every ``env`` key that shapes the reward or the dynamics it is measured on.
#: Runs whose fingerprints differ have returns on different scales.
REWARD_FINGERPRINT_KEYS = (
    "reward_scale", "reward_clip", "step_penalty_clip", "absorbing_charge_per_step",
    "service_pressure_min_m", "service_pressure_max_m", "terminate_below_m",
    "in_band_bonus_weight", "hinge_cap_m", "hinge_weight_floor_lps",
    "solver_failure_is_truncation", "solve_final_step", "pattern_index_by_clock",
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
    from scripts import ROOT

    inp = (env_cfg or {}).get("inp_path")
    if not inp:
        return "missing"
    q = Path(inp)
    if not q.is_absolute():
        q = ROOT / q
    if not q.is_file():
        return f"absent:{q.name}"
    return "inp:" + hashlib.sha256(q.read_bytes()).hexdigest()[:16]


def training_provenance(cfg: Dict[str, Any],
                        scenario_hashes: Dict[str, str] | None = None,
                        compute_hashes: bool = False) -> Dict[str, Any]:
    """The design and corpus a training run was fed, for ``run_spec.contracts``.

    ``train_hash`` sees only path strings, so a model or corpus rewritten in place
    leaves the run skip-eligible. This is a stamp, not a gate (gating would
    invalidate every run directory at once); :func:`provenance_drift` reports
    the mismatch. Trainers pass their ``<split>_scenarios_hash``; this adds the
    design fingerprint and the paths, and ``compute_hashes`` hashes each corpus.
    """
    env = (cfg or {}).get("env", {}) or {}
    out: Dict[str, Any] = {
        "design_fingerprint": design_fingerprint(env),
        "inp_path": str(env.get("inp_path", "") or ""),
    }
    for split in ("train", "eval", "stress"):
        try:
            out[f"{split}_scenarios_path"] = str(resolve_scenario_path(cfg, split, filename=None))
        except Exception:                                       # noqa: BLE001
            # A split with no corpus (often `stress`) is normal.
            pass
    if compute_hashes:
        # For the comparison side; ~2 s for a 5000-scenario train split.
        from wds.scenarios.library import load_scenarios, scenario_list_hash
        for split in ("train", "eval", "stress"):
            p = out.get(f"{split}_scenarios_path")
            if not p:
                continue
            try:
                out[f"{split}_corpus_hash"] = scenario_list_hash(load_scenarios(Path(p)))
            except Exception:                                   # noqa: BLE001
                pass
    out.update(scenario_hashes or {})
    return out


def provenance_drift(recorded: Dict[str, Any] | None,
                     current: Dict[str, Any] | None) -> list:
    """Messages naming each stamped input whose content changed since training.

    Compares a ``run_spec.contracts`` block against a fresh
    :func:`training_provenance`; [] when every shared key agrees. Absent is not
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

    for split in ("train", "eval", "stress"):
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
                        f"{x[:23]}... but the current hash was not supplied "
                        f"(pass compute_hashes=True)")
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


def reward_fingerprint(env_cfg: Dict[str, Any],
                       action_space_cfg: Dict[str, Any] | None = None) -> str:
    """Stable short hash of the reward-defining keys of an ``env`` block.

    ``action_space_cfg`` supplies ``deadband``, which gates the toolkit write
    (``wds/envs/continuous.py``), so two arms differing only in it are
    different MDPs. The scored junction set enters by content
    (:func:`customer_set_hash`).

    An absent key stamps as the default the env actually runs with, so leaving
    a key out and setting it to its default stamp alike.

    Returned as ``"<keyset>:<payload>"``: a differing keyset means the two
    stamps cannot be compared, which is reported apart from a reward mismatch.
    """
    import inspect

    from wds.envs.epanet_control import EpanetControlEnv

    defaults = {k: v.default for k, v in
                inspect.signature(EpanetControlEnv.__init__).parameters.items()}
    defaults.update(reward_scale=1.0, reward_clip=None)   # WDSEnv's own defaults
    payload = {k: env_cfg.get(k, defaults.get(k)) for k in REWARD_FINGERPRINT_KEYS}
    payload["deadband"] = float((action_space_cfg or {}).get("deadband") or 0.0)
    payload["customer_set_sha"] = customer_set_hash(env_cfg)
    keyset = hashlib.sha256(
        json.dumps(sorted(REWARD_FINGERPRINT_KEYS)).encode()).hexdigest()[:6]
    body = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return f"{keyset}:{body}"
