"""Utilities shared by every script: idempotent-run hashing, worker sizing,
logging setup, the network pin and config/checkpoint resolution.

The network pin (``NETWORKS``, ``_assert_pinned_network``, ``_guard_network_path``,
``network_name_from_inp``, ``network_name_from_config``) is load-bearing: this
package ships a CLOSED SET of Kentucky WDSRD networks (morganfield only) and every
config-resolution chokepoint rejects paths that reference anything else.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict


# ---------------------------------------------------------------------------
# Hash-based skip logic (idempotent pipeline runs)
# ---------------------------------------------------------------------------

def compute_input_hash(*paths: Path | str) -> str:
    """Hash multiple input files to create a run fingerprint.

    Hashes both the path name and file contents so renaming a file
    (even with identical contents) invalidates the cache.  Missing
    files are silently skipped.
    """
    h = hashlib.sha256()
    for p in sorted(str(x) for x in paths):
        pp = Path(p)
        if pp.exists():
            h.update(pp.name.encode())
            h.update(pp.read_bytes())
    return h.hexdigest()[:16]


def code_fingerprint(*paths: Path | str) -> str:
    """Stable short hash of the SOURCE that produced an artifact, ``"code:<16>"``.

    Stamped into ``eval_md_*.json`` and ``baseline_results_md_full.json`` beside
    :func:`reward_fingerprint` and :func:`design_fingerprint`. It answers a
    question those two cannot: **was this artifact produced by the current code?**

    WHY IT EXISTS. The eval cache key
    (:func:`compute_input_hash` over ``config.yaml`` + checkpoint + baseline) is
    BLIND TO CODE, so a correctness fix to the stamping or metric logic cannot
    invalidate it. Re-running after such a fix prints "Up-to-date -- skipping",
    exits 0, and leaves the stale artifact in place.

    IT IS DELIBERATELY NOT IN THE CACHE KEY. Gating a 300-scenario, ~20-minute
    eval on a source hash would invalidate every cache on a docstring edit and
    train people out of re-running. This stamp REPORTS the mismatch instead, and
    ``--force`` is the lever that acts on it.

    Convention matches the other two stamps: ABSENT IS NOT MATCHING. An artifact
    with no ``code_fingerprint`` has UNVERIFIED code provenance, which is a
    different statement from "produced by the same code".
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
            # FAIL CLOSED. `compute_input_hash` silently SKIPS a missing path, so
            # a fingerprint over paths that do not exist returns the sha256 of
            # nothing -- a constant that compares EQUAL to any other all-missing
            # stamp. That is a false PASS in a guard whose whole promise is that
            # absent is not matching, so a missing file is folded in explicitly
            # and the prefix degrades to `code!` to make it visible.
            h.update(b"<MISSING>")
            missing.append(pp.name)
    return ("code!" if missing else "code:") + h.hexdigest()[:16]


def eval_stack_files() -> tuple:
    """The eval stack's source surface -- THE SAME TUPLE FOR EVERY PRODUCER.

    Both `eval_policy.py` and `eval_baselines.py` must stamp the SAME file set or
    their stamps are not comparable, and `paired_vs_do_nothing` compares exactly
    those two artifacts. If each script hashed only ITSELF plus `common.py`, the
    two hashes would differ by construction and the code warning would fire on
    every pairing. So the stamp hashes the union: the question it answers is
    "was this PAIR produced by the same eval code", and the pair is produced by
    both tools.

    NOTE the surface is the eval DRIVER, not the full semantics: it does not
    cover `wds/envs/*` (the reward and fire injection) or `rl/*`, so a change
    there is invisible to this stamp. It bounds the blast radius of a driver or
    stamping fix; it is not a claim that two artifacts mean the same thing.
    """
    here = Path(__file__).resolve().parent
    return (here / "common.py", here / "eval_policy.py", here / "eval_baselines.py")


def code_mismatch(a: str | None, b: str | None) -> str | None:
    """Human-readable reason two artifacts are not code-comparable, else None.

    Mirrors :func:`design_mismatch`: an absent stamp reports UNVERIFIED rather
    than passing silently, because "we did not check" and "it matches" are
    different claims and only one of them is evidence.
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


def should_skip(
    output_path: Path,
    input_hash: str,
    label: str = "",
) -> bool:
    """Check if *output_path* exists and was produced from the same inputs.

    The hash is stored in a sidecar file ``<output_dir>/.<stem>.hash``.
    For directories, ``<dir>/.run_hash`` is used.

    THE KEY IS BLIND TO CODE. It covers the declared INPUTS only, so a
    correctness fix to the producing code does NOT invalidate the cache and a
    re-run will print "Up-to-date -- skipping" while the stale artifact survives.
    Callers that produce stamped artifacts should expose ``--force`` to bypass
    this, and stamp a
    :func:`code_fingerprint` so the staleness is at least VISIBLE. The manual
    lever, if no flag exists, is deleting the sidecar named above.

    Returns ``True`` (skip) when the output exists AND the stored hash
    matches *input_hash*.
    """
    if output_path.is_dir():
        hash_file = output_path / ".run_hash"
        has_output = any(output_path.iterdir()) if output_path.exists() else False
    else:
        hash_file = output_path.parent / f".{output_path.stem}.hash"
        has_output = output_path.exists()

    if has_output and hash_file.exists():
        stored = hash_file.read_text(encoding="utf-8").strip()
        if stored == input_hash:
            tag = f" ({label})" if label else ""
            print(f"  Up-to-date{tag} — skipping")
            return True
    return False


def find_completed_run(output_dir: Path, run_name: str, input_hash: str,
                       max_suffix: int = 64) -> Path | None:
    """The run dir -- base OR numeric fork -- already completed with *input_hash*.

    THE ASYMMETRY THIS EXISTS TO CLOSE. The trainers check
    ``should_skip(<output_dir>/<run_name>/checkpoints, h)`` -- the BASE name --
    while :func:`resolve_run_dir` forks to ``<run_name>_1``, ``_2`` ... whenever
    the base directory already exists, and :func:`mark_done` then stamps the
    FORK. Run #1 writes the base, so an unforked config does match. But once the
    base is occupied by a DIFFERENT-hash run, the check and the marker point at
    different directories forever: every relaunch misses, re-runs, forks again
    and marks the new fork.

    Returns the matching directory, or ``None``. Silent -- the caller prints, so
    it can name WHICH directory satisfied the check, which the bare
    :func:`should_skip` message cannot.
    """
    for cand in [output_dir / run_name] + [output_dir / f"{run_name}_{i}"
                                           for i in range(1, max_suffix + 1)]:
        ck = cand / "checkpoints"
        hash_file = ck / ".run_hash"
        if ck.is_dir() and any(ck.iterdir()) and hash_file.exists():
            if hash_file.read_text(encoding="utf-8").strip() == input_hash:
                return cand
    return None


def mark_done(output_path: Path, input_hash: str) -> None:
    """Write the input hash sidecar after a successful run."""
    if output_path.is_dir():
        hash_file = output_path / ".run_hash"
    else:
        hash_file = output_path.parent / f".{output_path.stem}.hash"
    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(input_hash, encoding="utf-8")


# ---------------------------------------------------------------------------
# Worker count (memory-aware)
# ---------------------------------------------------------------------------

_MEM_PER_WORKER_MB = 512  # conservative estimate per WNTR/EPANET worker


def resolve_num_workers(requested: int | None = None,
                        mem_per_worker_mb: int = _MEM_PER_WORKER_MB) -> int:
    """Return a safe worker count, capped by available memory.

    If *requested* is None, auto-detect from CPU count and available RAM.
    Each worker loads a WNTR model + EPANET toolkit (~300-700 MB depending
    on network size).  On a 32 GB host with 32 CPUs this easily OOMs.
    """
    import os
    cpu_workers = os.cpu_count() or 1

    if requested is not None:
        return max(1, int(requested))

    # Try to read available memory
    avail_mb = _get_available_memory_mb()
    if avail_mb is not None:
        mem_workers = max(1, int(avail_mb * 0.7 / mem_per_worker_mb))
        workers = min(cpu_workers, mem_workers)
        if workers < cpu_workers:
            print(f"  [*] Capping workers to {workers} "
                  f"(memory: {avail_mb:.0f} MB available, "
                  f"~{mem_per_worker_mb} MB/worker)")
        return workers
    return cpu_workers


def _get_available_memory_mb() -> float | None:
    """Return available RAM in MB, or None if unknown."""
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)
    except ImportError:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except (FileNotFoundError, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_NOISY_LOGGERS = [
    "wntr",
    "wntr.epanet",
    "wntr.epanet.toolkit",
    "wds",
    "wds.scenarios.scenario_spec",
    "jax._src.xla_bridge",
    "jax._src.cloud_tpu_init",
]


def silence_noisy_loggers() -> None:
    """Suppress verbose output from WNTR, WDS, and JAX backend libraries.

    Call once at script startup to avoid flooding the console with
    WNTR toolkit debug messages, scenario hash warnings, and JAX
    TPU/CUDA backend initialization noise.
    """
    import warnings
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    # Suppress JAX TPU_LIBRARY_PATH UserWarning
    warnings.filterwarnings("ignore", message=".*TPU_LIBRARY_PATH.*")


def configure_logging(level: int = logging.INFO) -> None:
    """Standard-library logging for the entry-point scripts, with library noise silenced."""
    logging.basicConfig(level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    silence_noisy_loggers()


# ---------------------------------------------------------------------------
# Network pin: this package ships a CLOSED SET of Kentucky WDSRD networks
# (de-anonymised via salhab_netmatch; see netprep.network.NETWORKS for the
# town / PWSID / WDSRD-id provenance of each):
#
#     morganfield   Morganfield Water Works, Union Co.          ky3
#
# Every config-resolution chokepoint below rejects paths that reference any
# network outside this set. Widening the set is a deliberate act: add the
# entry to netprep.network.NETWORKS, drop the raw .inp in data/inp/, and add
# the name here. Paths outside data/networks/ (e.g. pytest tmp fixtures) are
# not policed.
# ---------------------------------------------------------------------------
NETWORKS = frozenset({"morganfield"})


# Default network, used only for error-message hints and as the
# single-network alias. NOT a restriction -- see NETWORKS above.
NETWORK = "morganfield"


def apply_seed_override(cfg: Dict[str, Any], seed: int | None,
                        default_run_name: str) -> tuple:
    """Fold an explicit ``--seed`` into *cfg* so it produces an INDEPENDENT run.

    Returns ``(run_name, master_seed)``. Mutates *cfg* in place, and must be
    called BEFORE the config is hashed into ``train_hash`` and before
    ``resolve_run_dir``, which is the whole point.

    WHY. On its own, ``--seed`` reaches ``np.random.seed`` and the JAX PRNG key
    and NOTHING ELSE. It is not in the hashed config and not in the run
    directory name, so without this fold:

    * **configs that pin** ``collection.base_seed`` **or** ``scenario_seed``
      -- every shipped CONTINUOUS config -- produce ONE ``train_hash`` for
      every seed. ``should_skip`` finds the first seed's checkpoints and the
      second seed SILENTLY NO-OPS, printing "Up-to-date -- skipping" and
      exiting 0.
    * **configs that pin neither** -- the multi-discrete ones -- fold the seed
      into ``scenario_seed`` further up, so the hash DOES vary and
      ``should_skip`` correctly declines. But the run NAME does not vary, so
      ``resolve_run_dir`` forks to ``<name>_1``, ``<name>_2``: anonymous
      directories whose seed is recoverable only from ``run_spec.json``.

    THE SEED OVERRIDES THE SCENARIO ORDER TOO, and that is deliberate. Seeding
    the cursor from ``base_seed`` alone makes every seed replicate sweep an
    identical scenario order and understates run-to-run spread, so a ``--seed``
    replaces a pinned ``base_seed`` and SAYS SO rather than overriding quietly.

    The run name is suffixed ``_s<seed>`` whenever ``--seed`` is passed, so two
    seeds can never land in the same directory and a directory always names its
    own seed. Idempotent: a name already ending in that suffix is left alone.
    ``seed=None`` is a no-op, so a config without ``--seed`` resolves to its own
    run name.
    """
    run_name = str((cfg.get("run") or {}).get("name", default_run_name))
    if seed is None:
        return run_name, int(cfg.get("seed", 42))

    seed = int(seed)
    cfg["seed"] = seed
    collection = cfg.setdefault("collection", {})
    pinned = collection.get("scenario_seed", collection.get("base_seed"))
    collection["scenario_seed"] = seed
    suffix = f"_s{seed}"
    # Append unless the name ALREADY describes this exact seed. `endswith`
    # alone is not enough: `..._e12_s42` is a config name whose pinned
    # `base_seed` is 242, so `--seed 42` there changes the run while the name
    # claims not to -- straight back into the anonymous-fork mode. Requiring
    # the pinned seed to already equal the override makes the test mean "this
    # override is a no-op", which is also what makes it idempotent: the second
    # call sees `scenario_seed` already set to `seed`.
    if not (run_name.endswith(suffix) and pinned == seed):
        run_name = run_name + suffix
    cfg.setdefault("run", {})["name"] = run_name
    logging.getLogger(__name__).info(
        "--seed %d: master seed and scenario_seed set to %d%s; run name -> %s",
        seed, seed,
        f" (replacing the config's pinned {pinned})" if pinned is not None else "",
        run_name)
    return run_name, seed


def purge_run_dir(run_dir: "Path | str", *, dry_run: bool = False) -> Dict[str, Any]:
    """Force a run directory to be re-runnable, defeating :func:`should_skip`.

    ``should_skip`` returns True when the run dir is non-empty AND
    ``checkpoints/.run_hash`` matches, so a re-run exits green having done
    nothing. This deletes the sidecar (the minimum needed) and reports what
    else is present, so a deliberate fresh run is one call rather than a
    hand-crafted ``rm``.

    Args:
        run_dir: The run directory (``runs/<net>/<name>``).
        dry_run: Report only; delete nothing.

    Returns:
        Dict with ``run_dir``, ``existed``, ``hash_removed``, ``checkpoints``,
        ``log_rows`` and ``freed_bytes``.
    """
    import shutil

    d = Path(run_dir)
    out: Dict[str, Any] = {"run_dir": str(d), "existed": d.exists(),
                           "hash_removed": False, "checkpoints": 0,
                           "log_rows": 0, "freed_bytes": 0}
    if not d.exists():
        return out
    hf = d / "checkpoints" / ".run_hash"
    out["checkpoints"] = len(list((d / "checkpoints").glob("*.pkl"))) if (d / "checkpoints").is_dir() else 0
    mj = d / "logs" / "metrics.jsonl"
    out["log_rows"] = sum(1 for _ in mj.open(encoding="utf-8")) if mj.exists() else 0
    if hf.exists():
        out["freed_bytes"] = hf.stat().st_size
        if not dry_run:
            hf.unlink()
        out["hash_removed"] = True
    return out


def purge_run_dir_hard(run_dir: "Path | str", *, dry_run: bool = False) -> Dict[str, Any]:
    """Delete a run directory outright. Refuses anything outside ``runs/``.

    Use when a fresh run must not inherit ANY prior artefact. The guard exists
    because this is the only destructive helper in the package.
    """
    import shutil

    from scripts import ROOT

    d = Path(run_dir).resolve()
    runs_root = (ROOT / "runs").resolve()
    if runs_root not in d.parents:
        raise ValueError(f"refusing to delete '{d}': not inside {runs_root}")
    info = purge_run_dir(d, dry_run=True)
    if d.exists() and not dry_run:
        info["freed_bytes"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d)
        info["removed"] = True
    else:
        info["removed"] = False
    return info


def _assert_pinned_network(name: str, source: str) -> None:
    """Raise if ``name`` names a network outside the shipped set."""
    if name not in NETWORKS:
        raise ValueError(
            f"This package ships networks {sorted(NETWORKS)}; "
            f"{source} references network '{name}'. Foreign networks are "
            "not supported in this repo."
        )


def _guard_network_path(p: Path, source: str) -> None:
    """Pin-check the network segment of any ``.../data/networks/<name>/...`` path.

    Applies to this repo AND any foreign checkout (an absolute path into
    another clone's ``data/networks/ky10/`` is still a foreign network).
    Paths without a ``data/networks`` component (e.g. pytest tmp fixtures)
    are not policed.
    """
    parts = p.resolve().parts
    for i in range(len(parts) - 2):
        if parts[i].lower() == "data" and parts[i + 1].lower() == "networks":
            _assert_pinned_network(parts[i + 2], source)
            return


def resolve_spec_dir(cfg: Dict[str, Any]) -> Path:
    """Resolve the contract spec directory from config.

    Reads ``cfg["env"]["spec_dir"]``. Raises if not set — every network
    must specify its own spec directory.

    Args:
        cfg: Full training/eval config dict.

    Returns:
        Absolute path to the specs directory.
    """
    from scripts import ROOT

    env_cfg = cfg.get("env", {})
    spec_dir = env_cfg.get("spec_dir")
    if spec_dir:
        p = Path(spec_dir)
        if not p.is_absolute():
            p = ROOT / p
        _guard_network_path(p, "env.spec_dir")
        return p
    raise ValueError(
        "env.spec_dir is required in config. "
        f"Set it to data/networks/<network>/specs/ for one of {sorted(NETWORKS)}."
    )


def network_name_from_inp(inp_path: str | Path) -> str:
    """Derive a short network slug from an EPANET INP file path.

    Examples:
        ``data/inp/morganfield.inp``         -> ``morganfield``
        ``data/inp/morganfield_bare.inp``    -> ``morganfield``
        ``data/inp/morganfield_s00053.inp``  -> ``morganfield``

    The function strips known suffixes (``_bare``, ``_demand``, ``_clean``,
    ``_sigmen``, ``_s\\d+``, ``.inp``)
    and then applies the positive network pin: any stem outside
    :data:`NETWORKS` (case-insensitive) is rejected.
    """
    import re
    stem = Path(inp_path).stem                       # e.g. "morganfield_bare"
    stem = re.sub(r"_bare$", "", stem, flags=re.I)    # strip "_bare"
    stem = re.sub(r"_demand$", "", stem, flags=re.I)  # strip "_demand"
    stem = re.sub(r"_clean$", "", stem, flags=re.I)   # strip "_clean"
    stem = re.sub(r"_sigmen$", "", stem, flags=re.I)  # strip "_sigmen"
    stem = re.sub(r"_s\d{3,}$", "", stem, flags=re.I)  # strip "_s00053"
    _assert_pinned_network(stem.lower(), f"INP path '{inp_path}'")
    return stem.lower()


def _network_of_path(p: Path) -> str | None:
    """The ``<name>`` of a ``.../data/networks/<name>/...`` path, else None."""
    parts = Path(p).resolve().parts
    for i in range(len(parts) - 2):
        if parts[i].lower() == "data" and parts[i + 1].lower() == "networks":
            return parts[i + 2]
    return None


def resolve_scenario_path(cfg: Dict[str, Any], split: str,
                          filename: str | None = "scenarios.jsonl") -> Path:
    """Scenario corpus for ``split``, pinned to the config's OWN network.

    The default DERIVES from the config's own ``env.inp_path``, and an explicit
    path naming a different network is an error rather than a silent
    substitution. A default that names a SPECIFIC network lets a config that
    lost its ``scenarios: !include scenarios.yaml`` line score one network's
    policy on another network's fires, and a paired delta joined by scenario id
    then subtracts two different scenarios. The network pin cannot catch that:
    it tests membership of the shipped set, not agreement with the config.
    ``filename=None`` returns the split DIRECTORY.

    Args:
        cfg: Full training/eval config dict.
        split: ``train``, ``eval`` or ``stress``.
        filename: Leaf file name, or None for the directory.

    Returns:
        Absolute path to the corpus for this config's network.

    Raises:
        ValueError: The config names no network, the path leaves the shipped
            set, or an explicit path names a different network than the config.
    """
    from scripts import ROOT

    net = network_name_from_config(cfg)
    key = f"{split}_path"
    given = (cfg.get("scenarios") or {}).get(key)
    if given:
        p = Path(given)
    else:
        p = Path("data") / "networks" / net / "scenarios" / split
        if filename:
            p = p / filename
    if not p.is_absolute():
        p = ROOT / p
    _guard_network_path(p, f"scenarios.{key}")
    named = _network_of_path(p)
    if named is not None and named.lower() != net.lower():
        raise ValueError(
            f"scenarios.{key} points at network '{named}' but the config's "
            f"env.inp_path names '{net}'. Scoring one network's policy on "
            f"another network's fires is never intended; fix the config's "
            f"`scenarios` block (usually `scenarios: !include scenarios.yaml`)."
        )
    return p


def resolve_labels_path(cfg: Dict[str, Any], split: str = "train") -> Path | None:
    """Scenario-label path for ``split``, pinned to the config's OWN network.

    Label files of different networks can share every scenario id, so a label
    file from the wrong network joins on 100 % of rows and raises nothing.
    Tier, ``dn_return`` and ``rescuable`` would then all describe another
    network's fires while the corpus itself is correct, silently steering
    ``tier_exclude``, the oversampler, ``_probe_scenarios`` and the MD
    behaviour-cloning gate.

    So the guard is about AGREEMENT between the config's own network and the
    artefact, not membership of the shipped set.

    Args:
        cfg: Full training/eval config dict.
        split: Corpus split the labels belong to.

    Returns:
        Absolute path, or ``None`` when no ``labels_path`` is configured.

    Raises:
        ValueError: The path leaves the shipped set, or names a different
            network than the config's own ``env.inp_path``.
    """
    from scripts import ROOT

    # The block lives at top level as `scenario_sampling:` in the shipped
    # configs and is promoted to `scenarios.sampling` by the trainers, so both
    # spellings must resolve -- otherwise the guard is inert before promotion.
    given = (((cfg.get("scenarios") or {}).get("sampling") or {}).get("labels_path")
             or (cfg.get("scenario_sampling") or {}).get("labels_path"))
    if not given:
        return None
    net = network_name_from_config(cfg)
    p = Path(given)
    if not p.is_absolute():
        p = ROOT / p
    _guard_network_path(p, "scenarios.sampling.labels_path")
    named = _network_of_path(p)
    if named is not None and named.lower() != net.lower():
        raise ValueError(
            f"scenarios.sampling.labels_path points at network '{named}' but the "
            f"config's env.inp_path names '{net}'. Label files across networks "
            f"share every scenario id, so this would join silently and steer "
            f"tier_exclude, oversampling, the checkpoint probe and the BC gate "
            f"with another network's difficulty labels."
        )
    return p


def load_conveyance_labels(cfg: Dict[str, Any], split: str = "train") -> Dict[str, Any]:
    """``{scenario_id: severity}`` from the split's ``scenario_severity.json``, or {}.

    Produced by ``scripts/data/label_scenario_severity.py``. The entry that
    matters for sampling is ``conveyance_limited``: integrated demand over the
    burn window against usable storage plus source supply over the same window,
    with no hydraulic solve, so it is a property of the SYSTEM and never of
    which controller was tried.

    Deliberately NOT ``rescuable``, which is defined by a posture succeeding.
    The learnable prize is the gap between a posture and a better policy, so
    excluding scenarios a posture already handles deletes exactly what the
    benchmark exists to measure.
    """
    try:
        root = Path(resolve_scenario_path(cfg, split, filename=None))
    except Exception:                                           # noqa: BLE001
        return {}
    p = (root if root.is_dir() else root.parent) / "scenario_severity.json"
    if not p.is_file():
        return {}
    try:
        return (json.loads(p.read_text(encoding="utf-8")) or {}).get("scenarios", {}) or {}
    except Exception:                                           # noqa: BLE001
        return {}


def network_name_from_config(cfg: Dict[str, Any]) -> str:
    """Derive the network slug from a training/eval config dict.

    Looks for ``env.inp_path`` or top-level ``inp_path``.
    Raises if neither is present — network identity must be explicit.
    """
    inp = cfg.get("env", {}).get("inp_path") or cfg.get("inp_path", "")
    if not inp:
        raise ValueError(
            "Config has no env.inp_path — cannot derive the network name. "
            f"This package ships {sorted(NETWORKS)}; set "
            f"env.inp_path: data/inp/<network>.inp."
        )
    return network_name_from_inp(inp)


def runs_dir_for_config(cfg: Dict[str, Any], base: str = "runs") -> Path:
    """Return ``runs/<network>/`` for a given config.

    Usage in scripts::

        output_dir = runs_dir_for_config(cfg) / "baselines"
    """
    return Path(base) / network_name_from_config(cfg)


def data_network_dir(inp_path: str | Path) -> Path:
    """Return ``data/networks/<network>/`` for a given INP file.

    Auto-creates the directory if it doesn't exist. Restricted to the
    pinned network — a mistyped INP name must not silently mint a new
    network directory.

    Usage::

        net_dir = data_network_dir("data/inp/morganfield.inp")
        # -> Path("data/networks/morganfield")
    """
    from scripts import ROOT
    name = network_name_from_inp(inp_path)
    _assert_pinned_network(name, f"INP path '{inp_path}'")
    d = ROOT / "data" / "networks" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Config and checkpoint resolution
# ---------------------------------------------------------------------------

def load_config(path: Path) -> Dict[str, Any]:
    """Load configuration from YAML (with ``!include`` support) or JSON.

    Delegates to :func:`scripts.config_loader.load_config` which handles
    ``!include`` tags for composable configs.

    Args:
        path: Path to config file (YAML or JSON).

    Returns:
        Configuration dictionary.
    """
    from scripts.config_loader import load_config as _load_config

    return _load_config(path)


def resolve_checkpoint(
    run_dir: Path,
    ckpt_arg: str | None = None,
    *,
    algorithm: str | None = None,
) -> Path:
    """Find checkpoint file for a run.

    Searches for checkpoints in the following order:
    1. If ckpt_arg is provided, use it directly -- and if that path does not exist,
       retry it under ``run_dir`` and ``run_dir/checkpoints``. The bare-name form
       (``--checkpoint step_552960.pkl``) is what anyone sweeping checkpoints of one
       run types, and without the fallback it raises FileNotFoundError on a file that
       is plainly there. The fallback can only RESOLVE a path that would otherwise
       fail, so it cannot silently select a different checkpoint than an existing
       explicit path would have.
    2. For PPO algorithm, check for final.pkl
    3. Find the latest step_*.pkl checkpoint

    Args:
        run_dir: Path to the run directory.
        ckpt_arg: Explicit checkpoint path (optional).
        algorithm: Algorithm name ("ppo", etc.) for algorithm-specific logic.

    Returns:
        Path to the checkpoint file.

    Raises:
        FileNotFoundError: If no checkpoint can be found.
    """
    if ckpt_arg:
        direct = Path(ckpt_arg)
        if direct.exists():
            return direct
        for cand in (run_dir / ckpt_arg, run_dir / "checkpoints" / ckpt_arg):
            if cand.exists():
                return cand
        return direct      # let the caller raise on the path the user asked for

    ckpt_dir = run_dir / "checkpoints"

    # PPO often has final.pkl
    if algorithm and algorithm.lower() == "ppo":
        final_ckpt = ckpt_dir / "final.pkl"
        if final_ckpt.exists():
            return final_ckpt

    # Look for step checkpoints (sorted to get latest)
    candidates = sorted(ckpt_dir.glob("step_*.pkl"))
    if candidates:
        return candidates[-1]

    raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")


#: Band-score keys, stamped ONLY when the graded score is switched on.
#: DELIBERATELY NOT IN :data:`REWARD_FINGERPRINT_KEYS`, whose sorted tuple is
#: hashed into the keyset PREFIX -- adding them there would move the prefix on
#: every artifact ever stamped and report them all "not comparable", which is
#: the false-alarm failure the prefix exists to prevent. Same escape as
#: :data:`REWARD_FINGERPRINT_ACTION_KEYS`: absent or default -> payload
#: byte-identical to a stamp without these keys.
REWARD_FINGERPRINT_BAND_KEYS = ("band_score_mode", "band_saturation_m",
                                "band_over_margin_m", "band_quantile")

#: The band-score mode that reproduces the shipped reward exactly.
BAND_SCORE_DEFAULT = "indicator"

#: The demand-weighted hinge reward. Stamped ONLY when
#: ``band_score_mode == "demand_weighted_hinge"`` so a stamp under any other
#: band mode carries none of these keys. Same escape as the band keys above and
#: the action keys below.
BAND_SCORE_HINGE = "demand_weighted_hinge"
REWARD_FINGERPRINT_HINGE_KEYS = ("hinge_cap_m", "hinge_weight_floor_lps",
                                 "storage_tte_weight", "storage_tte_horizon_steps")


def graph_spec_hash(spec_dir: Path | str) -> str | None:
    """Content hash of the GRAPH a GNN trunk is built from, or None.

    THE GRAPH FULLY DETERMINES A GNN MODEL, so it is hashed beside the design
    bytes, the corpus content, the observation conditioning and the reward keys.
    The LOUD case (a node-count change) is at least recoverable from the
    parameter shapes; the SILENT one is a graph with unchanged ids and counts
    but changed ``edge_attr``, which a valve resize produces exactly.
    """
    import hashlib as _h

    p = Path(spec_dir) / "graph_spec.json"
    if not p.exists():
        return None
    return "sha256:" + _h.sha256(p.read_bytes()).hexdigest()[:16]


def epanet_scratch_prefix(tag: str = "wds") -> str:
    """A PRIVATE ``file_prefix`` for one WNTR ``run_sim`` call, in the temp dir.

    ``EpanetSimulator.run_sim()`` defaults to ``file_prefix='temp'``, so it
    writes ``temp.inp`` / ``temp.rpt`` / ``temp.bin`` INTO THE CURRENT DIRECTORY
    and two solves running from the same directory read each other's output.
    It does NOT reliably crash: a solve can silently read a one-row frame
    written by another solve running beside it and report every link at a
    constant flow all day.

    Unique per process AND per call, so a single process making concurrent or
    interleaved solves cannot collide with itself either. This is the helper to
    use.
    """
    import os as _os
    import tempfile as _tf
    import uuid as _uuid

    return _os.path.join(_tf.gettempdir(),
                         f"{tag}_{_os.getpid()}_{_uuid.uuid4().hex[:8]}")


def customer_set_hash(env_cfg: Dict[str, Any]) -> str | None:
    """Content hash of the junction set the reward is scored on, or None.

    THE SCORED SET IS PART OF THE REWARD (249 junctions with peak demand > 0
    against all 259 real ``J-*``), and a PATH is not that
    set: two runs naming the same file after it was edited stamp identically,
    and two naming different files with identical contents stamp differently.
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
#: Env knobs that change the reward when TRUE and are omitted when absent or
#: false, so a config that never mentions them stamps as if they did not exist.
REWARD_FINGERPRINT_FLAG_KEYS = ("solver_failure_is_truncation", "solve_final_step",
                                "pattern_index_by_clock")

#: THE DEMAND MODEL IS PART OF THE COMPARISON. `env_hinge.yaml` and
#: `env_hinge_dda.yaml` differ in exactly one line, and without this key their
#: do-nothing bars would stamp IDENTICALLY (reward, design, code and corpus
#: hashes all equal) while do-nothing survival differs sharply between PDA and
#: DDA -- so a policy paired against the wrong bar would report the demand
#: model as a return delta and as rescues.
#:
#: Stamped ONLY when it differs from the shipped PDA(25 / 0.1 / 0.5) defaults, so
#: an artifact on the defaults stamps byte-for-byte as one without these keys.
REWARD_FINGERPRINT_DYNAMICS_DEFAULTS = {"demand_model": "PDA",
                                        "pda_minimum_pressure": 0.1,
                                        "pda_pressure_exponent": 0.5}

#: Reward-relevant keys of an ``env`` config block. Two runs whose fingerprints
#: differ produced returns on DIFFERENT SCALES and must never be compared.
REWARD_FINGERPRINT_KEYS = (
    "reward_scale", "reward_clip", "step_penalty_clip",
    "fire_penalty_weight", "fire_penalty_normalization",
    "pressure_violation_weight", "over_pressure_weight",
    "service_pressure_min_m", "service_pressure_max_m", "pda_required_pressure",
    "terminate_below_m", "tank_penalty_weight", "smoothness_weight",
    "leakage_weight", "restoration_shaping_weight",
    # in-band income + fire-delivery income
    "in_band_bonus_weight", "fire_reward_weight",
    # the absorbing RATE, separate from step_penalty_clip. Without it a run at
    # one rate stamps identically to a run at another and pairs silently, which
    # is the whole failure mode this fingerprint exists to stop.
    "absorbing_charge_per_step",
)

#: Reward-affecting knobs that live OUTSIDE the ``env`` block. ``action_space``
#: owns them because they are action-shaped, but they SUBTRACT FROM THE REWARD
#: (``wds/envs/continuous.py``: ``reward -= action_cost * n_changed +
#: deviation_cost * mean|want - design|/scale``), so a fingerprint blind to them
#: pairs two different rewards silently.
#:
#: THEY ARE OMITTED FROM THE PAYLOAD WHEN ZERO OR ABSENT, and the KEYSET PREFIX
#: IS LEFT ALONE. That is deliberate: adding names to
#: :data:`REWARD_FINGERPRINT_KEYS` would change the prefix for every artifact
#: ever stamped and report them all "not comparable" against anything new --
#: the false-alarm failure the prefix exists to prevent. Omitting the default
#: instead means an artifact that does not use these knobs stamps EXACTLY as if
#: this constant did not exist, while one that does use them differs in the
#: payload and is correctly reported as a different reward.
#: `deadband` gates the toolkit WRITE (`wds/envs/continuous.py`: a commanded
#: move below it is not applied), so two arms differing only in it are
#: different MDPs.
REWARD_FINGERPRINT_ACTION_KEYS = ("action_cost", "deviation_cost", "deadband")


def design_fingerprint(env_cfg: Dict[str, Any]) -> str:
    """Stable short hash of the PHYSICAL MODEL an artifact was measured on.

    Hashes the bytes of ``env.inp_path``, which is the design: its actuators,
    their setpoints, the demand baked into ``[JUNCTIONS]`` and the
    ``[OPTIONS] DEMAND MULTIPLIER``. Written beside
    :func:`reward_fingerprint` into evaluations and baselines so a paired
    comparison can check that both sides ran on the same network AND the same
    design.

    WHY THE REWARD FINGERPRINT IS NOT ENOUGH. It covers the reward keys of the
    ``env`` block and nothing else, so two artifacts measured on DIFFERENT
    DESIGNS of the same network carry the same reward fingerprint and pair
    silently, and the paired delta then counts scenarios where do-nothing dies
    on one design and survives on the other as rescues or harms.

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
    """The DESIGN and CORPUS a training run was actually fed, for ``run_spec.contracts``.

    ``train_hash`` -- the config hashed to decide whether a run may be skipped --
    sees only PATH STRINGS for the model and the scenario corpus, never their
    bytes. A model or corpus rewritten IN PLACE therefore leaves the run
    directory skip-eligible, and it re-serves checkpoints trained on the old
    content. :func:`design_fingerprint` cannot catch it either: it stamps
    EVALUATIONS, and the question here is what the WEIGHTS were trained on.

    This is a STAMP, not a gate, and deliberately so. Folding the ``.inp`` bytes
    into ``train_hash`` would invalidate every run directory at once, the same
    reason the eval cache key excludes code -- an invalidation that large trains
    people out of re-running. The mismatch is reported at COMPARISON time
    instead, by :func:`provenance_drift`.

    Both trainers compute ``<split>_scenarios_hash`` over scenario CONTENT and
    pass it in. This adds the design half beside it and records the paths, so a
    drift report can name the file that moved.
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
            # A config that names no corpus for a split is normal (`stress` is
            # often absent). Recording nothing is right; failing is not.
            pass
    if compute_hashes:
        # Read and hash each split from disk. The trainers pass their own
        # already-computed hashes instead; this is for the COMPARISON side,
        # which has a run_spec to check against and no rollout to piggyback on.
        # Costs ~2 s for a 5000-scenario train split, ~0.1 s for eval.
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
    """Messages naming each stamped input whose CONTENT changed since training.

    Compares a ``run_spec.contracts`` block against a freshly computed
    :func:`training_provenance`. Returns [] when they agree on every key both
    sides carry.

    ABSENT IS NOT MATCHING, the same convention as the three fingerprints: a
    run without the stamp yields an UNVERIFIED note rather than silence,
    because "we did not check" and "it matches" are different claims.
    """
    msgs: list = []
    if not recorded:
        return ["training provenance absent (run predates the stamp); the design "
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
        # `*_corpus_hash`, NOT `*_scenarios_hash`: the latter hashes the
        # oversampled training SLOT LIST on the train split and the raw corpus
        # on the others, so it is not one quantity and cannot be compared
        # uniformly. See the trainers' hash block.
        k = f"{split}_corpus_hash"
        x, y = recorded.get(k), current.get(k)
        if x is None and split != "train":
            # BACKWARD READ, valid only off the train split. `eval`/`stress` are
            # never sampled, so a run recorded without `*_corpus_hash` has an
            # `*_scenarios_hash` that IS the corpus hash, and drift on such a
            # run stays measurable instead of unverifiable. Never applied to
            # `train`, where the two keys mean different things.
            x = recorded.get(f"{split}_scenarios_hash")
        if x and y and x != y:
            msgs.append(f"CORPUS DRIFT ({split}): trained against {x[:23]}..., "
                        f"the corpus now at {current.get(f'{split}_scenarios_path') or 'that path'} "
                        f"hashes to {y[:23]}...")
        elif x and not y:
            # A missing comparand is "could not check", never "checked and
            # matched": called without `compute_hashes`, `current` carries no
            # hash, and an `x and y` guard alone would skip every split and
            # report ZERO drift.
            msgs.append(f"corpus check ({split}) NOT RUN: the run records "
                        f"{x[:23]}... but the current hash was not supplied "
                        f"(pass compute_hashes=True)")
        elif not x and y:
            msgs.append(f"corpus check ({split}) NOT POSSIBLE: this run predates "
                        f"`{split}_corpus_hash`, so the corpus it trained on is UNVERIFIED")
    return msgs


def design_mismatch(a: str | None, b: str | None) -> str | None:
    """Human-readable reason two artifacts are not design-comparable, else None.

    Unknown stamps (``missing``/``absent:``/``None``) return a message saying the
    check could not run. A comparison whose design cannot be verified is not the
    same thing as one that is verified to match, and the caller should say so.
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

    ``action_space_cfg`` supplies the reward knobs that live outside ``env``
    (:data:`REWARD_FINGERPRINT_ACTION_KEYS`). It is optional, but a caller that
    HAS the block should pass it -- omitting it lets a ``deviation_cost`` run
    stamp as its control.

    Returned as ``"<keyset>:<payload>"``. Written into
    ``baseline_results_md_full.json`` and ``eval_md_*.json`` so a policy and the
    do-nothing bar it is compared against can be checked for a reward match
    instead of being paired on trust.

    THE KEYSET PREFIX IS LOAD-BEARING. Extending
    :data:`REWARD_FINGERPRINT_KEYS` changes every payload hash even when the
    reward is byte-identical, so without the prefix an artifact stamped before
    the extension looks like a MISMATCH against one stamped after. A false
    mismatch alarm is as damaging as a missed one — it discredits the guard.
    With the prefix, differing keysets report "not comparable" rather than
    "different reward".
    """
    payload = {k: env_cfg.get(k) for k in REWARD_FINGERPRINT_KEYS}
    # Outside-env reward knobs, added ONLY when active (see the constant's note):
    # a falsy value must leave the payload byte-identical to a stamp without
    # these keys, or every stamped artifact reports a spurious mismatch.
    for _k in REWARD_FINGERPRINT_ACTION_KEYS:
        _v = (action_space_cfg or {}).get(_k)
        if _v:
            payload[_k] = _v
    # The graded band score, stamped only when it is actually on. `indicator`
    # IS the shipped reward, so a config that leaves it alone must hash exactly
    # as one without the band keys.
    if str(env_cfg.get("band_score_mode", BAND_SCORE_DEFAULT)) != BAND_SCORE_DEFAULT:
        for _k in REWARD_FINGERPRINT_BAND_KEYS:
            payload[_k] = env_cfg.get(_k)
    if str(env_cfg.get("band_score_mode", BAND_SCORE_DEFAULT)) == BAND_SCORE_HINGE:
        for _k in REWARD_FINGERPRINT_HINGE_KEYS:
            payload[_k] = env_cfg.get(_k)
        # the SCORED SET, by content (see `customer_set_hash`)
        _cs = customer_set_hash(env_cfg)
        if _cs:
            payload["customer_set_sha"] = _cs
    for _k in REWARD_FINGERPRINT_FLAG_KEYS:
        if env_cfg.get(_k):
            payload[_k] = True
    # The DYNAMICS the reward is measured on (see the constant): stamped only
    # when they leave the shipped PDA(25/0.1/0.5) defaults.
    for _k, _default in REWARD_FINGERPRINT_DYNAMICS_DEFAULTS.items():
        _v = env_cfg.get(_k, _default)
        if _v is None:
            continue
        _differs = (str(_v).upper() != str(_default).upper() if isinstance(_default, str)
                    else abs(float(_v) - float(_default)) > 1e-12)
        if _differs:
            payload[_k] = _v
    keyset = hashlib.sha256(
        json.dumps(sorted(REWARD_FINGERPRINT_KEYS)).encode()).hexdigest()[:6]
    body = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return f"{keyset}:{body}"
