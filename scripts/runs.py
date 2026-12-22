"""Run directories: input hashing and skip-on-unchanged, completed-run lookup,
purging, and checkpoint resolution.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict

from wds.paths import ROOT, network_name_from_config


# ---------------------------------------------------------------------------
# Hash-based skip logic (idempotent pipeline runs)
# ---------------------------------------------------------------------------

def compute_input_hash(cfg: Dict[str, Any], *paths: Path | str) -> str:
    """Hash of the files a result is computed from: the config's model and scored
    junctions, plus ``paths`` (its corpus, catalog, checkpoint, ...).

    A config names files by path only, so every skip key needs this, or a file
    rebuilt in place reads as up-to-date. Hashes names and contents, so renaming a
    file also invalidates the cache. Missing files are silently skipped.
    """
    env = cfg.get("env") or {}
    named = [ROOT / env[k] for k in ("inp_path", "customer_junctions_path") if env.get(k)]
    h = hashlib.sha256()
    for p in sorted(str(x) for x in (*named, *paths)):
        pp = Path(p)
        if pp.exists():
            h.update(pp.name.encode())
            h.update(pp.read_bytes())
    return h.hexdigest()[:16]


def should_skip(
    output_path: Path,
    input_hash: str,
    label: str = "",
) -> bool:
    """Check if *output_path* exists and was produced from the same inputs.

    The hash is stored in a sidecar file ``<output_dir>/.<stem>.hash``.
    For directories, ``<dir>/.run_hash`` is used.

    The key covers declared inputs only, not code, so a code fix does not
    invalidate it. Callers should expose ``--force`` and stamp a
    :func:`code_fingerprint`; deleting the sidecar also forces a re-run.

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
    """The run dir, base or numeric fork, already completed with *input_hash*.

    Trainers check the base name while :func:`resolve_run_dir` forks to
    ``<run_name>_1``, ``_2`` ... and :func:`mark_done` stamps the fork, so once the
    base holds a different-hash run a base-only check misses forever.

    Returns the matching directory, or ``None``. Silent, so the caller can name it.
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


def purge_run_dir(run_dir: "Path | str", *, dry_run: bool = False) -> Dict[str, Any]:
    """Force a run directory to be re-runnable, defeating :func:`should_skip`.

    Deletes the ``checkpoints/.run_hash`` sidecar (the minimum needed) and
    reports what else is present.

    Args:
        run_dir: The run directory (``runs/<net>/<name>``).
        dry_run: Report only; delete nothing.

    Returns:
        Dict with ``run_dir``, ``existed``, ``hash_removed``, ``checkpoints``,
        ``log_rows`` and ``freed_bytes``.
    """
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


def runs_dir_for_config(cfg: Dict[str, Any], base: str = "runs") -> Path:
    """Return ``runs/<network>/`` for a given config.

    Usage in scripts::

        output_dir = runs_dir_for_config(cfg) / "baselines"
    """
    return Path(base) / network_name_from_config(cfg)


def resolve_checkpoint(run_dir: Path, ckpt_arg: str | None = None) -> Path:
    """Find checkpoint file for a run.

    Searches for checkpoints in the following order:
    1. ``ckpt_arg`` if given; a path that does not exist is retried under
       ``run_dir`` and ``run_dir/checkpoints``, so a bare ``step_N.pkl`` works.
       The fallback only resolves paths that would otherwise fail.
    2. ``checkpoints/final.pkl``
    3. The ``step_*.pkl`` with the highest step number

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
    final_ckpt = ckpt_dir / "final.pkl"
    if final_ckpt.exists():
        return final_ckpt

    # by step number: as text, step_50000 sorts after step_450000
    candidates = list(ckpt_dir.glob("step_*.pkl"))
    if candidates:
        return max(candidates, key=lambda p: int(p.stem.split("_")[1]))

    raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
