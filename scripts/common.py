"""Utilities shared by every script: worker sizing, logging setup, config
loading, the seed override and private EPANET scratch paths.

The network pin and path resolution live in :mod:`wds.paths`, run
directories in :mod:`scripts.runs`, fingerprints in :mod:`scripts.provenance`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict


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
    """Suppress verbose WNTR, WDS and JAX backend logging. Call once at startup."""
    import warnings
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)
    # Suppress JAX TPU_LIBRARY_PATH UserWarning
    warnings.filterwarnings("ignore", message=".*TPU_LIBRARY_PATH.*")


def configure_logging(level: int = logging.INFO) -> None:
    """Standard-library logging for the entry-point scripts, with library noise silenced."""
    logging.basicConfig(level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    silence_noisy_loggers()


def apply_seed_override(cfg: Dict[str, Any], seed: int | None,
                        default_run_name: str) -> tuple:
    """Fold an explicit ``--seed`` into *cfg* so it produces an independent run.

    Returns ``(run_name, master_seed)``. Mutates *cfg* in place; call it before
    the config is hashed into ``train_hash`` and before ``resolve_run_dir``.
    Otherwise the seed reaches only the RNGs, and a second seed either skips as
    up-to-date or forks to an anonymous ``<name>_1``.

    The seed also replaces a pinned ``base_seed`` (and logs it), so seed
    replicates do not share one scenario order. The run name gains ``_s<seed>``,
    idempotently. ``seed=None`` is a no-op.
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
    # Append unless the name already describes this exact seed. `endswith`
    # alone is not enough: `..._s42` may pin `base_seed` 242.
    if not (run_name.endswith(suffix) and pinned == seed):
        run_name = run_name + suffix
    cfg.setdefault("run", {})["name"] = run_name
    logging.getLogger(__name__).info(
        "--seed %d: master seed and scenario_seed set to %d%s; run name -> %s",
        seed, seed,
        f" (replacing the config's pinned {pinned})" if pinned is not None else "",
        run_name)
    return run_name, seed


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


def epanet_scratch_prefix(tag: str = "wds") -> str:
    """A private ``file_prefix`` for one WNTR ``run_sim`` call, in the temp dir.

    The default ``file_prefix='temp'`` writes into the current directory, so two
    solves there silently read each other's output. Unique per process and per
    call.
    """
    import os as _os
    import tempfile as _tf
    import uuid as _uuid

    return _os.path.join(_tf.gettempdir(),
                         f"{tag}_{_os.getpid()}_{_uuid.uuid4().hex[:8]}")
