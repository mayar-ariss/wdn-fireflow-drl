"""Utilities shared by every script: worker sizing, logging setup, config
loading (YAML with ``!include``) and the seed override.

The network pin and path resolution live in :mod:`wds.paths`, run
directories in :mod:`scripts.runs`, fingerprints in :mod:`scripts.provenance`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Union

import yaml


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

class IncludeLoader(yaml.SafeLoader):
    """YAML loader whose ``!include`` tag inserts another file's contents,
    resolved relative to the including file's directory."""

    def __init__(self, stream):
        super().__init__(stream)
        self._base_path = Path(stream.name).parent.resolve()

    def compose_mapping_node(self, anchor):
        """YAML keeps the last of two equal keys, so a block written twice would lose the first."""
        node = super().compose_mapping_node(anchor)
        keys = [str(k.value) for k, _ in node.value]
        twice = sorted({k for k in keys if keys.count(k) > 1})
        if twice:
            raise ValueError(f"{self.name}, block at line {node.start_mark.line + 1}: {twice} written twice")
        return node

    def include(self, node: yaml.Node) -> Any:
        include_path = (self._base_path / self.construct_scalar(node)).resolve()
        if not include_path.exists():
            raise FileNotFoundError(f"Include file not found: {include_path}\n"
                                    f"Referenced from: {self._base_path}")
        with open(include_path, encoding="utf-8") as f:
            return yaml.load(f, Loader=IncludeLoader)


IncludeLoader.add_constructor("!include", IncludeLoader.include)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """A YAML config, with ``!include`` resolved; raises FileNotFoundError for a
    missing config or include."""
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        return yaml.load(f, Loader=IncludeLoader) or {}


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
    "wds.scenarios.scenario_spec",      # one line per scenario of a corpus in an older format
    "jax._src.xla_bridge",
    "jax._src.cloud_tpu_init",
]


def silence_noisy_loggers() -> None:
    """Suppress verbose WNTR and JAX backend logging. Call once at startup."""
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

    The seed also replaces a pinned ``scenario_seed`` (and logs it), so seed
    replicates do not share one scenario order. The run name gains ``_s<seed>``,
    idempotently. ``seed=None`` is a no-op.
    """
    run_name = str((cfg.get("run") or {}).get("name", default_run_name))
    if seed is None:
        return run_name, int(cfg.get("seed", 42))

    seed = int(seed)
    cfg["seed"] = seed
    collection = cfg.setdefault("collection", {})
    pinned = collection.get("scenario_seed")
    collection["scenario_seed"] = seed
    suffix = f"_s{seed}"
    # Append unless the name already describes this exact seed. `endswith`
    # alone is not enough: `..._s42` may pin `scenario_seed` 242.
    if not (run_name.endswith(suffix) and pinned == seed):
        run_name = run_name + suffix
    cfg.setdefault("run", {})["name"] = run_name
    logging.getLogger(__name__).info(
        "--seed %d: master seed and scenario_seed set to %d%s; run name -> %s",
        seed, seed,
        f" (replacing the config's pinned {pinned})" if pinned is not None else "",
        run_name)
    return run_name, seed
