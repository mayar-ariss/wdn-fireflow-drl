"""The network pin and every path the pipeline resolves from a config.

The repo ships a closed set of networks, and every path chokepoint rejects
paths that reference any other. ``resolve_scenario_path`` and
``resolve_labels_path`` also check that a path agrees with the config's network.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

#: The repository root, independent of the caller's working directory.
ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Network pin: the repo ships a closed set of networks, and every path
# chokepoint below rejects any other (see the README's network table).
# To add one, add its data/networks/<name>/ directory and the name here:
#
#     morganfield   Morganfield Water Works, Union Co.          ky3
# ---------------------------------------------------------------------------
NETWORKS = frozenset({"morganfield"})


# Default network for error hints; not a restriction (see NETWORKS).
NETWORK = "morganfield"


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

    Paths in other checkouts are checked too; paths with no ``data/networks``
    component (e.g. pytest tmp fixtures) are not.
    """
    parts = p.resolve().parts
    for i in range(len(parts) - 2):
        if parts[i].lower() == "data" and parts[i + 1].lower() == "networks":
            _assert_pinned_network(parts[i + 2], source)
            return


def resolve_spec_dir(cfg: Dict[str, Any]) -> Path:
    """Absolute spec directory from ``cfg["env"]["spec_dir"]``; raises ValueError if unset."""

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
        ``data/networks/morganfield/morganfield.inp``  -> ``morganfield``
        ``morganfield_s00053.inp``                     -> ``morganfield``

    Raises ValueError if the stripped stem is outside :data:`NETWORKS`.
    """
    import re
    stem = Path(inp_path).stem                       # e.g. "morganfield_s00053"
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

    The default derives from ``env.inp_path``. An explicit path naming another
    network raises, since a paired delta joined by scenario id would otherwise
    subtract two different scenarios.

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
            f"another network's fires is never intended; drop the config's "
            f"`scenarios.{key}` and let it derive from env.inp_path."
        )
    return p


def resolve_labels_path(cfg: Dict[str, Any], split: str = "train") -> Path | None:
    """Scenario-label path for ``split``, pinned to the config's OWN network.

    Label files of different networks share scenario ids, so a wrong one would
    join silently; the guard checks agreement with the config's network.

    Args:
        cfg: Full training/eval config dict.
        split: Corpus split the labels belong to.

    Returns:
        Absolute path, or ``None`` when no ``labels_path`` is configured.

    Raises:
        ValueError: The path leaves the shipped set, or names a different
            network than the config's own ``env.inp_path``.
    """

    # Both spellings: trainers promote `scenario_sampling:` to `scenarios.sampling`.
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


def load_conveyance_labels(cfg: Dict[str, Any], split: str, corpus_hash: str) -> Dict[str, Any]:
    """``{scenario_id: severity}`` from the split's ``scenario_severity.json``, or {}
    when there is none. Raises when it was computed from another corpus.

    Written with the corpus by ``scripts/data/generate_scenarios.py``. Sampling uses
    ``conveyance_limited``, a property of the system, not ``rescuable``, which
    depends on a controller and would exclude exactly what the benchmark measures.
    """
    from wds.scenarios.library import load_stamped

    root = Path(resolve_scenario_path(cfg, split, filename=None))
    p = (root if root.is_dir() else root.parent) / "scenario_severity.json"
    if not p.is_file():
        return {}
    return load_stamped(p, corpus_hash).get("scenarios", {})


def network_name_from_config(cfg: Dict[str, Any]) -> str:
    """Network slug from ``env.inp_path`` or top-level ``inp_path``; raises ValueError if neither."""
    inp = cfg.get("env", {}).get("inp_path") or cfg.get("inp_path", "")
    if not inp:
        raise ValueError(
            "Config has no env.inp_path — cannot derive the network name. "
            f"This package ships {sorted(NETWORKS)}; set "
            f"env.inp_path: data/networks/<network>/<network>.inp."
        )
    return network_name_from_inp(inp)


def data_network_dir(inp_path: str | Path) -> Path:
    """Return ``data/networks/<network>/`` for a given INP file.

    Creates the directory if missing; the pin stops a mistyped name minting one.

    Usage::

        net_dir = data_network_dir("data/networks/morganfield/morganfield.inp")
        # -> Path("data/networks/morganfield")
    """
    name = network_name_from_inp(inp_path)
    _assert_pinned_network(name, f"INP path '{inp_path}'")
    d = ROOT / "data" / "networks" / name
    d.mkdir(parents=True, exist_ok=True)
    return d
