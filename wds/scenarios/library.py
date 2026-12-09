from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List

from .scenario_spec import ScenarioSpec, coerce_scenario


def load_scenarios(path: str | Path) -> List[ScenarioSpec]:
    path = Path(path)
    if path.is_dir():
        path = path / "scenarios.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"scenario list not found: {path}")
    return [ScenarioSpec.from_dict(json.loads(s)) for s in map(str.strip, path.read_text().splitlines()) if s]


def scenario_list_hash(specs: Iterable[ScenarioSpec]) -> str:
    hashes = [coerce_scenario(spec).scenario_hash for spec in specs]
    blob = json.dumps(hashes, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def load_stamped(path: str | Path, corpus_hash: str) -> dict:
    """A JSON file derived from a corpus split, refused unless its ``corpus_hash``
    is the hash of the scenarios it will be joined to.

    Derived files join by scenario id, and ids repeat across regenerations, so a
    file computed from another corpus would otherwise join silently.
    """
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    got = d.get("corpus_hash") if isinstance(d, dict) else None
    if got != corpus_hash:
        raise ValueError(f"{path} was computed from corpus {str(got)[:23]}..., not from the "
                         f"{corpus_hash[:23]}... it would join; rebuild it for this corpus")
    return d
