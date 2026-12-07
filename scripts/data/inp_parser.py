"""Shared INP file parsing utilities.

Provides a function to read sections from EPANET .inp files without
loading the full WNTR model (which is slow and requires EPANET binaries).
Used by export_graph_spec.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import List


def read_section_rows(
    inp_path: Path,
    section: str,
) -> List[List[str]]:
    """Read all data rows from a single INP section.

    Skips blank lines, comment lines (starting with ``;``), and inline
    comments.  Returns each row as a list of whitespace-split tokens.

    Args:
        inp_path: Path to .inp file.
        section: Section name without brackets (e.g. ``"JUNCTIONS"``).

    Returns:
        List of token lists, one per data row in the section.
    """
    target = section.upper().strip("[]")
    rows: List[List[str]] = []
    in_section = False
    for line in inp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            in_section = s.strip("[]").upper() == target
            continue
        if not in_section:
            continue
        # Strip inline comments
        s = s.split(";", 1)[0].strip()
        if s:
            rows.append(s.split())
    return rows

