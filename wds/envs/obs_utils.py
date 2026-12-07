"""Observation map utilities shared across WDS environment modules.

This module consolidates utility functions for parsing and extracting
information from observation map JSON structures.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple


def segment_bounds(obs_map: Dict[str, Any], name: str) -> Tuple[int, int] | None:
    """Get start index and length for a named observation segment.

    Args:
        obs_map: Observation map dict with 'segments' list.
        name: Name of the segment to find.

    Returns:
        Tuple of (start, length) or None if segment not found.
    """
    segments = obs_map.get("segments")
    if not isinstance(segments, list):
        return None
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        if seg.get("name") == name:
            return int(seg.get("start", 0)), int(seg.get("length", 0))
    return None
