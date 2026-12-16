"""Algorithm identity: how a strategy id is spelled.

Deliberately imports nothing, so both the registry and the config loader can read it without
creating an import cycle.
"""

from __future__ import annotations


def canonical_algorithm_id(algorithm_id: str) -> str:
    """An algorithm id as stored and registered: trimmed and lower-cased."""
    return str(algorithm_id or "").strip().lower()
