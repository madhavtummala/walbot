"""Algorithm identity: the canonical ids.

Deliberately imports nothing, so both the registry and the config loader can read it without
creating an import cycle.
"""

from __future__ import annotations

DEFAULT_STRATEGY_ID = "dippy_dca"


def canonical_algorithm_id(algorithm_id: str) -> str:
    """The id in its registered spelling. Input hygiene, not a rename map."""
    return str(algorithm_id or "").strip().lower()
