"""Where the configuration file lives."""

from __future__ import annotations

import os
from pathlib import Path

from .defaults import CONFIG_FILE


def _project_root() -> Path:
    # src/core/config/paths.py -> src/core/config -> src/core -> src -> repo root.
    return Path(__file__).resolve().parents[3]


def _resolve_path(path: str | None, default: str = CONFIG_FILE) -> Path:
    if not path:
        return _project_root() / default
    candidate = Path(path)
    return candidate if candidate.is_absolute() else _project_root() / candidate


def config_file_path(path: str | None = None) -> Path:
    return _resolve_path(path or os.getenv("TRADING_CONFIG_FILE", CONFIG_FILE), CONFIG_FILE)
