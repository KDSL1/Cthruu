"""Repository path resolution utilities for C-THRU.

Provides a single source of truth for resolving data, config, results,
checkpoints, and report files relative to the project root, independent
of current working directory or execution context.
"""

from pathlib import Path
import os


def get_repo_root() -> Path:
    """Resolve the repository root directory.
    
    Searches upward from this file for pyproject.toml or .git,
    falling back to known relative structure (src/cthru/paths.py -> root).
    """
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists() or (parent / "site_config.toml").exists():
            return parent
    # Default fallback: 2 levels up from src/cthru
    return Path(__file__).resolve().parents[2]


def resolve_path(rel_or_abs_path: Path | str) -> Path:
    """Resolve a path relative to the repo root unless already absolute."""
    p = Path(rel_or_abs_path)
    if p.is_absolute():
        return p
    return get_repo_root() / p
