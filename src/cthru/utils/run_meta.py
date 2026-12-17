"""Standardized run metadata provenance writer for all C-THRU experiments (Phase 3+).

Every experiment / evaluation script writes a ``run_meta.json`` alongside its
results containing:
- run_id
- timestamp_utc
- git_commit (+ git_dirty flag)
- config (experiment parameters)
- preprocess_config_sha256 (from configs/preprocess.yaml)
- splits_sha256 (from data/splits.json)
- manifest_sha256 (from data/manifest.csv)
- data_manifest_json_sha256 (from data/processed/data_manifest.json if present)
- runtime versions (Python, PyTorch, NumPy, platform, CUDA availability)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, Optional
import uuid

import numpy as np
import torch

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH
from cthru.paths import get_repo_root, resolve_path


def compute_sha256(path: Path | str) -> Optional[str]:
    """Compute SHA-256 hex digest of a file, or return None if missing."""
    p = resolve_path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_info(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Return current git HEAD commit hash and dirty status (read-only)."""
    cwd = repo_root or get_repo_root()
    commit = "unknown"
    dirty: Optional[bool] = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        commit = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def make_run_id(prefix: str = "run") -> str:
    """Generate a deterministic-format unique UTC run identifier."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{short_uid}"


def build_run_metadata(
    *,
    run_id: Optional[str] = None,
    run_prefix: str = "exp",
    config: Optional[Dict[str, Any]] = None,
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    splits_path: Path | str = "data/splits.json",
    manifest_path: Path | str = "data/manifest.csv",
    data_manifest_json_path: Path | str = "data/processed/data_manifest.json",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble full standardized provenance metadata for an experiment run."""
    repo_root = get_repo_root()
    git_info = get_git_info(repo_root)

    pre_p = resolve_path(preprocess_config_path)
    sp_p = resolve_path(splits_path)
    man_p = resolve_path(manifest_path)
    dman_p = resolve_path(data_manifest_json_path)

    meta: Dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id or make_run_id(run_prefix),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "config": config if config is not None else {},
        "preprocess_config_path": str(pre_p),
        "preprocess_config_sha256": compute_sha256(pre_p),
        "splits_path": str(sp_p),
        "splits_sha256": compute_sha256(sp_p),
        "manifest_path": str(man_p),
        "manifest_sha256": compute_sha256(man_p),
        "data_manifest_json_path": str(dman_p),
        "data_manifest_json_sha256": compute_sha256(dman_p),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "platform": platform.platform(),
    }
    if extra:
        meta["extra"] = extra
    return meta


def write_run_metadata(
    output_path: Path | str,
    *,
    run_id: Optional[str] = None,
    run_prefix: str = "exp",
    config: Optional[Dict[str, Any]] = None,
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    splits_path: Path | str = "data/splits.json",
    manifest_path: Path | str = "data/manifest.csv",
    data_manifest_json_path: Path | str = "data/processed/data_manifest.json",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build and write ``run_meta.json`` to ``output_path``."""
    meta = build_run_metadata(
        run_id=run_id,
        run_prefix=run_prefix,
        config=config,
        preprocess_config_path=preprocess_config_path,
        splits_path=splits_path,
        manifest_path=manifest_path,
        data_manifest_json_path=data_manifest_json_path,
        extra=extra,
    )
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
