"""Container entrypoint for C-THRU on Hugging Face Spaces (Docker).

Responsibilities:
1. Ensure writable runtime directories exist (data/processed, data/user_data, checkpoints).
2. Optionally fetch a model checkpoint from Hugging Face Hub or a direct URL when
   configured via environment variables:
   - HF_CHECKPOINT_REPO (e.g. "username/cthru-checkpoints")
   - HF_CHECKPOINT_FILE (e.g. "best.pth" or "gen_only.pth")
   - HF_CHECKPOINT_DEST (optional relative path inside repo; defaults to
     "experiments/phase4_unet/deployed/checkpoints/best.pth" if filename is
     "best.pth", otherwise "checkpoints/<filename>")
   - CTHRUS_CHECKPOINT_URL / CTHRU_CHECKPOINT_URL (direct HTTP(S) download URL)
3. Exec Streamlit bound to 0.0.0.0:$PORT (default 7860 for Hugging Face Spaces).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import urllib.request

from cthru.paths import get_repo_root


def _ensure_runtime_dirs(root: Path) -> None:
    for rel in ("data/processed", "data/user_data", "checkpoints", ".streamlit"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    secrets_file = root / ".streamlit" / "secrets.toml"
    if not secrets_file.exists():
        secrets_file.touch()


def _resolve_dest(root: Path, filename: str) -> Path:
    custom = os.environ.get("CTHRU_CHECKPOINT_DEST") or os.environ.get("HF_CHECKPOINT_DEST")
    if custom:
        dest = Path(custom)
        return dest if dest.is_absolute() else (root / dest)
    base = Path(filename).name
    if base == "best.pth":
        return root / "experiments" / "phase4_unet" / "deployed" / "checkpoints" / "best.pth"
    return root / "checkpoints" / base


def _maybe_fetch_checkpoint(root: Path) -> None:
    hf_repo = os.environ.get("HF_CHECKPOINT_REPO", "").strip()
    hf_file = os.environ.get("HF_CHECKPOINT_FILE", "").strip()
    direct_url = os.environ.get("CTHRU_CHECKPOINT_URL", "").strip()

    if hf_repo and hf_file:
        dest = _resolve_dest(root, hf_file)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cthru-entrypoint] Checkpoint already present: {dest}", flush=True)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[cthru-entrypoint] Downloading {hf_repo}/{hf_file} -> {dest}", flush=True)
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=hf_repo,
            filename=hf_file,
            repo_type=os.environ.get("HF_CHECKPOINT_REPO_TYPE", "model"),
            token=os.environ.get("HF_TOKEN") or None,
        )
        shutil.copyfile(downloaded, dest)
        print(f"[cthru-entrypoint] Checkpoint ready: {dest} ({dest.stat().st_size} bytes)", flush=True)
        return

    if direct_url:
        filename = Path(direct_url.split("?")[0]).name or "gen_only.pth"
        dest = _resolve_dest(root, filename)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cthru-entrypoint] Checkpoint already present: {dest}", flush=True)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[cthru-entrypoint] Fetching checkpoint from URL -> {dest}", flush=True)
        urllib.request.urlretrieve(direct_url, dest)
        print(f"[cthru-entrypoint] Checkpoint ready: {dest} ({dest.stat().st_size} bytes)", flush=True)


def main() -> None:
    root = get_repo_root()
    os.chdir(root)
    _ensure_runtime_dirs(root)
    try:
        _maybe_fetch_checkpoint(root)
    except Exception as exc:
        print(f"[cthru-entrypoint] Warning: checkpoint download skipped/failed: {exc}", file=sys.stderr, flush=True)

    port = os.environ.get("PORT", "7860")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    print(f"[cthru-entrypoint] Launching: {' '.join(cmd)}", flush=True)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
