"""Stage and deploy C-THRU to a Hugging Face Docker Space.

Usage:
    python scripts/deploy_hf_space.py --repo-id <username>/c-thru
    python scripts/deploy_hf_space.py --repo-id <username>/c-thru --private
    python scripts/deploy_hf_space.py --repo-id <username>/c-thru --checkpoint experiments/portable_smoke/checkpoints/gen_only.pth
    python scripts/deploy_hf_space.py --stage-only   # dry-run staging without uploading

Requires Hugging Face authentication via `hf auth login` or `HF_TOKEN` env var.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

from cthru.paths import get_repo_root


SPACE_README_FRONTMATTER = """---
title: C-THRU
emoji: 🛰️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
short_description: SAR-conditioned optical satellite cloud removal (SEN12MS-CR)
pinned: false
---

"""

ROOT_FILES = [
    "Dockerfile",
    ".dockerignore",
    "requirements-hf.txt",
    "pyproject.toml",
    "site_config.toml",
    "app.py",
]

RELATIVE_FILES = [
    ".streamlit/config.toml",
    "data/splits.json",
    "data/papers_table.json",
    "scripts/hf_entrypoint.py",
]

RELATIVE_DIRS = [
    "src",
    "configs",
    "results",
]


def _ignore_copy(_dir: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo", ".pyd", ".db")):
            ignored.add(name)
    return ignored


def build_stage(
    root: Path,
    stage_dir: Path,
    checkpoint: Path | None = None,
) -> Path:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for rel in ROOT_FILES + RELATIVE_FILES:
        src = root / rel
        if not src.exists():
            raise FileNotFoundError(f"Required deployment file missing: {src}")
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for rel_dir in RELATIVE_DIRS:
        src_dir = root / rel_dir
        if not src_dir.exists():
            raise FileNotFoundError(f"Required deployment directory missing: {src_dir}")
        shutil.copytree(src_dir, stage_dir / rel_dir, ignore=_ignore_copy)

    # Create Space README.md with YAML frontmatter required by HF Spaces Docker SDK
    readme_src = root / "README.md"
    readme_body = readme_src.read_text(encoding="utf-8") if readme_src.exists() else "# C-THRU\n"
    if readme_body.lstrip().startswith("---"):
        space_readme = readme_body
    else:
        space_readme = SPACE_README_FRONTMATTER + readme_body
    (stage_dir / "README.md").write_text(space_readme, encoding="utf-8")

    if checkpoint is not None:
        ckpt_src = checkpoint if checkpoint.is_absolute() else (root / checkpoint)
        if not ckpt_src.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_src}")
        if ckpt_src.name == "best.pth":
            ckpt_dst = stage_dir / "experiments" / "phase4_unet" / "deployed" / "checkpoints" / "best.pth"
            # Allow experiments/ in .dockerignore when baking a checkpoint directly
            dockerignore_p = stage_dir / ".dockerignore"
            di_text = dockerignore_p.read_text(encoding="utf-8")
            di_text = di_text.replace("experiments/\n", "")
            dockerignore_p.write_text(di_text, encoding="utf-8")
        else:
            ckpt_dst = stage_dir / "checkpoints" / ckpt_src.name
        ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_src, ckpt_dst)

    return stage_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy C-THRU to a Hugging Face Docker Space.")
    parser.add_argument(
        "--repo-id",
        help="Target Space ID, e.g. 'username/c-thru' (defaults to '<your-hf-username>/c-thru' if omitted).",
    )
    parser.add_argument("--private", action="store_true", help="Create the Space as private (default: public).")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional local .pth checkpoint to bundle into the Space.",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Build the clean staging folder (.tmp/hf_space_stage) without uploading.",
    )
    parser.add_argument(
        "--commit-message",
        default="Deploy C-THRU Streamlit Docker Space",
        help="Commit message for the Hub upload.",
    )
    args = parser.parse_args()

    root = get_repo_root()
    stage_dir = root / ".tmp" / "hf_space_stage"
    build_stage(root, stage_dir, checkpoint=args.checkpoint)

    staged_files = sorted(p.relative_to(stage_dir) for p in stage_dir.rglob("*") if p.is_file())
    total_mb = sum((stage_dir / rel).stat().st_size for rel in staged_files) / (1024 * 1024)
    print(f"Staged {len(staged_files)} files ({total_mb:.2f} MB) in {stage_dir}")

    if args.stage_only:
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Error: huggingface_hub is not installed. Run: pip install huggingface_hub", file=sys.stderr)
        return 1

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        print(
            "Error: Not authenticated with Hugging Face.\n"
            "Run `hf auth login` (with a Write token from https://huggingface.co/settings/tokens) "
            "or set $env:HF_TOKEN, then re-run this script.",
            file=sys.stderr,
        )
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    username = who.get("name")
    repo_id = args.repo_id or f"{username}/c-thru"
    if "/" not in repo_id:
        repo_id = f"{username}/{repo_id}"

    print(f"Authenticated as: {username}")
    print(f"Ensuring Docker Space exists: {repo_id} (private={args.private})")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    print(f"Uploading staged files to https://huggingface.co/spaces/{repo_id} ...")
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message=args.commit_message,
    )
    print(f"Deployed! View build logs & live app at: https://huggingface.co/spaces/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
