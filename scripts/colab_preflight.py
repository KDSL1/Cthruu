#!/usr/bin/env python
"""Pre-flight verification before uploading C-THRU Phase 4 files to Google Colab.

Checks:
  1. data/processed/colab_pack.zip exists, recomputes SHA-256, compares with:
       - the reported Phase 4 colab_pack.zip SHA-256
       - data/processed/colab_pack/pack_manifest.json (and the copy inside the zip)
  2. data/processed/cthru_code.zip exists and is up to date with src/, scripts/,
     configs/, pyproject.toml, and README.md. If any source file is newer than the
     zip (or files were added/removed), automatically rebuilds cthru_code.zip
     (unless --no-rebuild is passed) and recomputes its SHA-256.
  3. notebooks/colab_phase4.ipynb exists, is valid notebook JSON, and contains the
     top beginner settings variables (CONFIG, NUM_SEEDS, QUICK_TEST).

Prints a clear PASS/FAIL list plus exact file sizes and SHA-256 hashes to upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import yaml

from cthru.paths import resolve_path

# Hashes reported after Phase 4 preparation (commit 2fdcfd5)
REPORTED_PACK_ZIP_SHA256 = "ba80550b63af7db31e9633af82b1f3a4f012c2a7675d5e5b9c2af04140cf52d5"
REPORTED_PACK_MANIFEST_SHA256 = "d2ea14b1fa95fe1cf1f44ef8f4cd0d04479b39fab3a4e1c2e7a16dec69cbbf60"
PREVIOUS_REPORTED_CODE_ZIP_SHA256 = "be07885582b2730331b175602ebda3d76a5f42c52ad292bf12962755270a1371"

CODE_SOURCE_DIRS = ("src", "scripts", "configs")
CODE_ROOT_FILES = ("pyproject.toml", "README.md")
IGNORED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB ({num_bytes:,} bytes)"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB ({num_bytes:,} bytes)"
    return f"{num_bytes:,} bytes"


def collect_code_source_files(repo_root: Path) -> List[Path]:
    """Collect all source files that belong in cthru_code.zip in deterministic sorted order."""
    files: List[Path] = []
    for fname in CODE_ROOT_FILES:
        p = repo_root / fname
        if p.is_file():
            files.append(p)

    for dirname in CODE_SOURCE_DIRS:
        base = repo_root / dirname
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(repo_root).parts
            if any(part in IGNORED_DIR_NAMES or part.endswith(".egg-info") for part in rel_parts):
                continue
            if p.suffix.lower() in IGNORED_SUFFIXES:
                continue
            files.append(p)

    # Deduplicate and sort by POSIX relative path
    uniq = {p.relative_to(repo_root).as_posix(): p for p in files}
    return [uniq[k] for k in sorted(uniq.keys())]


def build_code_zip(repo_root: Path, code_zip_path: Path) -> Dict[str, Any]:
    """Build data/processed/cthru_code.zip from current repo source files."""
    files = collect_code_source_files(repo_root)
    code_zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = code_zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = p.relative_to(repo_root).as_posix()
            zf.write(p, arcname=arcname)
    tmp_zip.replace(code_zip_path)
    return {
        "path": str(code_zip_path),
        "file_count": len(files),
        "size_bytes": code_zip_path.stat().st_size,
        "sha256": sha256_file(code_zip_path),
    }


def check_code_zip_staleness(repo_root: Path, code_zip_path: Path) -> Tuple[bool, List[str]]:
    """Return (is_stale, reasons) comparing current source files against code_zip_path."""
    if not code_zip_path.exists():
        return True, [f"Code archive does not exist: {code_zip_path}"]

    reasons: List[str] = []
    zip_mtime = code_zip_path.stat().st_mtime
    source_files = collect_code_source_files(repo_root)
    expected_members = {p.relative_to(repo_root).as_posix() for p in source_files}

    try:
        with zipfile.ZipFile(code_zip_path, "r") as zf:
            actual_members = set(zf.namelist())
    except zipfile.BadZipFile:
        return True, [f"Code archive is corrupted / not a valid zip: {code_zip_path}"]

    added = sorted(expected_members - actual_members)
    removed = sorted(actual_members - expected_members)
    if added:
        reasons.append(f"{len(added)} new source file(s) not in zip (e.g. {', '.join(added[:3])})")
    if removed:
        reasons.append(f"{len(removed)} removed file(s) still in zip (e.g. {', '.join(removed[:3])})")

    newer: List[str] = []
    for p in source_files:
        if p.stat().st_mtime > zip_mtime + 1e-6:
            newer.append(p.relative_to(repo_root).as_posix())
    if newer:
        reasons.append(f"{len(newer)} source file(s) newer than zip (e.g. {', '.join(newer[:3])})")

    return (len(reasons) > 0), reasons


def run_preflight(
    *,
    repo_root: Path | str = ".",
    pack_dir: Optional[Path | str] = None,
    pack_zip: Optional[Path | str] = None,
    code_zip: Optional[Path | str] = None,
    notebook_path: Optional[Path | str] = None,
    expected_pack_zip_sha256: Optional[str] = REPORTED_PACK_ZIP_SHA256,
    expected_pack_manifest_sha256: Optional[str] = REPORTED_PACK_MANIFEST_SHA256,
    previous_code_zip_sha256: Optional[str] = PREVIOUS_REPORTED_CODE_ZIP_SHA256,
    auto_rebuild: bool = True,
    check_diffusion_configs: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run all Colab upload preflight checks and return a structured report."""
    root = resolve_path(repo_root) if repo_root == "." else Path(repo_root).resolve()
    pack_dir_p = Path(pack_dir).resolve() if pack_dir is not None else (root / "data" / "processed" / "colab_pack")
    pack_zip_p = Path(pack_zip).resolve() if pack_zip is not None else (root / "data" / "processed" / "colab_pack.zip")
    code_zip_p = Path(code_zip).resolve() if code_zip is not None else (root / "data" / "processed" / "cthru_code.zip")
    nb_p = Path(notebook_path).resolve() if notebook_path is not None else (root / "notebooks" / "colab_phase4.ipynb")
    manifest_p = pack_dir_p / "pack_manifest.json"

    checks: List[Dict[str, Any]] = []
    uploads: List[Dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # 1. Check pack_manifest.json on disk
    disk_manifest_sha: Optional[str] = None
    manifest_data: Optional[Dict[str, Any]] = None
    if not manifest_p.exists():
        _add("pack_manifest.json exists", False, f"Missing: {manifest_p}")
    else:
        disk_manifest_sha = sha256_file(manifest_p)
        try:
            manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception as exc:
            _add("pack_manifest.json valid JSON", False, f"Invalid JSON: {exc}")
        else:
            tile_count = manifest_data.get("tile_count")
            if expected_pack_manifest_sha256 and disk_manifest_sha != expected_pack_manifest_sha256:
                _add(
                    "pack_manifest.json SHA-256",
                    False,
                    f"Mismatch: computed={disk_manifest_sha} vs reported={expected_pack_manifest_sha256}",
                )
            else:
                _add(
                    "pack_manifest.json SHA-256",
                    True,
                    f"Matches reported hash ({disk_manifest_sha[:16]}..., tiles={tile_count})",
                )

    # 2. Check colab_pack.zip exists, SHA-256 matches reported hash, and internal pack_manifest.json matches disk
    if not pack_zip_p.exists():
        _add("colab_pack.zip exists", False, f"Missing: {pack_zip_p} (run scripts/build_colab_pack.py)")
    else:
        pack_zip_sha = sha256_file(pack_zip_p)
        pack_zip_size = pack_zip_p.stat().st_size
        sha_ok = (expected_pack_zip_sha256 is None) or (pack_zip_sha == expected_pack_zip_sha256)
        if sha_ok:
            _add(
                "colab_pack.zip SHA-256",
                True,
                f"Matches reported hash ({pack_zip_sha[:16]}..., {format_size(pack_zip_size)})",
            )
        else:
            _add(
                "colab_pack.zip SHA-256",
                False,
                f"Mismatch: computed={pack_zip_sha} vs reported={expected_pack_zip_sha256}",
            )

        # Verify pack_manifest.json inside colab_pack.zip matches disk pack_manifest.json
        try:
            with zipfile.ZipFile(pack_zip_p, "r") as zf:
                if "pack_manifest.json" not in zf.namelist():
                    _add("colab_pack.zip internal pack_manifest.json", False, "pack_manifest.json missing inside zip")
                else:
                    zip_man_bytes = zf.read("pack_manifest.json")
                    zip_man_sha = sha256_bytes(zip_man_bytes)
                    if disk_manifest_sha is not None and zip_man_sha != disk_manifest_sha:
                        _add(
                            "colab_pack.zip internal pack_manifest.json",
                            False,
                            f"Zip manifest ({zip_man_sha[:16]}...) != disk manifest ({disk_manifest_sha[:16]}...)",
                        )
                    else:
                        zip_man = json.loads(zip_man_bytes.decode("utf-8"))
                        expected_files = len(zip_man.get("files", {})) + 1  # files + pack_manifest.json
                        actual_files = len(zf.namelist())
                        if actual_files != expected_files:
                            _add(
                                "colab_pack.zip internal pack_manifest.json",
                                False,
                                f"Zip member count ({actual_files}) != manifest count+1 ({expected_files})",
                            )
                        else:
                            _add(
                                "colab_pack.zip internal pack_manifest.json",
                                True,
                                f"Matches disk pack_manifest.json ({actual_files} zip members)",
                            )
        except zipfile.BadZipFile:
            _add("colab_pack.zip valid archive", False, f"Corrupted zip archive: {pack_zip_p}")

        uploads.append({
            "role": "Data pack (upload to MyDrive/CTHRU/colab_pack.zip)",
            "path": str(pack_zip_p),
            "size_bytes": pack_zip_size,
            "size_human": format_size(pack_zip_size),
            "sha256": pack_zip_sha,
        })

    # 3. Check cthru_code.zip exists & is up to date (auto-rebuild if stale and auto_rebuild=True)
    rebuilt_code_zip = False
    is_stale, stale_reasons = check_code_zip_staleness(root, code_zip_p)
    if is_stale:
        if auto_rebuild:
            rebuilt_info = build_code_zip(root, code_zip_p)
            rebuilt_code_zip = True
            new_sha = rebuilt_info["sha256"]
            prev_note = (
                f"previous reported={previous_code_zip_sha256[:16]}..."
                if previous_code_zip_sha256
                else "no prior hash"
            )
            _add(
                "cthru_code.zip up to date",
                True,
                f"Rebuilt ({'; '.join(stale_reasons)}) -> {rebuilt_info['file_count']} files, "
                f"new SHA-256={new_sha[:16]}... ({prev_note})",
            )
        else:
            _add(
                "cthru_code.zip up to date",
                False,
                f"Missing or stale (--no-rebuild set): {'; '.join(stale_reasons)}",
            )
    else:
        code_sha = sha256_file(code_zip_p)
        match_note = (
            "matches previous reported hash"
            if (previous_code_zip_sha256 and code_sha == previous_code_zip_sha256)
            else "up to date with current source (hash differs from earlier Phase 4 prep zip)"
        )
        _add(
            "cthru_code.zip up to date",
            True,
            f"Up to date ({code_sha[:16]}..., {match_note})",
        )

    if code_zip_p.exists():
        code_size = code_zip_p.stat().st_size
        code_sha = sha256_file(code_zip_p)
        uploads.append({
            "role": "Code archive (upload to MyDrive/CTHRU/cthru_code.zip)",
            "path": str(code_zip_p),
            "size_bytes": code_size,
            "size_human": format_size(code_size),
            "sha256": code_sha,
        })

    # 4. Check notebooks/colab_phase4.ipynb exists & contains beginner settings cell
    if not nb_p.exists():
        _add("notebooks/colab_phase4.ipynb exists", False, f"Missing: {nb_p}")
    else:
        try:
            nb = json.loads(nb_p.read_text(encoding="utf-8"))
            cells = nb.get("cells", [])
            code_sources = "\n".join(
                "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"
            )
            required_vars = ("CONFIG", "NUM_SEEDS", "QUICK_TEST", "MAX_MINUTES")
            missing_vars = [v for v in required_vars if v not in code_sources]
            if nb.get("nbformat") != 4 or not cells:
                _add("notebooks/colab_phase4.ipynb valid", False, "Not a valid nbformat 4 notebook")
            elif missing_vars:
                _add(
                    "notebooks/colab_phase4.ipynb settings",
                    False,
                    f"Missing required settings variable(s): {missing_vars}",
                )
            else:
                nb_size = nb_p.stat().st_size
                nb_sha = sha256_file(nb_p)
                _add(
                    "notebooks/colab_phase4.ipynb ready",
                    True,
                    f"Valid nbformat 4 notebook ({len(cells)} cells, settings CONFIG/NUM_SEEDS/QUICK_TEST/MAX_MINUTES present)",
                )
                uploads.append({
                    "role": "Colab notebook (open directly in Google Colab)",
                    "path": str(nb_p),
                    "size_bytes": nb_size,
                    "size_human": format_size(nb_size),
                    "sha256": nb_sha,
                })
        except Exception as exc:
            _add("notebooks/colab_phase4.ipynb valid", False, f"Failed to parse notebook JSON: {exc}")

    # 5. Check diffusion configs & verify their hashes match the copies packed in cthru_code.zip
    diffusion_config_hashes: Dict[str, str] = {}
    do_diff_check = (
        check_diffusion_configs
        if check_diffusion_configs is not None
        else (root / "configs" / "unet_sar_opt_mask.yaml").exists()
    )
    if do_diff_check:
        expected_diff_cfgs = (
            ("configs/diffusion_sar_opt_mask.yaml", "diffusion_sar_opt_mask", True),
            ("configs/diffusion_opt_mask.yaml", "diffusion_opt_mask", False),
        )
        for rel_cfg, expected_exp, expected_sar in expected_diff_cfgs:
            cfg_p = root / rel_cfg
            if not cfg_p.exists():
                _add(f"{rel_cfg} exists", False, f"Missing diffusion config: {cfg_p}")
                continue
            try:
                cfg_obj = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
                exp_val = str(cfg_obj.get("experiment_name", ""))
                sar_val = bool(cfg_obj.get("model", {}).get("use_sar"))
                t_val = int(cfg_obj.get("diffusion", {}).get("timesteps", 0))
                disk_sha = sha256_file(cfg_p)
                diffusion_config_hashes[rel_cfg] = disk_sha

                zip_hash_ok = True
                zip_detail = ""
                if code_zip_p.exists():
                    with zipfile.ZipFile(code_zip_p, "r") as zf:
                        if rel_cfg not in zf.namelist():
                            zip_hash_ok = False
                            zip_detail = "missing in cthru_code.zip"
                        else:
                            zip_sha = sha256_bytes(zf.read(rel_cfg))
                            if zip_sha != disk_sha:
                                zip_hash_ok = False
                                zip_detail = f"zip hash {zip_sha[:12]} != disk hash {disk_sha[:12]}"
                            else:
                                zip_detail = "matches cthru_code.zip"

                if exp_val != expected_exp or sar_val != expected_sar or t_val != 1000 or not zip_hash_ok:
                    _add(
                        f"{rel_cfg} valid & hash",
                        False,
                        f"exp={exp_val!r} (expected {expected_exp!r}), use_sar={sar_val} (expected {expected_sar}), "
                        f"T={t_val}, zip={zip_detail}",
                    )
                else:
                    _add(
                        f"{rel_cfg} valid & hash",
                        True,
                        f"SHA-256={disk_sha[:16]}... (T={t_val}, use_sar={sar_val}, {zip_detail})",
                    )
            except Exception as exc:
                _add(f"{rel_cfg} valid & hash", False, f"Failed to parse YAML: {exc}")

    overall_ok = all(c["ok"] for c in checks)
    return {
        "ok": overall_ok,
        "rebuilt_code_zip": rebuilt_code_zip,
        "checks": checks,
        "uploads": uploads,
        "diffusion_config_hashes": diffusion_config_hashes,
    }


def print_preflight_report(report: Dict[str, Any]) -> None:
    print("=" * 84)
    print("C-THRU PHASE 4 — COLAB PREFLIGHT CHECK")
    print("=" * 84)
    for chk in report["checks"]:
        tag = "[PASS]" if chk["ok"] else "[FAIL]"
        print(f"  {tag} {chk['name']}: {chk['detail']}")

    print("-" * 84)
    print("FILES TO UPLOAD TO GOOGLE DRIVE (MyDrive/CTHRU/) / OPEN IN COLAB:")
    total_bytes = 0
    for item in report["uploads"]:
        total_bytes += int(item["size_bytes"])
        print(f"  * {item['role']}")
        print(f"      File   : {item['path']}")
        print(f"      Size   : {item['size_human']}")
        print(f"      SHA-256: {item['sha256']}")
    print(f"  Total upload size: {format_size(total_bytes)}")
    print("=" * 84)
    print(f"OVERALL PREFLIGHT RESULT: {'PASS — READY FOR COLAB UPLOAD' if report['ok'] else 'FAIL — FIX ITEMS ABOVE BEFORE UPLOADING'}")
    print("=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight check & auto-refresh before Google Colab Phase 4 upload.")
    parser.add_argument("--no-rebuild", action="store_true", default=False, help="Do NOT auto-rebuild cthru_code.zip if missing/stale (fail instead)")
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--pack-zip", type=Path, default=None)
    parser.add_argument("--code-zip", type=Path, default=None)
    parser.add_argument("--notebook", type=Path, default=None)
    args = parser.parse_args()

    report = run_preflight(
        pack_dir=args.pack_dir,
        pack_zip=args.pack_zip,
        code_zip=args.code_zip,
        notebook_path=args.notebook,
        auto_rebuild=not args.no_rebuild,
    )
    print_preflight_report(report)
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
