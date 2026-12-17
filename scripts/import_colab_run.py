#!/usr/bin/env python
"""Verify and import a completed Colab U-Net run folder into local experiments/phase4_unet/.

Strictly refuses to import if:
  - Any required file is missing (run_meta.json, train_log.csv, checkpoints/best.pth)
  - Any provenance hash (preprocess.yaml, splits.json, pack_manifest.json) mismatches local files
  - Checkpoint metadata disagrees with run_meta.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional

import torch

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH
from cthru.paths import resolve_path
from cthru.utils.run_meta import compute_sha256


def verify_and_import_colab_run(
    src_run_dir: Path | str,
    *,
    dest_root: Path | str = "experiments/phase4_unet",
    preprocess_config_path: Path | str = DEFAULT_PREPROCESS_CONFIG_PATH,
    splits_path: Path | str = "data/splits.json",
    pack_manifest_path: Optional[Path | str] = "data/processed/colab_pack/pack_manifest.json",
    require_pack_hash: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Verify hashes and metadata of a downloaded Colab run; copy to dest_root only if valid."""
    src = Path(src_run_dir).resolve()
    dest_base = resolve_path(dest_root)
    pre_p = resolve_path(preprocess_config_path)
    sp_p = resolve_path(splits_path)
    pack_p = resolve_path(pack_manifest_path) if pack_manifest_path is not None else None

    errors: List[str] = []
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Source Colab run directory not found: {src}")

    req_files = [
        src / "run_meta.json",
        src / "train_log.csv",
        src / "checkpoints" / "best.pth",
    ]
    for rf in req_files:
        if not rf.exists() or rf.stat().st_size == 0:
            errors.append(f"Missing or empty required run file: {rf.relative_to(src)}")

    if errors:
        raise ValueError("Refusing to import Colab run (missing files): " + "; ".join(errors))

    run_meta = json.loads((src / "run_meta.json").read_text(encoding="utf-8"))
    best_ckpt = torch.load(src / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    if not isinstance(best_ckpt, dict):
        raise ValueError("Refusing to import: checkpoints/best.pth is not a metadata-bearing dict checkpoint.")

    local_pre_sha = compute_sha256(pre_p)
    local_splits_sha = compute_sha256(sp_p)
    local_pack_sha = compute_sha256(pack_p) if (pack_p is not None and pack_p.exists()) else None

    if local_pre_sha is None:
        errors.append(f"Local preprocess config missing: {pre_p}")
    if local_splits_sha is None:
        errors.append(f"Local splits.json missing: {sp_p}")
    if require_pack_hash and local_pack_sha is None:
        errors.append(f"Local pack_manifest.json missing: {pack_p}")

    # 1. Check run_meta.json hashes vs local files
    rm_pre = run_meta.get("preprocess_config_sha256")
    rm_splits = run_meta.get("splits_sha256")
    rm_pack = run_meta.get("config", {}).get("pack_manifest_sha256")

    if rm_pre != local_pre_sha:
        errors.append(f"preprocess_config_sha256 mismatch in run_meta.json: remote={rm_pre} vs local={local_pre_sha}")
    if rm_splits != local_splits_sha:
        errors.append(f"splits_sha256 mismatch in run_meta.json: remote={rm_splits} vs local={local_splits_sha}")
    if require_pack_hash and rm_pack != local_pack_sha:
        errors.append(f"pack_manifest_sha256 mismatch in run_meta.json: remote={rm_pack} vs local={local_pack_sha}")

    # 2. Check best.pth metadata vs local files and vs run_meta.json
    ck_pre = best_ckpt.get("preprocess_config_sha256")
    ck_splits = best_ckpt.get("splits_sha256")
    ck_pack = best_ckpt.get("pack_manifest_sha256")

    if ck_pre != local_pre_sha:
        errors.append(f"preprocess_config_sha256 mismatch in best.pth: ckpt={ck_pre} vs local={local_pre_sha}")
    if ck_splits != local_splits_sha:
        errors.append(f"splits_sha256 mismatch in best.pth: ckpt={ck_splits} vs local={local_splits_sha}")
    if require_pack_hash and ck_pack != local_pack_sha:
        errors.append(f"pack_manifest_sha256 mismatch in best.pth: ckpt={ck_pack} vs local={local_pack_sha}")

    if best_ckpt.get("run_id") != run_meta.get("run_id"):
        errors.append(f"run_id mismatch: best.pth={best_ckpt.get('run_id')} vs run_meta.json={run_meta.get('run_id')}")
    if best_ckpt.get("seed") != run_meta.get("config", {}).get("seed"):
        errors.append(f"seed mismatch: best.pth={best_ckpt.get('seed')} vs run_meta.json={run_meta.get('config', {}).get('seed')}")
    arch = best_ckpt.get("architecture")
    if arch not in ("SARConditionedUNet", "SARConditionedCGAN", "SARConditionedDiffusion"):
        errors.append(f"Unexpected checkpoint architecture: {arch!r}")

    if errors:
        raise ValueError("Refusing to import Colab run (verification failed):\n  - " + "\n  - ".join(errors))

    run_id = str(run_meta["run_id"])
    is_quick_test = (
        bool(run_meta.get("config", {}).get("quick_test", False))
        or bool(best_ckpt.get("quick_test", False))
        or ("quicktest" in run_id.lower())
        or ("quicktest" in src.name.lower())
    )
    reportable = not is_quick_test
    stopped_by_time_cap = bool(
        best_ckpt.get(
            "stopped_by_time_cap",
            run_meta.get("stopped_by_time_cap", run_meta.get("config", {}).get("stopped_by_time_cap", False)),
        )
    )
    epochs_completed = best_ckpt.get(
        "epochs_completed",
        run_meta.get("epochs_completed", run_meta.get("config", {}).get("epochs_completed", best_ckpt.get("epoch"))),
    )
    training_status = best_ckpt.get("training_status") or run_meta.get("training_status") or (
        f"time-capped training, {epochs_completed} epochs"
        if stopped_by_time_cap
        else f"completed training, {epochs_completed} epochs"
    )

    dest = dest_base / run_id
    if dest.exists():
        if not overwrite:
            raise FileExistsError(f"Destination run folder already exists (pass --overwrite to replace): {dest}")
        shutil.rmtree(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)

    verification_record = {
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(src),
        "imported_dir": str(dest),
        "run_id": run_id,
        "architecture": arch,
        "experiment_name": best_ckpt.get("experiment_name"),
        "seed": best_ckpt.get("seed"),
        "quick_test": is_quick_test,
        "reportable": reportable,
        "stopped_by_time_cap": stopped_by_time_cap,
        "epochs_completed": epochs_completed,
        "training_status": training_status,
        "reportable_note": (
            "NOT REPORTABLE: quicktest sanity-check run (2 epochs, 1 seed). Do not cite in paper, README, or UI."
            if is_quick_test
            else (
                f"Verified run ({training_status})."
                if stopped_by_time_cap
                else "Verified full training run."
            )
        ),
        "best_epoch": best_ckpt.get("best_epoch"),
        "best_val_loss": best_ckpt.get("best_val_loss"),
        "best_val_ssim_cloud": best_ckpt.get("best_val_ssim_cloud"),
        "best_val_sam_cloud": best_ckpt.get("best_val_sam_cloud"),
        "stop_reason": best_ckpt.get("stop_reason") or run_meta.get("stop_reason"),
        "verified_hashes": {
            "preprocess_config_sha256": local_pre_sha,
            "splits_sha256": local_splits_sha,
            "pack_manifest_sha256": local_pack_sha,
            "best_ckpt_sha256": compute_sha256(dest / "checkpoints" / "best.pth"),
        },
    }
    (dest / "import_verification.json").write_text(json.dumps(verification_record, indent=2), encoding="utf-8")
    print(f"IMPORT VERIFIED OK ({arch}) -> {dest}")
    if stopped_by_time_cap:
        print(f"TRAINING STATUS: {training_status}")
    if is_quick_test:
        print(
            "WARNING: QUICKTEST RUN — NOT REPORTABLE. "
            "This 2-epoch sanity check is for pipeline verification only; do not report as model accuracy."
        )
    return verification_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify hashes and import a downloaded Colab U-Net run.")
    parser.add_argument("--src", type=Path, required=True, help="Path to downloaded Colab run directory")
    parser.add_argument("--dest-root", type=Path, default=Path("experiments/phase4_unet"))
    parser.add_argument("--preprocess-config", type=Path, default=Path(DEFAULT_PREPROCESS_CONFIG_PATH))
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--pack-manifest", type=Path, default=Path("data/processed/colab_pack/pack_manifest.json"))
    parser.add_argument("--allow-no-pack-hash", action="store_true", default=False, help="Allow runs trained directly from raw GeoTIFFs without pack_manifest_sha256")
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    try:
        verify_and_import_colab_run(
            args.src,
            dest_root=args.dest_root,
            preprocess_config_path=args.preprocess_config,
            splits_path=args.splits,
            pack_manifest_path=args.pack_manifest,
            require_pack_hash=not args.allow_no_pack_hash,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"IMPORT REFUSED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
