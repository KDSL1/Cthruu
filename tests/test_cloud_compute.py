"""Tests for Cloud Academic Credits & Multi-GPU compute integration.

Covers:
  - scripts/cloud_train_matrix.py:
      * 9-run matrix dry-run plan (3 models x 3 seeds), no --max-minutes by default, --resume enabled
      * Strict refusal of --final-test / --split test
      * inspect_existing_run logic (completed, early-stopped, time-capped, preempted)
      * Cloud sync CLI command construction (gs://, s3://, az://) and local mirror directory sync
      * Tiny CPU end-to-end orchestrate_cloud_matrix run + local bucket sync + skip-if-completed
  - Spot-VM hardening in scripts/train_unet.py:
      * Atomic checkpointing (no leftover .tmp files)
      * Resume skip when early stopping was already reached
  - scripts/after_cloud.ps1:
      * Strict refusal of --final-test / -FinalTest / --split test
      * Static guarantee of --split val only
  - scripts/cloud_bootstrap.sh & docs/CLOUD_COMPUTE.md presence
"""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import torch
import yaml

from cthru.paths import resolve_path

REPO_ROOT = resolve_path(".")
CLOUD_MATRIX_SCRIPT = resolve_path("scripts/cloud_train_matrix.py")
CLOUD_BOOTSTRAP_SH = resolve_path("scripts/cloud_bootstrap.sh")
AFTER_CLOUD_PS1 = resolve_path("scripts/after_cloud.ps1")
CLOUD_DOC = resolve_path("docs/CLOUD_COMPUTE.md")
TRAIN_UNET_SCRIPT = resolve_path("scripts/train_unet.py")
REAL_PACK_DIR = resolve_path("data/processed/colab_pack")


def test_cloud_matrix_dry_run_builds_full_9_run_plan(tmp_path: Path):
    """Dry-run builds 3 models x 3 seeds = 9 jobs with --resume and no forced --max-minutes."""
    mod = runpy.run_path(str(CLOUD_MATRIX_SCRIPT))
    out_root = tmp_path / "cloud_runs"

    summary = mod["orchestrate_cloud_matrix"](
        repo_root=REPO_ROOT,
        models=mod["DEFAULT_MODELS"],
        seeds=mod["DEFAULT_SEEDS"],
        pack_dir=REAL_PACK_DIR,
        out_root=out_root,
        sync_uri=str(tmp_path / "remote_mirror"),
        device="cpu",
        dry_run=True,
    )

    assert summary["dry_run"] is True
    assert summary["test_split_touched"] is False
    assert summary["max_minutes"] is None
    assert len(summary["jobs"]) == 9

    expected_ids = {
        f"{m}_seed{s}"
        for m in ("unet_opt_mask", "unet_sar_opt_mask", "cgan_sar_opt_mask")
        for s in (42, 137, 2026)
    }
    assert set(summary["jobs"].keys()) == expected_ids

    for rid, info in summary["jobs"].items():
        cmd = info["command"]
        assert "--resume" in cmd
        assert "--max-minutes" not in cmd
        assert "--final-test" not in cmd
        if rid.startswith("cgan"):
            assert any(str(tok).endswith("train_cgan.py") for tok in cmd)
        else:
            assert any(str(tok).endswith("train_unet.py") for tok in cmd)


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--final-test"],
        ["--split", "test"],
        ["--test-split"],
    ],
)
def test_cloud_matrix_cli_refuses_test_split_flags(bad_args):
    """scripts/cloud_train_matrix.py MUST refuse any test-split / --final-test flag."""
    proc = subprocess.run(
        [sys.executable, str(CLOUD_MATRIX_SCRIPT), "--dry-run", *bad_args],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode == 2
    assert "REFUSED" in combined


def test_inspect_existing_run_handles_completed_early_timecap_and_preempted(tmp_path: Path):
    """Completed and early-stopped runs are skipped; time-capped and preempted runs resume."""
    mod = runpy.run_path(str(CLOUD_MATRIX_SCRIPT))
    inspect_fn = mod["inspect_existing_run"]

    def _make_run(name: str, meta_obj: dict) -> Path:
        rd = tmp_path / name
        (rd / "checkpoints").mkdir(parents=True)
        (rd / "train_log.csv").write_text("epoch,val_loss\n1,0.1\n", encoding="utf-8")
        (rd / "checkpoints" / "best.pth").write_bytes(b"BEST")
        (rd / "checkpoints" / "last.pth").write_bytes(b"LAST")
        (rd / "run_meta.json").write_text(json.dumps(meta_obj), encoding="utf-8")
        return rd

    # Completed 80/80
    r_done = _make_run(
        "done",
        {
            "stopped_by_time_cap": False,
            "stopped_by_preemption": False,
            "epochs_completed": 80,
            "training_status": "completed training, 80 epochs",
            "config": {"total_epochs": 80, "stopped_early": False},
        },
    )
    assert inspect_fn(r_done, target_epochs=80)["complete"] is True

    # Early-stopped at epoch 34/80
    r_early = _make_run(
        "early",
        {
            "stopped_by_time_cap": False,
            "stopped_by_preemption": False,
            "epochs_completed": 34,
            "training_status": "early-stopped training, 34 epochs",
            "config": {"total_epochs": 80, "stopped_early": True},
        },
    )
    assert inspect_fn(r_early, target_epochs=80)["complete"] is True

    # Time-capped at epoch 20/80 -> must NOT be considered complete (must resume)
    r_tcap = _make_run(
        "tcap",
        {
            "stopped_by_time_cap": True,
            "stopped_by_preemption": False,
            "epochs_completed": 20,
            "training_status": "time-capped training, 20 epochs",
            "config": {"total_epochs": 80, "stopped_early": False},
        },
    )
    st_tcap = inspect_fn(r_tcap, target_epochs=80)
    assert st_tcap["complete"] is False
    assert st_tcap["resume_detected"] is True

    # Preempted by Spot VM SIGTERM at epoch 12/80 -> must resume
    r_pre = _make_run(
        "preempted",
        {
            "stopped_by_time_cap": False,
            "stopped_by_preemption": True,
            "epochs_completed": 12,
            "training_status": "preempted training, 12 epochs",
            "config": {"total_epochs": 80, "stopped_early": False},
        },
    )
    st_pre = inspect_fn(r_pre, target_epochs=80)
    assert st_pre["complete"] is False
    assert st_pre["resume_detected"] is True


def test_build_sync_command_for_gcp_aws_azure_and_local(tmp_path: Path):
    """Verify cloud sync CLI command builders for gs://, s3://, az://, and local directories."""
    mod = runpy.run_path(str(CLOUD_MATRIX_SCRIPT))
    build_cmd = mod["build_sync_command"]

    local_dir = tmp_path / "runs"

    # GCP gcloud preferred
    cmd_gcloud = build_cmd(
        local_dir, "gs://my-bucket/runs", direction="push", which_fn=lambda x: "/usr/bin/gcloud" if x == "gcloud" else None
    )
    assert cmd_gcloud == ["gcloud", "storage", "rsync", "--recursive", str(local_dir), "gs://my-bucket/runs"]

    # GCP gsutil fallback
    cmd_gsutil = build_cmd(
        local_dir, "gs://my-bucket/runs", direction="pull", which_fn=lambda x: "/usr/bin/gsutil" if x == "gsutil" else None
    )
    assert cmd_gsutil == ["gsutil", "-m", "rsync", "-r", "gs://my-bucket/runs", str(local_dir)]

    # AWS S3
    cmd_aws = build_cmd(
        local_dir, "s3://my-bucket/runs", direction="push", which_fn=lambda x: "/usr/bin/aws" if x == "aws" else None
    )
    assert cmd_aws == ["aws", "s3", "sync", str(local_dir), "s3://my-bucket/runs"]

    # Azure AzCopy
    cmd_az = build_cmd(
        local_dir, "az://container/runs", direction="push", which_fn=lambda x: "/usr/bin/azcopy" if x == "azcopy" else None
    )
    assert cmd_az == ["azcopy", "sync", str(local_dir), "az://container/runs", "--recursive=true"]

    # Local directory -> None (handled natively via shutil.copytree)
    assert build_cmd(local_dir, str(tmp_path / "mirror"), direction="push") is None


def test_unet_atomic_save_and_early_stop_resume_skips_extra_epochs(tmp_path: Path):
    """Verify atomic checkpoint writes leave no .tmp files and early-stopped resume runs 0 extra epochs."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    train_mod = runpy.run_path(str(TRAIN_UNET_SCRIPT))
    cfg = yaml.safe_load(resolve_path("configs/unet_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    cfg["model"]["base_channels"] = 8
    cfg["model"]["depth"] = 2
    cfg["training"]["crop_size"] = 64
    cfg["training"]["batch_size"] = 2
    cfg["training"]["early_stopping_patience"] = 1  # triggers as soon as 1 epoch has no improvement

    run_dir = tmp_path / "unet_early_stop_test"
    res1 = train_mod["train_single_seed"](
        cfg=cfg,
        seed=42,
        out_dir=run_dir,
        manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
        splits_path=REAL_PACK_DIR / "meta" / "splits.json",
        preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        pack_dir=REAL_PACK_DIR,
        device_str="cpu",
        epochs_override=1,
        max_train_tiles=2,
        max_val_tiles=2,
    )
    assert res1["epochs_completed"] == 1
    assert not list(run_dir.rglob("*.tmp"))

    # Simulate last.pth having reached early_stopping_patience (1) already
    last_p = run_dir / "checkpoints" / "last.pth"
    payload = torch.load(last_p, map_location="cpu", weights_only=False)
    payload["epochs_without_improvement"] = 1
    torch.save(payload, last_p)

    # Resuming with epochs_override=5 must skip extra epochs immediately and mark early-stopped
    res2 = train_mod["train_single_seed"](
        cfg=cfg,
        seed=42,
        out_dir=run_dir,
        manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
        splits_path=REAL_PACK_DIR / "meta" / "splits.json",
        preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        pack_dir=REAL_PACK_DIR,
        device_str="cpu",
        resume=True,
        epochs_override=5,
        max_train_tiles=2,
        max_val_tiles=2,
    )
    assert res2["stopped_early"] is True
    assert res2["epochs_completed"] == 1
    assert res2["training_status"] == "early-stopped training, 1 epochs"
    assert not list(run_dir.rglob("*.tmp"))


def test_cloud_matrix_end_to_end_local_mirror_sync_and_skip(tmp_path: Path):
    """Run 1 tiny quicktest job through orchestrate_cloud_matrix with local sync mirror, then verify skip."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    mod = runpy.run_path(str(CLOUD_MATRIX_SCRIPT))
    out_root = tmp_path / "vm_runs"
    mirror_dir = tmp_path / "cloud_bucket_mirror"

    # First run: executes 1 quicktest epoch on 2 tiles and pushes to mirror_dir
    res1 = mod["orchestrate_cloud_matrix"](
        repo_root=REPO_ROOT,
        models=["unet_opt_mask"],
        seeds=[42],
        pack_dir=REAL_PACK_DIR,
        out_root=out_root,
        sync_uri=str(mirror_dir),
        device="cpu",
        epochs_override=1,
        max_train_tiles=2,
        max_val_tiles=2,
        quick_test=True,
        skip_pack_verify=True,
    )
    assert res1["ok"] is True
    rid = "unet_opt_mask_seed42_quicktest"
    assert res1["jobs"][rid]["state"] == "completed"
    assert (out_root / "cloud_matrix_status.json").exists()
    assert (mirror_dir / rid / "checkpoints" / "best.pth").exists()
    assert (mirror_dir / rid / "run_meta.json").exists()

    # Second run on a fresh VM directory pulling from mirror_dir -> automatically skips completed run!
    fresh_vm_root = tmp_path / "fresh_spot_vm_runs"
    res2 = mod["orchestrate_cloud_matrix"](
        repo_root=REPO_ROOT,
        models=["unet_opt_mask"],
        seeds=[42],
        pack_dir=REAL_PACK_DIR,
        out_root=fresh_vm_root,
        sync_uri=str(mirror_dir),
        sync_pull=True,
        device="cpu",
        epochs_override=1,
        max_train_tiles=2,
        max_val_tiles=2,
        quick_test=True,
        skip_pack_verify=True,
    )
    assert res2["ok"] is True
    assert res2["jobs"][rid]["state"] == "skipped_completed"


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--final-test"],
        ["-FinalTest"],
        ["--split", "test"],
    ],
)
def test_after_cloud_ps1_refuses_final_test(tmp_path: Path, extra_args):
    """scripts/after_cloud.ps1 MUST refuse --final-test / -FinalTest / --split test."""
    assert AFTER_CLOUD_PS1.exists()
    dummy_runs = tmp_path / "dummy_runs"
    dummy_runs.mkdir()

    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(AFTER_CLOUD_PS1),
        "-RunsDir",
        str(dummy_runs),
        *extra_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode != 0
    assert "REFUSED" in combined

    script_text = AFTER_CLOUD_PS1.read_text(encoding="utf-8")
    assert '"--split", "val"' in script_text


def test_cloud_bootstrap_and_docs_present():
    """Verify bootstrap script and cloud compute documentation exist with core safeguards."""
    assert CLOUD_BOOTSTRAP_SH.exists()
    sh_txt = CLOUD_BOOTSTRAP_SH.read_text(encoding="utf-8")
    assert "cloud_train_matrix.py" in sh_txt
    assert "gs://" in sh_txt and "s3://" in sh_txt

    assert CLOUD_DOC.exists()
    doc_txt = CLOUD_DOC.read_text(encoding="utf-8")
    assert "after_cloud.ps1" in doc_txt
    assert "Scene 112" in doc_txt
    assert "AWS Cloud Credit for Research" in doc_txt
