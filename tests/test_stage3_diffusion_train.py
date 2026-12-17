"""Stage 3 tests: diffusion training, EMA, resume, SSIM/SAM selection, stop_reason, and compute wiring.

All smoke runs use CPU, real pack tiles (train/val only — NEVER Test Scene 112),
and tiny model/step settings for speed. Quick-test runs are never reported as accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pandas as pd
import pytest
import torch
import yaml

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH
from cthru.paths import resolve_path

REPO_ROOT = resolve_path(".")
REAL_PACK_DIR = resolve_path("data/processed/colab_pack")
TRAIN_DIFF_SCRIPT = resolve_path("scripts/train_diffusion.py")
TRAIN_UNET_SCRIPT = resolve_path("scripts/train_unet.py")
TRAIN_CGAN_SCRIPT = resolve_path("scripts/train_cgan.py")
IMPORT_SCRIPT = resolve_path("scripts/import_colab_run.py")
CLOUD_MATRIX_SCRIPT = resolve_path("scripts/cloud_train_matrix.py")
PREFLIGHT_SCRIPT = resolve_path("scripts/colab_preflight.py")


def _tiny_diffusion_cfg(cfg_rel: str = "configs/diffusion_sar_opt_mask.yaml") -> dict:
    cfg = yaml.safe_load(resolve_path(cfg_rel).read_text(encoding="utf-8"))
    cfg["model"]["base_channels"] = 8
    cfg["model"]["depth"] = 2
    cfg["model"]["time_emb_dim"] = 32
    cfg["training"]["crop_size"] = 64
    cfg["training"]["batch_size"] = 2
    cfg["training"]["val_sample_every_epochs"] = 1
    cfg["training"]["val_ddim_steps"] = 2
    cfg["training"]["val_num_samples"] = 2
    cfg["training"]["val_sample_max_tiles"] = 2
    return cfg


def test_diffusion_configs_match_convention():
    for rel, exp, sar in (
        ("configs/diffusion_sar_opt_mask.yaml", "diffusion_sar_opt_mask", True),
        ("configs/diffusion_opt_mask.yaml", "diffusion_opt_mask", False),
    ):
        p = resolve_path(rel)
        assert p.exists(), f"Missing {rel}"
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert cfg["experiment_name"] == exp
        assert cfg["model"]["architecture"] == "SARConditionedDiffusion"
        assert cfg["model"]["use_sar"] is sar
        assert cfg["diffusion"]["timesteps"] == 1000
        assert cfg["diffusion"]["schedule"] == "cosine"
        assert cfg["training"]["seeds"] == [42, 137, 2026]
        assert float(cfg["training"]["ema_decay"]) > 0.9
        assert float(cfg["loss"]["cloud_weight"]) >= 1.0


def test_ssim_then_sam_model_selection_comparator():
    """best.pth selection must rank by cloud-region SSIM then SAM, never PSNR alone."""
    mod = runpy.run_path(str(TRAIN_DIFF_SCRIPT))
    is_better = mod["is_better_ssim_sam"]

    # First finite SSIM always wins over None
    assert is_better(0.60, 10.0, None, None) is True
    # Strictly higher SSIM wins even if SAM is slightly higher
    assert is_better(0.65, 11.0, 0.60, 10.0) is True
    # Lower SSIM loses even with better SAM
    assert is_better(0.58, 5.0, 0.60, 10.0) is False
    # Tie in SSIM (within tol=1e-4) is broken by lower SAM
    assert is_better(0.60005, 8.5, 0.60000, 10.0) is True
    assert is_better(0.60005, 10.5, 0.60000, 10.0) is False


@pytest.mark.parametrize("bad_args", [["--final-test"], ["--split", "test"], ["--test-split"]])
def test_train_diffusion_refuses_test_split(tmp_path: Path, bad_args):
    """scripts/train_diffusion.py MUST refuse test split flags and programmatic test calls."""
    proc = subprocess.run(
        [sys.executable, str(TRAIN_DIFF_SCRIPT), "--config", "configs/diffusion_sar_opt_mask.yaml", *bad_args],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert proc.returncode == 2
    assert "REFUSED" in combined

    mod = runpy.run_path(str(TRAIN_DIFF_SCRIPT))
    with pytest.raises(PermissionError, match="REFUSED"):
        mod["train_diffusion_single_seed"](
            cfg=_tiny_diffusion_cfg(),
            seed=42,
            out_dir=tmp_path / "refused_run",
            manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
            splits_path=REAL_PACK_DIR / "meta" / "splits.json",
            preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
            pack_dir=REAL_PACK_DIR,
            device_str="cpu",
            split_guard="test",
        )


def test_diffusion_quicktest_ema_resume_selection_and_import(tmp_path: Path):
    """End-to-end CPU smoke on real tiles: quick-test, EMA diff, resume, best.pth selection, and import."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    diff_mod = runpy.run_path(str(TRAIN_DIFF_SCRIPT))
    import_mod = runpy.run_path(str(IMPORT_SCRIPT))
    cfg = _tiny_diffusion_cfg("configs/diffusion_sar_opt_mask.yaml")
    run_dir = tmp_path / "diffusion_sar_opt_mask_seed42_quicktest"

    # 1. Epoch 1 smoke run (quick-test)
    r1 = diff_mod["train_diffusion_single_seed"](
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
        quick_test=True,
    )
    assert r1["epochs_completed"] == 1
    assert r1["stop_reason"] == "completed"
    assert (run_dir / "run_meta.json").exists()
    assert (run_dir / "train_log.csv").exists()
    assert (run_dir / "checkpoints" / "best.pth").exists()
    assert (run_dir / "checkpoints" / "last.pth").exists()

    # Verify EMA weights differ from raw weights after optimizer steps and best.pth uses EMA
    last_ckpt = torch.load(run_dir / "checkpoints" / "last.pth", map_location="cpu", weights_only=False)
    best_ckpt = torch.load(run_dir / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    raw_sd = last_ckpt["raw_model_state_dict"]
    ema_sd = last_ckpt["ema_state_dict"]
    max_diff = max(
        float((raw_sd[k].float() - ema_sd[k].float()).abs().max().item())
        for k in raw_sd
        if k.endswith(".weight") and raw_sd[k].is_floating_point()
    )
    assert max_diff > 0.0, "EMA weights must differ from raw weights after optimizer steps"
    for k in best_ckpt["model_state_dict"]:
        assert torch.equal(best_ckpt["model_state_dict"][k], best_ckpt["ema_state_dict"][k])

    # 2. Resume to epoch 2
    r2 = diff_mod["train_diffusion_single_seed"](
        cfg=cfg,
        seed=42,
        out_dir=run_dir,
        manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
        splits_path=REAL_PACK_DIR / "meta" / "splits.json",
        preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        pack_dir=REAL_PACK_DIR,
        device_str="cpu",
        resume=True,
        epochs_override=2,
        max_train_tiles=2,
        max_val_tiles=2,
        quick_test=True,
    )
    assert r2["epochs_completed"] == 2
    assert r2["stop_reason"] == "completed"

    log_df = pd.read_csv(run_dir / "train_log.csv", keep_default_na=False)
    assert list(log_df["epoch"]) == [1, 2]
    assert "stop_reason" in log_df.columns
    assert log_df.iloc[-1]["stop_reason"] == "completed"
    assert (log_df["val_sampled"] == 1).all()
    assert r2["best_epoch"] in (1, 2)

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["epochs_completed"] == 2
    assert meta["training_status"] == "completed training, 2 epochs"
    assert meta["stop_reason"] == "completed"
    assert meta["config"]["selection_metric"] == "val_comp_ssim_cloud_then_sam_cloud"

    # 3. Verify import_colab_run.py accepts SARConditionedDiffusion and verifies hashes
    rec = import_mod["verify_and_import_colab_run"](
        run_dir,
        dest_root=tmp_path / "imported_diff",
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        splits_path=resolve_path("data/splits.json"),
        pack_manifest_path=REAL_PACK_DIR / "pack_manifest.json",
    )
    assert rec["architecture"] == "SARConditionedDiffusion"
    assert rec["stop_reason"] == "completed"
    assert rec["quick_test"] is True and rec["reportable"] is False


def test_stop_reason_and_run_meta_across_all_three_trainers(tmp_path: Path):
    """train_log.csv must include stop_reason (time_cap / completed) across unet, cgan, and diffusion."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    unet_mod = runpy.run_path(str(TRAIN_UNET_SCRIPT))
    cgan_mod = runpy.run_path(str(TRAIN_CGAN_SCRIPT))
    diff_mod = runpy.run_path(str(TRAIN_DIFF_SCRIPT))

    u_cfg = yaml.safe_load(resolve_path("configs/unet_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    u_cfg["model"]["base_channels"] = 8
    u_cfg["model"]["depth"] = 2
    u_cfg["training"]["crop_size"] = 64
    u_cfg["training"]["batch_size"] = 2

    c_cfg = yaml.safe_load(resolve_path("configs/cgan_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    c_cfg["model"]["base_channels"] = 8
    c_cfg["model"]["depth"] = 2
    c_cfg["model"]["ndf"] = 8
    c_cfg["training"]["crop_size"] = 64
    c_cfg["training"]["batch_size"] = 2

    d_cfg = _tiny_diffusion_cfg("configs/diffusion_opt_mask.yaml")

    runs = [
        ("unet_tcap", unet_mod["train_single_seed"], u_cfg),
        ("cgan_tcap", cgan_mod["train_cgan_single_seed"], c_cfg),
        ("diff_tcap", diff_mod["train_diffusion_single_seed"], d_cfg),
    ]
    for name, fn, cfg in runs:
        rd = tmp_path / name
        res = fn(
            cfg=cfg,
            seed=42,
            out_dir=rd,
            manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
            splits_path=REAL_PACK_DIR / "meta" / "splits.json",
            preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
            pack_dir=REAL_PACK_DIR,
            device_str="cpu",
            epochs_override=3,
            max_minutes=0.00001,  # triggers time_cap cleanly after epoch 1
            max_train_tiles=2,
            max_val_tiles=2,
        )
        assert res["stopped_by_time_cap"] is True
        assert res["stop_reason"] == "time_cap"
        assert res["epochs_completed"] == 1

        df = pd.read_csv(rd / "train_log.csv", keep_default_na=False)
        assert "stop_reason" in df.columns
        assert df.iloc[-1]["stop_reason"] == "time_cap"

        rm = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
        assert rm["stop_reason"] == "time_cap"
        assert rm["epochs_completed"] == 1
        assert rm["training_status"] == "time-capped training, 1 epochs"


def test_matrix_and_preflight_wire_diffusion_configs(tmp_path: Path):
    """cloud_train_matrix.py defaults to 3x3 + 1-seed diffusion (3 seeds optional); preflight checks diffusion YAML."""
    mat_mod = runpy.run_path(str(CLOUD_MATRIX_SCRIPT))
    assert "diffusion_sar_opt_mask" in mat_mod["MODEL_REGISTRY"]
    assert "diffusion_opt_mask" in mat_mod["MODEL_REGISTRY"]

    # Default CLI matrix: 9 core + 1 diffusion_sar_opt_mask seed42 = 10 jobs
    s_default = mat_mod["orchestrate_cloud_matrix"](
        repo_root=REPO_ROOT,
        models=mat_mod["DEFAULT_MODELS"],
        seeds=mat_mod["DEFAULT_SEEDS"],
        pack_dir=REAL_PACK_DIR,
        out_root=tmp_path / "m_default",
        device="cpu",
        dry_run=True,
        include_diffusion=True,
        diffusion_seeds=[42],
    )
    assert len(s_default["jobs"]) == 10
    assert "diffusion_sar_opt_mask_seed42" in s_default["jobs"]
    assert any(str(t).endswith("train_diffusion.py") for t in s_default["jobs"]["diffusion_sar_opt_mask_seed42"]["command"])

    # 3-seed diffusion option: 9 core + 3 diffusion = 12 jobs
    s_all3 = mat_mod["orchestrate_cloud_matrix"](
        repo_root=REPO_ROOT,
        models=mat_mod["DEFAULT_MODELS"],
        seeds=mat_mod["DEFAULT_SEEDS"],
        pack_dir=REAL_PACK_DIR,
        out_root=tmp_path / "m_all3",
        device="cpu",
        dry_run=True,
        include_diffusion=True,
        diffusion_seeds=[42, 137, 2026],
    )
    assert len(s_all3["jobs"]) == 12
    for s in (42, 137, 2026):
        assert f"diffusion_sar_opt_mask_seed{s}" in s_all3["jobs"]

    # Preflight checks diffusion configs and hashes
    pf_mod = runpy.run_path(str(PREFLIGHT_SCRIPT))
    rep = pf_mod["run_preflight"](repo_root=REPO_ROOT, auto_rebuild=True, check_diffusion_configs=True)
    assert rep["ok"] is True
    assert "configs/diffusion_sar_opt_mask.yaml" in rep["diffusion_config_hashes"]
    assert "configs/diffusion_opt_mask.yaml" in rep["diffusion_config_hashes"]
