"""Tests for Part A (time-capped training) and Part B (Phase 5 SAR-Conditioned cGAN).

All smoke runs use tiny CPU models on small real-tile subsets in tmp_path and are NEVER reported as results.
"""

from __future__ import annotations

import json
from pathlib import Path
import runpy

import pandas as pd
import pytest
import torch
import yaml

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH
from cthru.paths import resolve_path

REAL_PACK_DIR = resolve_path("data/processed/colab_pack")
TRAIN_UNET_SCRIPT = resolve_path("scripts/train_unet.py")
TRAIN_CGAN_SCRIPT = resolve_path("scripts/train_cgan.py")
IMPORT_SCRIPT = resolve_path("scripts/import_colab_run.py")
EVAL_SCRIPT = resolve_path("scripts/eval_unet.py")
NOTEBOOK_PATH = resolve_path("notebooks/colab_phase4.ipynb")


def test_unet_time_cap_finishes_epoch_saves_best_and_labels_status(tmp_path):
    """--max-minutes stops cleanly after finishing epoch 1, saves best.pth, and records time-capped status."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    train_mod = runpy.run_path(str(TRAIN_UNET_SCRIPT))
    import_mod = runpy.run_path(str(IMPORT_SCRIPT))
    eval_mod = runpy.run_path(str(EVAL_SCRIPT))

    cfg = yaml.safe_load(resolve_path("configs/unet_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    cfg["model"]["base_channels"] = 8
    cfg["model"]["depth"] = 2
    cfg["training"]["crop_size"] = 64
    cfg["training"]["batch_size"] = 2

    run_dir = tmp_path / "unet_sar_opt_mask_seed42"
    res = train_mod["train_single_seed"](
        cfg=cfg,
        seed=42,
        out_dir=run_dir,
        manifest_path=REAL_PACK_DIR / "meta" / "manifest.csv",
        splits_path=REAL_PACK_DIR / "meta" / "splits.json",
        preprocess_config_path=REAL_PACK_DIR / "meta" / "preprocess.yaml",
        pack_dir=REAL_PACK_DIR,
        device_str="cpu",
        epochs_override=5,
        max_train_tiles=2,
        max_val_tiles=2,
        max_minutes=0.00001,  # tiny positive limit -> triggers right after epoch 1 finishes
    )

    assert res["stopped_by_time_cap"] is True
    assert res["epochs_completed"] == 1
    assert res["training_status"] == "time-capped training, 1 epochs"
    assert "converged" not in res["training_status"].lower()
    assert (run_dir / "checkpoints" / "best.pth").exists()

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["stopped_by_time_cap"] is True
    assert meta["epochs_completed"] == 1
    assert meta["training_status"] == "time-capped training, 1 epochs"

    best_ckpt = torch.load(run_dir / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    assert best_ckpt["stopped_by_time_cap"] is True
    assert best_ckpt["epochs_completed"] == 1
    assert best_ckpt["training_status"] == "time-capped training, 1 epochs"

    # Import & eval carry forward "time-capped training, 1 epochs"
    rec = import_mod["verify_and_import_colab_run"](
        run_dir,
        dest_root=tmp_path / "imported",
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        splits_path=resolve_path("data/splits.json"),
        pack_manifest_path=REAL_PACK_DIR / "pack_manifest.json",
    )
    assert rec["stopped_by_time_cap"] is True
    assert rec["epochs_completed"] == 1
    assert rec["training_status"] == "time-capped training, 1 epochs"

    ev = eval_mod["evaluate_unet_checkpoint"](
        checkpoint_path=Path(rec["imported_dir"]) / "checkpoints" / "best.pth",
        split_name="val",
        final_test=False,
        pack_dir=REAL_PACK_DIR,
        out_dir=tmp_path / "eval_out",
        baselines_per_tile_csv=resolve_path("results/baselines_per_tile.csv"),
        max_tiles=2,
        bootstrap_resamples=50,
    )
    assert ev["stopped_by_time_cap"] is True
    assert ev["training_status"] == "time-capped training, 1 epochs"
    sdf = pd.read_csv(ev["summary_csv"])
    assert (sdf["training_status"] == "time-capped training, 1 epochs").all()
    assert not sdf["ci_note"].str.lower().str.contains("converged").any()


def test_cgan_smoke_resume_import_hash_guard_and_eval(tmp_path):
    """1-step CPU cGAN smoke, resume to epoch 2, generator-only best.pth, hash-mismatch refusal, and val eval."""
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    cgan_mod = runpy.run_path(str(TRAIN_CGAN_SCRIPT))
    import_mod = runpy.run_path(str(IMPORT_SCRIPT))
    eval_mod = runpy.run_path(str(EVAL_SCRIPT))

    cfg = yaml.safe_load(resolve_path("configs/cgan_sar_opt_mask.yaml").read_text(encoding="utf-8"))
    assert cfg["model"]["architecture"] == "SARConditionedCGAN"
    assert float(cfg["loss"]["adv_weight"]) > 0.0

    cfg["model"]["base_channels"] = 8
    cfg["model"]["depth"] = 2
    cfg["model"]["ndf"] = 8
    cfg["training"]["crop_size"] = 64
    cfg["training"]["batch_size"] = 2

    run_dir = tmp_path / "cgan_sar_opt_mask_seed42"

    # 1. Epoch 1 smoke
    r1 = cgan_mod["train_cgan_single_seed"](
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
    assert r1["epochs_completed"] == 1
    assert (run_dir / "checkpoints" / "best.pth").exists()
    assert (run_dir / "checkpoints" / "last.pth").exists()

    best_ckpt = torch.load(run_dir / "checkpoints" / "best.pth", map_location="cpu", weights_only=False)
    assert best_ckpt["architecture"] == "SARConditionedCGAN"
    assert "model_state_dict" in best_ckpt
    assert "discriminator_state_dict" not in best_ckpt  # best.pth stores generator ONLY

    last_ckpt = torch.load(run_dir / "checkpoints" / "last.pth", map_location="cpu", weights_only=False)
    assert "discriminator_state_dict" in last_ckpt
    assert "optimizer_g_state_dict" in last_ckpt
    assert "optimizer_d_state_dict" in last_ckpt

    # 2. Resume to epoch 2
    r2 = cgan_mod["train_cgan_single_seed"](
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
    )
    assert r2["epochs_completed"] == 2
    log_df = pd.read_csv(run_dir / "train_log.csv")
    assert list(log_df["epoch"]) == [1, 2]
    assert "train_d_loss" in log_df.columns and "train_g_loss" in log_df.columns

    # 3. Hash mismatch import refusal
    bad_dir = tmp_path / "cgan_bad_hash"
    import shutil
    shutil.copytree(run_dir, bad_dir)
    rm_p = bad_dir / "run_meta.json"
    rm_obj = json.loads(rm_p.read_text(encoding="utf-8"))
    rm_obj["preprocess_config_sha256"] = "deadbeef" * 8
    rm_p.write_text(json.dumps(rm_obj, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="preprocess_config_sha256 mismatch"):
        import_mod["verify_and_import_colab_run"](
            bad_dir,
            dest_root=tmp_path / "imported_bad",
            preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
            splits_path=resolve_path("data/splits.json"),
            pack_manifest_path=REAL_PACK_DIR / "pack_manifest.json",
        )

    # 4. Valid import & generator-only evaluation via eval_unet.py
    rec = import_mod["verify_and_import_colab_run"](
        run_dir,
        dest_root=tmp_path / "imported_ok",
        preprocess_config_path=resolve_path(DEFAULT_PREPROCESS_CONFIG_PATH),
        splits_path=resolve_path("data/splits.json"),
        pack_manifest_path=REAL_PACK_DIR / "pack_manifest.json",
    )
    assert rec["architecture"] == "SARConditionedCGAN"

    # Refuses test split without --final-test
    with pytest.raises(PermissionError, match="final-test"):
        eval_mod["evaluate_unet_checkpoint"](
            checkpoint_path=Path(rec["imported_dir"]) / "checkpoints" / "best.pth",
            split_name="test",
            final_test=False,
            pack_dir=REAL_PACK_DIR,
            out_dir=tmp_path / "eval_cgan",
        )

    # Val evaluation works seamlessly with generator-only best.pth
    ev = eval_mod["evaluate_unet_checkpoint"](
        checkpoint_path=Path(rec["imported_dir"]) / "checkpoints" / "best.pth",
        split_name="val",
        final_test=False,
        pack_dir=REAL_PACK_DIR,
        out_dir=tmp_path / "eval_cgan",
        baselines_per_tile_csv=resolve_path("results/baselines_per_tile.csv"),
        max_tiles=2,
        bootstrap_resamples=50,
    )
    assert ev["architecture"] == "SARConditionedCGAN"
    assert Path(ev["summary_csv"]).name.startswith("cgan_")
    assert Path(ev["summary_csv"]).exists()


def test_notebook_has_max_minutes_and_cgan_option():
    """Verify notebooks/colab_phase4.ipynb exposes MAX_MINUTES=40 and cgan option."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "MAX_MINUTES = 40" in all_code
    assert "--max-minutes" in all_code
    assert "cgan_sar_opt_mask.yaml" in all_code
    assert "scripts/train_cgan.py" in all_code
