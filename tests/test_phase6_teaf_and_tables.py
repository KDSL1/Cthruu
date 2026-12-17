"""Tests for Part D: TEAF evidence-preserving fusion, MC Dropout uncertainty, and report tables.

All test fixtures are clearly labelled synthetic/tiny-CPU fixtures and NEVER reported as results.
"""

from __future__ import annotations

import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
import torch
import yaml

from cthru.data.preprocess import DEFAULT_PREPROCESS_CONFIG_PATH, load_preprocess_config
from cthru.models.unet import SARConditionedUNet
from cthru.paths import resolve_path
from cthru.teaf.fusion import (
    PROVENANCE_ESTIMATED,
    PROVENANCE_INSUFFICIENT,
    PROVENANCE_OBSERVED,
    fuse_evidence_preserving,
    has_active_dropout,
    mc_dropout_predict,
    write_fused_geotiff,
)

REAL_PACK_DIR = resolve_path("data/processed/colab_pack")
EVAL_UNC_SCRIPT = resolve_path("scripts/eval_uncertainty.py")
REPORT_TABLES_SCRIPT = resolve_path("scripts/make_report_tables.py")


def test_fusion_clear_pixels_byte_identical_and_provenance_geotiff(tmp_path):
    """Clear pixels MUST be byte-identical; insufficient-evidence pixels left unfilled; GeoTIFF preserves CRS/transform."""
    rng = np.random.default_rng(123)
    cloudy = rng.uniform(0.05, 0.85, size=(3, 16, 16)).astype(np.float32)
    est = rng.uniform(0.10, 0.90, size=(3, 16, 16)).astype(np.float32)

    cloud_mask = np.zeros((16, 16), dtype=np.float32)
    cloud_mask[4:12, 4:12] = 1.0  # 64 cloudy pixels, 192 clear pixels

    unc = np.full((16, 16), 0.01, dtype=np.float32)
    unc[4:8, 4:8] = 0.25  # 16 high-uncertainty cloudy pixels -> insufficient evidence

    res = fuse_evidence_preserving(
        cloudy, est, cloud_mask, uncertainty_map=unc, insufficient_threshold=0.10
    )
    fused = res["fused"]
    prov = res["provenance"]

    clear_bool = cloud_mask <= 0.5
    est_bool = (cloud_mask > 0.5) & (unc <= 0.10)
    ins_bool = (cloud_mask > 0.5) & (unc > 0.10)

    # 1. Clear pixels are BYTE-IDENTICAL
    assert fused[:, clear_bool].dtype == cloudy.dtype
    assert fused[:, clear_bool].tobytes() == cloudy[:, clear_bool].tobytes()

    # 2. Estimated pixels come ONLY from model inside sufficient-evidence cloud mask
    assert np.array_equal(fused[:, est_bool], est[:, est_bool])

    # 3. High-uncertainty cloudy pixels left unfilled (NaN)
    assert np.isnan(fused[:, ins_bool]).all()

    # 4. Provenance codes exact
    assert np.all(prov[clear_bool] == PROVENANCE_OBSERVED)
    assert np.all(prov[est_bool] == PROVENANCE_ESTIMATED)
    assert np.all(prov[ins_bool] == PROVENANCE_INSUFFICIENT)
    assert res["counts"]["observed"] == 192
    assert res["counts"]["estimated"] == 48
    assert res["counts"]["insufficient"] == 16

    # 5. GeoTIFF preserves CRS, transform, provenance band, and byte-identical clear pixels
    crs = CRS.from_epsg(32643)
    tf = from_origin(500000.0, 2000000.0, 10.0, 10.0)
    tif_p = tmp_path / "fused_test.tif"
    write_fused_geotiff(tif_p, fused, prov, crs=crs, transform=tf, uncertainty_map=unc)

    with rasterio.open(tif_p) as src:
        assert src.crs == crs
        assert src.transform == tf
        assert src.count == 5
        assert src.descriptions == ("B3_Green", "B4_Red", "B8_NIR", "provenance", "mc_dropout_uncertainty")
        read_opt = src.read([1, 2, 3])
        read_prov = src.read(4)
        assert read_opt[:, clear_bool].tobytes() == cloudy[:, clear_bool].tobytes()
        assert np.array_equal(read_prov.astype(np.uint8), prov)
        tags = src.tags()
        assert "0=observed,1=estimated,2=insufficient_evidence" in tags["PROVENANCE_LEGEND"]


def test_mc_dropout_available_vs_unavailable_and_val_calibration(tmp_path, capsys):
    """Models without active dropout report 'uncertainty unavailable'; dropout>0 calibrates on VAL only."""
    # 1. No-dropout model -> uncertainty unavailable
    m_nodrop = SARConditionedUNet(in_channels=6, out_channels=3, base_channels=8, depth=2, dropout=0.0)
    assert has_active_dropout(m_nodrop) is False
    x_dummy = torch.rand(6, 32, 32)
    r_no = mc_dropout_predict(m_nodrop, x_dummy, n_passes=4, seed=42)
    assert r_no["available"] is False
    assert r_no["status"] == "uncertainty unavailable"
    assert r_no["uncertainty_map"] is None

    # 2. Active-dropout model -> available=True with real std across passes
    m_drop = SARConditionedUNet(in_channels=6, out_channels=3, base_channels=8, depth=2, dropout=0.3)
    assert has_active_dropout(m_drop) is True
    r_yes = mc_dropout_predict(m_drop, x_dummy, n_passes=5, seed=42)
    assert r_yes["available"] is True
    assert r_yes["uncertainty_map"].shape == (32, 32)
    assert float(r_yes["uncertainty_map"].max()) > 0.0

    # 3. eval_uncertainty.py end-to-end on real pack tiles (2 val tiles)
    if not (REAL_PACK_DIR / "pack_manifest.json").exists():
        pytest.skip("Real data/processed/colab_pack not present")

    pre_cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    unc_mod = runpy.run_path(str(EVAL_UNC_SCRIPT))

    # 3a. No-dropout checkpoint -> writes "uncertainty unavailable" and no fake plot
    ckpt_nodrop = tmp_path / "nodrop" / "checkpoints" / "best.pth"
    ckpt_nodrop.parent.mkdir(parents=True)
    torch.save(
        {
            "run_id": "fixture_nodrop_seed42",
            "architecture": "SARConditionedUNet",
            "use_sar": True,
            "in_channels": 6,
            "out_channels": 3,
            "base_channels": 8,
            "depth": 2,
            "dropout": 0.0,
            "preprocess_config_sha256": pre_cfg.config_sha256,
            "model_state_dict": m_nodrop.state_dict(),
        },
        ckpt_nodrop,
    )
    out_nodrop = unc_mod["evaluate_uncertainty"](
        ckpt_nodrop,
        split_name="val",
        pack_dir=REAL_PACK_DIR,
        out_dir=tmp_path / "unc_out_nodrop",
        max_tiles=2,
    )
    assert out_nodrop["available"] is False
    assert out_nodrop["status"] == "uncertainty unavailable"
    assert "uncertainty unavailable" in capsys.readouterr().out

    # 3b. Active-dropout checkpoint -> calibrates threshold on VAL only, saves config & plot
    ckpt_drop = tmp_path / "drop" / "checkpoints" / "best.pth"
    ckpt_drop.parent.mkdir(parents=True)
    torch.save(
        {
            "run_id": "fixture_drop_seed42",
            "architecture": "SARConditionedUNet",
            "use_sar": True,
            "in_channels": 6,
            "out_channels": 3,
            "base_channels": 8,
            "depth": 2,
            "dropout": 0.3,
            "preprocess_config_sha256": pre_cfg.config_sha256,
            "model_state_dict": m_drop.state_dict(),
        },
        ckpt_drop,
    )
    tmp_ucfg = tmp_path / "uncertainty.yaml"
    out_drop = unc_mod["evaluate_uncertainty"](
        ckpt_drop,
        split_name="val",
        uncertainty_config_path=tmp_ucfg,
        n_passes=3,
        save_config=True,
        pack_dir=REAL_PACK_DIR,
        out_dir=tmp_path / "unc_out_drop",
        max_tiles=2,
    )
    assert out_drop["available"] is True
    assert Path(out_drop["plot_png"]).exists()
    assert tmp_ucfg.exists()
    saved_u = yaml.safe_load(tmp_ucfg.read_text(encoding="utf-8"))
    assert saved_u["calibration"]["calibrated"] is True
    assert saved_u["calibration"]["calibrated_on_split"] == "val"
    assert saved_u["calibration"]["insufficient_evidence_threshold"] is not None

    # Refuses test split without --final-test and refuses --save-config on test
    with pytest.raises(PermissionError):
        unc_mod["evaluate_uncertainty"](ckpt_drop, split_name="test", final_test=False)
    with pytest.raises(PermissionError):
        unc_mod["evaluate_uncertainty"](ckpt_drop, split_name="test", final_test=True, save_config=True)


def test_make_report_tables_marks_missing_not_completed_and_excludes_quicktest(tmp_path):
    """make_report_tables.py must print NOT COMPLETED for missing runs, exclude quicktest, and label time-capped runs."""
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    # Copy real baselines.csv if present, else write minimal fixture row
    real_base = resolve_path("results/baselines.csv")
    if real_base.exists():
        (res_dir / "baselines.csv").write_text(real_base.read_text(encoding="utf-8"), encoding="utf-8")

    # Add a quicktest U-Net CSV that MUST be ignored
    pd.DataFrame([{
        "run_id": "unet_opt_mask_seed42_quicktest",
        "architecture": "SARConditionedUNet",
        "reportable": False,
        "stopped_by_time_cap": False,
        "epochs_completed": 2,
        "training_status": "completed training, 2 epochs",
        "split": "val",
        "cloud_bin": "all",
        "n_tiles": 294,
        "model_mode": "composited",
        "psnr_cloud_mean": 99.99,
        "psnr_cloud_ci95_low": 99.0,
        "psnr_cloud_ci95_high": 100.0,
    }]).to_csv(res_dir / "unet_unet_opt_mask_seed42_quicktest.csv", index=False)

    # Add a reportable time-capped U-Net+SAR CSV
    pd.DataFrame([{
        "run_id": "unet_sar_opt_mask_seed42",
        "architecture": "SARConditionedUNet",
        "reportable": True,
        "stopped_by_time_cap": True,
        "epochs_completed": 12,
        "training_status": "time-capped training, 12 epochs",
        "split": "val",
        "cloud_bin": "all",
        "n_tiles": 294,
        "model_mode": "composited",
        "psnr_cloud_mean": 28.5,
        "psnr_cloud_ci95_low": 28.1,
        "psnr_cloud_ci95_high": 28.9,
        "ssim_cloud_mean": 0.82,
        "ssim_cloud_ci95_low": 0.80,
        "ssim_cloud_ci95_high": 0.84,
        "mae_cloud_mean": 0.03,
        "mae_cloud_ci95_low": 0.02,
        "mae_cloud_ci95_high": 0.04,
        "rmse_cloud_mean": 0.04,
        "rmse_cloud_ci95_low": 0.03,
        "rmse_cloud_ci95_high": 0.05,
        "sam_cloud_mean": 0.15,
        "sam_cloud_ci95_low": 0.14,
        "sam_cloud_ci95_high": 0.16,
        "skill_cloud": 0.20,
        "skill_cloud_ci95_low": 0.18,
        "skill_cloud_ci95_high": 0.22,
        "psnr_full_mean": 29.0,
        "psnr_full_ci95_low": 28.7,
        "psnr_full_ci95_high": 29.3,
        "ssim_full_mean": 0.85,
        "ssim_full_ci95_low": 0.84,
        "ssim_full_ci95_high": 0.86,
    }]).to_csv(res_dir / "unet_unet_sar_opt_mask_seed42.csv", index=False)

    mod = runpy.run_path(str(REPORT_TABLES_SCRIPT))
    out = mod["build_report_tables"](results_dir=res_dir, split="val")
    rows_by_exp = {r["experiment"]: r for r in out["rows"]}

    # Quicktest excluded -> unet_opt_mask MUST be NOT COMPLETED
    assert rows_by_exp["unet_opt_mask"]["status"] == "NOT COMPLETED"
    assert rows_by_exp["unet_opt_mask"]["psnr_cloud"] == "NOT COMPLETED"

    # Missing cGAN and uncertainty -> NOT COMPLETED
    assert rows_by_exp["cgan_sar_opt_mask"]["status"] == "NOT COMPLETED"
    assert rows_by_exp["teaf_fusion_uncertainty"]["status"] == "NOT COMPLETED"

    # Time-capped U-Net+SAR included with explicit time-capped label (never "converged")
    sar_row = rows_by_exp["unet_sar_opt_mask"]
    assert sar_row["status"] == "COMPLETED"
    assert sar_row["training_status"] == "time-capped training, 12 epochs"
    assert "converged" not in sar_row["training_status"].lower()
