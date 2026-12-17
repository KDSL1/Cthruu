"""Phase 3 unit tests: preprocessing v2.0, run_meta.py, and hand-computed metric checks.

NOTE: Tiny numeric arrays in metric tests are strictly labelled UNIT-TEST FIXTURES
for mathematical verification of formulas (never reported as satellite results).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch

from cthru.data.dataset import SatelliteFusionDataset
from cthru.data.preprocess import (
    DEFAULT_PREPROCESS_CONFIG_PATH,
    PreprocessConfig,
    load_preprocess_config,
    normalize_sar_vv_vh,
    scale_s2_optical,
)
from cthru.data.raster import extract_s2_bands_and_mask
from cthru.models.inference import predict_tile, read_checkpoint_metadata
from cthru.paths import resolve_path
from cthru.utils.metrics import (
    DATA_RANGE,
    bootstrap_ci,
    calculate_mae,
    calculate_mse,
    calculate_psnr,
    calculate_rmse,
    calculate_sam,
    calculate_ssim,
    compute_all_metrics_safe,
)
from cthru.utils.run_meta import build_run_metadata, write_run_metadata

RAW_SEN12MSCR = resolve_path("data/raw/sen12mscr")
FIXTURE_MANIFEST = resolve_path("tests/fixtures/sen12mscr/fixture_manifest.csv")


# ---------------------------------------------------------------------------
# A. Preprocessing Config, Per-Channel SAR Clipping & S2 Scaling Tests
# ---------------------------------------------------------------------------


def test_preprocess_yaml_values_and_old_sar_behavior_unreachable():
    """Verify configs/preprocess.yaml bounds and confirm legacy single-bound SAR params are removed."""
    cfg = load_preprocess_config(DEFAULT_PREPROCESS_CONFIG_PATH)
    assert cfg.preprocess_version == "2.0"
    assert cfg.sar_vv_db_min == -25.0
    assert cfg.sar_vv_db_max == 0.0
    assert cfg.sar_vh_db_min == -32.5
    assert cfg.sar_vh_db_max == 0.0
    assert cfg.s2_scale_factor == 10000.0
    assert cfg.optical_bands == ("B3_Green", "B4_Red", "B8_NIR")
    assert len(cfg.config_sha256) == 64

    # Old single-bound sar_db_min/sar_db_max parameters must NOT exist on Dataset or predict_tile
    ds_params = inspect.signature(SatelliteFusionDataset.__init__).parameters
    assert "sar_db_min" not in ds_params
    assert "sar_db_max" not in ds_params

    inf_params = inspect.signature(predict_tile).parameters
    assert "sar_db_min" not in inf_params
    assert "sar_db_max" not in inf_params

    # Passing old keyword argument raises TypeError (old behavior unreachable)
    with pytest.raises(TypeError):
        SatelliteFusionDataset(manifest_csv=FIXTURE_MANIFEST, sar_db_min=-25.0)  # type: ignore[call-arg]

    # Verify VH=-28.0 dB is NOT clipped to 0.0 (under old -25 dB it would be 0.0; under -32.5 dB it is 4.5/32.5)
    test_sar = np.array([[[ -28.0 ]], [[ -28.0 ]]], dtype=np.float32)  # (2, 1, 1)
    norm = normalize_sar_vv_vh(test_sar, cfg)
    assert norm[0, 0, 0] == pytest.approx(0.0, abs=1e-6)  # VV clipped at -25.0 dB
    assert norm[1, 0, 0] == pytest.approx((-28.0 - (-32.5)) / 32.5, abs=1e-6)  # VH preserved


def test_real_sample_vh_clipped_fraction_about_017_percent():
    """Verify VH lower-clipped fraction on real SEN12MS-CR sample is ~0.17% (not 6.15%)."""
    if not (RAW_SEN12MSCR / "ROIs2017_winter_s1").exists():
        pytest.skip("Full real SEN12MS-CR dataset not present on disk")

    cfg = load_preprocess_config()
    vh_clipped = 0
    vh_total = 0

    for sc in ("102", "104", "107", "108", "112", "116"):
        sc_s2c = RAW_SEN12MSCR / f"ROIs2017_winter_s2_cloudy/s2_cloudy_{sc}"
        sc_s1 = RAW_SEN12MSCR / f"ROIs2017_winter_s1/s1_{sc}"
        tifs = sorted(sc_s2c.glob("*.tif"))
        step = max(1, len(tifs) // 20)
        for p in tifs[::step][:20]:
            s1_path = sc_s1 / p.name.replace("s2_cloudy_", "s1_")
            with rasterio.open(s1_path) as src:
                arr = src.read()
            norm = normalize_sar_vv_vh(arr, cfg)
            assert np.isfinite(norm).all()
            vh_norm = norm[1]
            vh_clipped += int(np.sum(vh_norm == 0.0))
            vh_total += int(vh_norm.size)

    clipped_pct = (vh_clipped / vh_total) * 100.0
    # Empirical VH < -32.5 dB is ~0.17% (vs ~6.15% under legacy -25.0 dB)
    assert 0.05 <= clipped_pct <= 0.50, f"Unexpected VH lower-clipped percentage: {clipped_pct:.3f}%"


def test_s2_dtype_scaling_and_nan_sanitization():
    """S2 scaling obeys integer dtype / explicit is_scaled flag (no max>5 heuristic) and sanitizes NaN/Inf."""
    # Integer dtype with small DN (<= 5!) must STILL be divided by 10000 (old max>5 heuristic would fail this!)
    tiny_int_dn = np.full((3, 4, 4), 4, dtype=np.uint16)
    scaled_int = scale_s2_optical(tiny_int_dn, scale_factor=10000.0, is_scaled=None)
    assert np.allclose(scaled_int, 4.0 / 10000.0)

    # Floating dtype with values in [0, 1] is NOT divided again when is_scaled=None
    refl_float = np.full((3, 4, 4), 0.25, dtype=np.float32)
    scaled_flt = scale_s2_optical(refl_float, scale_factor=10000.0, is_scaled=None)
    assert np.allclose(scaled_flt, 0.25)

    # Explicit is_scaled=False forces division even on float32 DN array
    dn_float = np.full((3, 4, 4), 2500.0, dtype=np.float32)
    scaled_explicit = scale_s2_optical(dn_float, scale_factor=10000.0, is_scaled=False)
    assert np.allclose(scaled_explicit, 0.25)

    # NaN and +/-Inf sanitization on both SAR and S2
    dirty_s2 = np.array([[[np.nan, np.inf], [-np.inf, 0.5]]] * 3, dtype=np.float32)
    clean_s2 = scale_s2_optical(dirty_s2, is_scaled=True)
    assert np.isfinite(clean_s2).all()
    assert clean_s2[0, 0, 0] == 0.0
    assert clean_s2[0, 0, 1] == 1.0
    assert clean_s2[0, 1, 0] == 0.0
    assert clean_s2[0, 1, 1] == pytest.approx(0.5)

    dirty_sar = np.array([[[np.nan, np.inf], [-np.inf, -12.5]], [[np.nan, 5.0], [-50.0, -16.25]]], dtype=np.float32)
    clean_sar = normalize_sar_vv_vh(dirty_sar)
    assert np.isfinite(clean_sar).all()
    assert clean_sar[0, 0, 0] == 0.0 and clean_sar[0, 0, 1] == 1.0
    assert clean_sar[0, 1, 1] == pytest.approx(0.5, abs=1e-6)
    assert clean_sar[1, 1, 1] == pytest.approx(0.5, abs=1e-6)


def test_legacy_checkpoint_flagged_as_legacy_preprocessing():
    """Existing pre-Phase-3 smoke checkpoint is tagged legacy_preprocessing=True."""
    legacy_ckpt = resolve_path("experiments/smoke2/checkpoints/gen_only.pth")
    if not legacy_ckpt.exists():
        pytest.skip("Legacy smoke2 checkpoint not present")
    meta = read_checkpoint_metadata(legacy_ckpt)
    assert meta["legacy_preprocessing"] is True
    assert meta["preprocess_version"] == "legacy_v1"


# ---------------------------------------------------------------------------
# C. Run Metadata Standard Tests
# ---------------------------------------------------------------------------


def test_run_meta_contains_required_provenance_fields(tmp_path: Path):
    """run_meta.py writes all required provenance hashes and runtime metadata."""
    out = tmp_path / "run_meta.json"
    meta = write_run_metadata(
        out,
        run_prefix="test_unit",
        config={"alpha": 1.0, "model": "ridge"},
    )
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    for key in (
        "run_id",
        "timestamp_utc",
        "git_commit",
        "config",
        "preprocess_config_sha256",
        "splits_sha256",
        "manifest_sha256",
        "python_version",
        "torch_version",
    ):
        assert key in loaded and loaded[key] is not None, f"Missing key {key}"
    assert loaded["config"] == {"alpha": 1.0, "model": "ridge"}
    assert len(loaded["preprocess_config_sha256"]) == 64
    assert loaded == meta


# ---------------------------------------------------------------------------
# D1 & D2. Hand-Computed Metric Verification on Tiny Unit-Test Fixtures
# (TEST FIXTURES ONLY — NEVER REPORTED AS RESULTS)
# ---------------------------------------------------------------------------


def test_hand_computed_mse_mae_rmse_psnr_on_tiny_fixture():
    """Verify exact MAE, MSE, RMSE, and PSNR against hand-calculated values (TEST FIXTURE ONLY)."""
    # 3 channels x 2 x 2 tiny test fixture
    # Errors per pixel:
    #   (0,0): +0.1 across 3 bands | (0,1): -0.3 across 3 bands
    #   (1,0): +0.0 across 3 bands | (1,1): +0.2 across 3 bands
    target = torch.full((3, 2, 2), 0.5, dtype=torch.float32)
    pred = target.clone()
    pred[:, 0, 0] = 0.6   # err = +0.1
    pred[:, 0, 1] = 0.2   # err = -0.3
    pred[:, 1, 0] = 0.5   # err = 0.0
    pred[:, 1, 1] = 0.7   # err = +0.2

    # Full image (4 pixels):
    # MAE  = (0.1 + 0.3 + 0.0 + 0.2) / 4 = 0.15
    # MSE  = (0.01 + 0.09 + 0.0 + 0.04) / 4 = 0.035
    # RMSE = sqrt(0.035)
    # PSNR = 10 * log10(1.0^2 / 0.035)
    expected_mae_full = 0.15
    expected_mse_full = 0.035
    expected_rmse_full = math.sqrt(0.035)
    expected_psnr_full = 10.0 * math.log10((DATA_RANGE ** 2) / 0.035)

    assert calculate_mae(pred, target) == pytest.approx(expected_mae_full, abs=1e-6)
    assert calculate_mse(pred, target) == pytest.approx(expected_mse_full, abs=1e-6)
    assert calculate_rmse(pred, target) == pytest.approx(expected_rmse_full, abs=1e-6)
    assert calculate_psnr(pred, target, data_range=1.0) == pytest.approx(expected_psnr_full, abs=1e-5)

    # Cloud mask covering ONLY top row: (0,0) and (0,1)
    # MAE_cloud = (0.1 + 0.3) / 2 = 0.20
    # MSE_cloud = (0.01 + 0.09) / 2 = 0.05
    # RMSE_cloud = sqrt(0.05)
    # PSNR_cloud = 10 * log10(1.0 / 0.05) = 10 * log10(20)
    cloud_mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]], dtype=torch.float32)
    m = compute_all_metrics_safe(pred, target, cloud_mask=cloud_mask)
    assert m["mae_cloud"] == pytest.approx(0.20, abs=1e-6)
    assert m["mse_cloud"] == pytest.approx(0.05, abs=1e-6)
    assert m["rmse_cloud"] == pytest.approx(math.sqrt(0.05), abs=1e-6)
    assert m["psnr_cloud"] == pytest.approx(10.0 * math.log10(20.0), abs=1e-5)
    assert m["mae_full"] == pytest.approx(expected_mae_full, abs=1e-6)


def test_hand_computed_sam_and_zero_vector_handling():
    """Verify exact 3-band SAM in radians and NaN/inf-free handling of zero vectors (TEST FIXTURE ONLY)."""
    # Pixel (0,0): pred=[1, 0, 0], target=[0, 1, 0] -> orthogonal -> angle = pi/2
    # Pixel (0,1): pred=[1, 1, 0], target=[1, 1, 0] -> identical  -> angle = 0.0
    # Pixel (1,0): pred=[0, 0, 0], target=[0.5, 0.5, 0.5] -> zero vector (must be skipped, no NaN/inf!)
    # Pixel (1,1): pred=[0, 0, 0], target=[0, 0, 0] -> both zero (must be skipped, no NaN/inf!)
    pred = torch.zeros((3, 2, 2), dtype=torch.float32)
    target = torch.zeros((3, 2, 2), dtype=torch.float32)

    pred[:, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
    target[:, 0, 0] = torch.tensor([0.0, 1.0, 0.0])

    pred[:, 0, 1] = torch.tensor([1.0, 1.0, 0.0])
    target[:, 0, 1] = torch.tensor([1.0, 1.0, 0.0])

    target[:, 1, 0] = torch.tensor([0.5, 0.5, 0.5])

    # Average over the 2 non-zero pixel pairs = (pi/2 + 0.0) / 2 = pi/4
    sam_val = calculate_sam(pred, target, empty_value=None)
    assert sam_val is not None and math.isfinite(sam_val)
    assert sam_val == pytest.approx(math.pi / 4.0, abs=1e-6)

    # All-zero tensors -> returns None (not NaN/inf!) when empty_value=None
    zeros = torch.zeros((3, 2, 2), dtype=torch.float32)
    sam_zero = calculate_sam(zeros, zeros, empty_value=None)
    assert sam_zero is None


def test_hand_computed_ssim_and_empty_mask_safe_mode():
    """Verify SSIM exact formula on uniform constant fixture and NaN/inf-free empty mask handling."""
    # Constant images: mu1=0.2, mu2=0.6, sigma1=sigma2=sigma12=0
    # At interior pixel (center of 11x11 or any interior of 15x15 with window_size=3):
    # SSIM = (2*mu1*mu2 + c1) / (mu1^2 + mu2^2 + c1)
    c1 = (0.01 * 1.0) ** 2
    p = torch.full((3, 7, 7), 0.2, dtype=torch.float32)
    t = torch.full((3, 7, 7), 0.6, dtype=torch.float32)
    # Mask to center pixel (3,3) so zero-padding borders do not affect the 3x3 window
    center_mask = torch.zeros((1, 7, 7), dtype=torch.float32)
    center_mask[0, 3, 3] = 1.0

    expected_ssim = (2.0 * 0.2 * 0.6 + c1) / (0.2 ** 2 + 0.6 ** 2 + c1)
    got_ssim = calculate_ssim(p, t, valid_mask=center_mask, data_range=1.0, window_size=3)
    assert got_ssim == pytest.approx(expected_ssim, abs=1e-6)

    # Identical constant images -> SSIM == 1.0
    assert calculate_ssim(p, p, valid_mask=center_mask, data_range=1.0, window_size=3) == pytest.approx(1.0, abs=1e-6)

    # Empty cloud mask + identical images in safe mode -> NO NaN and NO inf anywhere!
    empty_mask = torch.zeros((1, 7, 7), dtype=torch.float32)
    safe_res = compute_all_metrics_safe(p, p, cloud_mask=empty_mask)
    for k, v in safe_res.items():
        if v is not None:
            assert math.isfinite(v), f"Non-finite metric {k}={v} in compute_all_metrics_safe"
    assert safe_res["psnr_cloud"] is None
    assert safe_res["ssim_cloud"] is None
    assert safe_res["mae_cloud"] is None
    assert safe_res["rmse_cloud"] is None
    assert safe_res["sam_cloud"] is None
    assert safe_res["psnr_full"] is None  # MSE == 0 -> None (not inf)


def test_bootstrap_ci_deterministic_and_ignores_none():
    """Verify bootstrap_ci produces deterministic finite bounds and ignores None/NaN."""
    vals = [10.0, 12.0, 14.0, 16.0, None, float("nan")]
    r1 = bootstrap_ci(vals, n_resamples=500, ci=0.95, seed=123)
    r2 = bootstrap_ci(vals, n_resamples=500, ci=0.95, seed=123)
    assert r1 == r2
    assert r1["n_valid"] == 4
    assert r1["mean"] == pytest.approx(13.0)
    assert r1["ci_low"] < r1["mean"] < r1["ci_high"]


def test_baseline_result_files_and_run_meta_consistency():
    """Verify results/baselines.csv, baselines_per_tile.csv, and run_meta.json share run_id and have zero NaN/inf."""
    base_csv = resolve_path("results/baselines.csv")
    tile_csv = resolve_path("results/baselines_per_tile.csv")
    meta_json = resolve_path("results/run_meta.json")
    if not (base_csv.exists() and tile_csv.exists() and meta_json.exists()):
        pytest.skip("Phase 3 baseline outputs not yet generated")

    import pandas as pd

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    df_sum = pd.read_csv(base_csv)
    df_tile = pd.read_csv(tile_csv)

    run_id = meta["run_id"]
    assert set(df_sum["run_id"].unique()) == {run_id}
    assert set(df_tile["run_id"].unique()) == {run_id}
    assert set(df_sum["split"].unique()) == {"val", "test"}
    assert set(df_sum["baseline"].unique()) == {
        "cloudy_input_as_is",
        "train_mean_constant",
        "sar_ridge_regression",
    }
    # 294 val * 3 baselines + 159 test * 3 baselines = 1359 rows
    assert len(df_tile) == (294 + 159) * 3
    assert "cloud_bin" in df_tile.columns
    assert "skill_full" in df_tile.columns and "skill_cloud" in df_tile.columns
    assert "cloud_bin" in df_sum.columns
    assert set(df_sum["cloud_bin"].unique()) == {"all", "10-30", "30-60", "60-95"}
    # 2 splits * 4 bins * 3 baselines = 24 summary rows (6 for cloud_bin == 'all')
    assert len(df_sum) == 24
    assert len(df_sum[df_sum["cloud_bin"] == "all"]) == 6
    # Train-mean baseline skill must be identically 0.0 by definition
    tm_all = df_sum[(df_sum["baseline"] == "train_mean_constant") & (df_sum["cloud_bin"] == "all")]
    assert len(tm_all) == 2
    for _, row in tm_all.iterrows():
        assert float(row["skill_full"]) == pytest.approx(0.0, abs=1e-9)
        assert float(row["skill_cloud"]) == pytest.approx(0.0, abs=1e-9)
    assert "preprocess_config_sha256" in meta and len(meta["preprocess_config_sha256"]) == 64
    assert "fitted_on_train_only" in meta["config"]
    # Ensure no NaN/inf in non-empty summary means or CI bounds (bins with n_tiles > 0)
    non_empty = df_sum[df_sum["n_tiles"] > 0]
    for col in non_empty.columns:
        if col.endswith(("_mean", "_ci95_low", "_ci95_high", "_std")) or col.startswith("skill_"):
            vals = non_empty[col].dropna().astype(float)
            assert np.isfinite(vals).all(), f"Non-finite value in {col}"
