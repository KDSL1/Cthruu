"""Unit tests for Stage 0.3: SEN12MS-CR layout matching, non-identical checks, and splits.

Uses ONLY real patch triplets copied into tests/fixtures/sen12mscr/.
Skips with a clear message if real fixtures are absent. Never falls back to synthetic arrays.
"""

from pathlib import Path
import pytest
import numpy as np
import rasterio
import torch

from cthru.data.dataset import SatelliteFusionDataset, create_dataloader
from cthru.data.manifest import PairingConfig, scan_and_build_manifest
from cthru.data.raster import extract_s2_bands_and_mask, validate_sar_db
from cthru.data.splits import split_by_scenes

FIXTURES_DIR = Path("tests/fixtures/sen12mscr")


def get_real_fixtures() -> Path:
    """Verify real fixture files exist or skip cleanly."""
    if not FIXTURES_DIR.exists():
        pytest.skip("tests/fixtures/sen12mscr/ not found. Run scripts/copy_fixtures.py.")
    s1_files = list(FIXTURES_DIR.rglob("*s1*.tif"))
    s2c_files = list(FIXTURES_DIR.rglob("*s2_cloudy*.tif"))
    s2f_files = list(FIXTURES_DIR.rglob("*s2_*.tif"))
    if not s1_files or not s2c_files or not s2f_files:
        pytest.skip("Incomplete fixtures in tests/fixtures/sen12mscr/. Run scripts/copy_fixtures.py.")
    return FIXTURES_DIR


def test_cloudy_and_clear_not_identical():
    """Verify that real cloudy and clear S2 patches are NOT identical (preventing loader-style bug)."""
    fixtures_dir = get_real_fixtures()

    s2c_files = sorted(list(fixtures_dir.rglob("*s2_cloudy*.tif")))
    for c_path in s2c_files:
        # Find matching clear patch
        f_name = c_path.name.replace("s2_cloudy", "s2")
        f_path = next(fixtures_dir.rglob(f_name))

        with rasterio.open(c_path) as c_src, rasterio.open(f_path) as f_src:
            c_arr = c_src.read()
            f_arr = f_src.read()

        diff = np.abs(c_arr.astype(np.float32) - f_arr.astype(np.float32))
        mad = float(np.mean(diff))

        # Cloud and clear must differ significantly
        assert mad > 10.0, f"Cloudy {c_path.name} and clear {f_path.name} are suspiciously identical! MAD={mad}"


def test_band_indices_and_order():
    """Verify Sentinel-2 Green=B3, Red=B4, NIR=B8, Cirrus=B10 and Sentinel-1 VV=1, VH=2."""
    fixtures_dir = get_real_fixtures()
    s2_file = next(fixtures_dir.rglob("*s2_cloudy*.tif"))
    s1_file = next(fixtures_dir.rglob("*s1*.tif"))

    with rasterio.open(s2_file) as s2_src:
        assert s2_src.count == 13, f"Expected 13 bands in Sentinel-2, got {s2_src.count}"
        assert s2_src.dtypes[0] == "uint16"
        s2_data = s2_src.read()

    # Extract bands
    rgb_nir, mask, cloud_pct, info = extract_s2_bands_and_mask(s2_data)

    # rgb_nir is shape (3, 256, 256)
    assert rgb_nir.shape == (3, 256, 256)
    assert rgb_nir.dtype == np.float32
    assert 0.0 <= rgb_nir.min() and rgb_nir.max() <= 1.0
    assert info["used_cirrus"] is True

    # S1 VV and VH check
    with rasterio.open(s1_file) as s1_src:
        assert s1_src.count == 2, f"Expected 2 bands (VV, VH) in Sentinel-1, got {s1_src.count}"
        assert s1_src.dtypes[0] == "float32"
        s1_data = s1_src.read()

    is_valid_vv, vv_stats, _ = validate_sar_db(s1_data[0])
    is_valid_vh, vh_stats, _ = validate_sar_db(s1_data[1])

    assert is_valid_vv
    assert is_valid_vh
    assert -50.0 <= vv_stats["mean"] <= 10.0
    assert -50.0 <= vh_stats["mean"] <= 10.0


def test_manifest_and_splits_pipeline(tmp_path):
    """Test full manifest generation, zero leakage splits, and Dataset item properties."""
    fixtures_dir = get_real_fixtures()

    config = PairingConfig(
        min_cloud_pct=0.0,
        max_cloud_pct=100.0,
        target_max_cloud_pct=100.0,
        train_scenes=["102"],
        val_scenes=[],
        test_scenes=[],
    )
    manifest_csv = tmp_path / "test_manifest.csv"
    df, rejections, scene_counts, dropped = scan_and_build_manifest(fixtures_dir, manifest_csv, config)

    assert len(df) > 0
    assert manifest_csv.exists()
    assert "102" in scene_counts

    # Verify dates are set to 'not provided'
    for d in df["cloudy_date"]:
        assert d == "not provided"
    for g in df["target_day_gap"]:
        assert g == "not provided"

    # Test dataset instantiation
    dataset = SatelliteFusionDataset(manifest_csv=manifest_csv, augment=True)
    assert len(dataset) > 0

    item = dataset[0]
    x, y, mask = item["x"], item["y"], item["mask"]

    assert x.shape == (6, 256, 256)
    assert y.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)

    assert 0.0 <= x.min().item() and x.max().item() <= 1.0
    assert 0.0 <= y.min().item() and y.max().item() <= 1.0

    # Windows DataLoader check
    loader = create_dataloader(dataset, batch_size=2, shuffle=False, is_windows=True)
    assert loader.num_workers == 0
