"""Unit tests for Stage 0.2: SEN12MS-CR intake, Dataset, splits, and mask extraction.

Uses ONLY real patch triplets copied into tests/fixtures/sen12mscr/.
Skips with a clear message if real fixtures are absent. Never falls back to synthetic arrays.
"""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import torch

from cthru.data.dataset import SatelliteFusionDataset, create_dataloader
from cthru.data.manifest import PairingConfig, scan_and_build_manifest
from cthru.data.raster import extract_s2_bands_and_mask, validate_sar_db
from cthru.data.splits import split_by_region

SEN12MSCR_FIXTURES_DIR = Path("tests/fixtures/sen12mscr")


def get_real_sen12mscr_fixtures() -> Path:
    """Return SEN12MS-CR fixture directory or skip cleanly."""
    if not SEN12MSCR_FIXTURES_DIR.exists():
        pytest.skip(
            "tests/fixtures/sen12mscr/ not found. "
            "Please copy 3-5 real SEN12MS-CR patch triplets into tests/fixtures/sen12mscr/ to run this test."
        )
    tifs = list(SEN12MSCR_FIXTURES_DIR.rglob("*.tif*"))
    if len(tifs) < 3:
        pytest.skip(
            f"Fewer than 3 GeoTIFF files found in {SEN12MSCR_FIXTURES_DIR}. "
            "Please copy real patch triplets (S1, S2 cloudy, S2 cloudfree) into tests/fixtures/sen12mscr/."
        )
    return SEN12MSCR_FIXTURES_DIR


def test_sen12mscr_manifest_and_splits(tmp_path):
    """Test manifest builder and region-based train/val/test splitting on real SEN12MS-CR crops."""
    fixtures_dir = get_real_sen12mscr_fixtures()

    config = PairingConfig(
        min_cloud_pct=0.0,  # Allow test crops of any cloud %
        max_cloud_pct=100.0,
        target_max_cloud_pct=100.0,
    )
    manifest_csv = tmp_path / "test_manifest.csv"
    df, rejections, _, _ = scan_and_build_manifest(fixtures_dir, manifest_csv, config)

    assert len(df) > 0, f"No valid triplets extracted from fixtures. Notes: {rejections}"
    assert manifest_csv.exists()

    # Verify columns
    required_cols = [
        "pair_id", "scene_id", "patch_id",
        "cloudy_optical_path", "clear_optical_path",
        "sar_vv_path", "sar_vh_path", "crs"
    ]
    for col in required_cols:
        assert col in df.columns

    # Test splitting by scene
    splits_json = tmp_path / "splits.json"
    splits = split_by_region(manifest_csv, splits_json, train_scenes=["102"], val_scenes=[], test_scenes=[])

    assert "train" in splits
    assert "val" in splits
    assert "test" in splits


def test_dataset_tensor_shapes_and_ranges(tmp_path):
    """Test SatelliteFusionDataset item shapes, normalization ranges, and geometric augmentation."""
    fixtures_dir = get_real_sen12mscr_fixtures()

    config = PairingConfig(
        min_cloud_pct=0.0,
        max_cloud_pct=100.0,
        target_max_cloud_pct=100.0,
    )
    manifest_csv = tmp_path / "test_manifest.csv"
    df, _, _, _ = scan_and_build_manifest(fixtures_dir, manifest_csv, config)
    if len(df) == 0:
        pytest.skip("No valid pairs built from fixtures.")

    dataset = SatelliteFusionDataset(manifest_csv=manifest_csv, augment=True)
    assert len(dataset) > 0

    item = dataset[0]
    x = item["x"]
    y = item["y"]
    mask = item["mask"]

    # Check shapes: X is (6, 256, 256), Y is (3, 256, 256), mask is (1, 256, 256)
    assert x.shape == (6, 256, 256), f"Expected X shape (6, 256, 256), got {x.shape}"
    assert y.shape == (3, 256, 256), f"Expected Y shape (3, 256, 256), got {y.shape}"
    assert mask.shape == (1, 256, 256), f"Expected mask shape (1, 256, 256), got {mask.shape}"

    # Check dtypes
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32
    assert mask.dtype == torch.float32

    # Check value ranges [0, 1]
    assert 0.0 <= x.min().item() and x.max().item() <= 1.0 + 1e-4, f"X outside [0, 1]: min={x.min()}, max={x.max()}"
    assert 0.0 <= y.min().item() and y.max().item() <= 1.0 + 1e-4, f"Y outside [0, 1]: min={y.min()}, max={y.max()}"

    # Verify mask values are binary {0.0, 1.0}
    unique_mask_vals = torch.unique(mask).tolist()
    for v in unique_mask_vals:
        assert v in [0.0, 1.0], f"Mask value {v} is not binary 0 or 1"

    # Test DataLoader with Windows num_workers=0
    loader = create_dataloader(dataset, batch_size=2, shuffle=False, is_windows=True)
    assert loader.num_workers == 0
    batch = next(iter(loader))
    assert batch["x"].shape[0] <= 2
    assert batch["x"].shape[1:] == (6, 256, 256)
    assert batch["y"].shape[1:] == (3, 256, 256)
