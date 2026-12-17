"""Phase 2 unit tests: extended PyTorch Dataset outputs and split leakage verification."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import Affine
import torch

from cthru.data.dataset import SatelliteFusionDataset, create_dataloader
from cthru.data.geospatial import read_geotiff
from cthru.data.splits import verify_splits
from cthru.paths import resolve_path

FIXTURE_MANIFEST = resolve_path("tests/fixtures/sen12mscr/fixture_manifest.csv")
REAL_SPLITS = resolve_path("data/splits.json")
REAL_MANIFEST = resolve_path("data/manifest.csv")


def test_dataset_returns_sar_cloudy_clear_ids_and_transform_with_dataloader():
    """Extended SatelliteFusionDataset returns SAR, cloudy, clear, IDs, CRS, and Affine transform."""
    assert FIXTURE_MANIFEST.exists(), f"Missing fixture manifest: {FIXTURE_MANIFEST}"

    ds = SatelliteFusionDataset(
        manifest_csv=FIXTURE_MANIFEST,
        data_root=resolve_path("."),
        augment=False,
    )
    assert len(ds) > 0

    item = ds[0]
    required_keys = {
        "x", "y", "mask",
        "sar", "cloudy_optical", "clear_optical",
        "pair_id", "scene_id", "patch_id",
        "transform", "crs",
    }
    assert required_keys.issubset(item.keys())

    assert item["sar"].shape == (2, 256, 256)
    assert item["cloudy_optical"].shape == (3, 256, 256)
    assert item["clear_optical"].shape == (3, 256, 256)
    assert item["transform"].shape == (6,)
    assert item["transform"].dtype == torch.float64
    assert isinstance(item["scene_id"], str) and len(item["scene_id"]) > 0
    assert isinstance(item["patch_id"], str) and len(item["patch_id"]) > 0
    assert isinstance(item["crs"], str) and len(item["crs"]) > 0

    # Consistency with concatenated X and Y tensors
    assert torch.equal(item["cloudy_optical"], item["x"][0:3])
    assert torch.equal(item["sar"], item["x"][4:6])
    assert torch.equal(item["clear_optical"], item["y"])

    # Verify transform matches exact source GeoTIFF affine transform
    row0 = ds.df.iloc[0]
    cloudy_path = ds._resolve_path(row0["cloudy_optical_path"])
    _, meta = read_geotiff(cloudy_path)
    reconstructed_affine = Affine(*item["transform"].tolist())
    assert reconstructed_affine == meta["transform"]

    # Verify DataLoader batching works cleanly on Windows (num_workers=0)
    loader = create_dataloader(ds, batch_size=2, shuffle=False, is_windows=True)
    batch = next(iter(loader))
    bsz = batch["sar"].shape[0]
    assert bsz <= 2
    assert batch["sar"].shape == (bsz, 2, 256, 256)
    assert batch["cloudy_optical"].shape == (bsz, 3, 256, 256)
    assert batch["clear_optical"].shape == (bsz, 3, 256, 256)
    assert batch["transform"].shape == (bsz, 6)
    assert len(batch["scene_id"]) == bsz
    assert len(batch["patch_id"]) == bsz


def test_verify_splits_passes_on_real_dataset():
    """Real data/splits.json has zero scene leakage, zero pair leakage, and all files exist on disk."""
    if not REAL_SPLITS.exists() or not REAL_MANIFEST.exists():
        pytest.skip("Real data/splits.json or data/manifest.csv not present")

    report = verify_splits(
        splits_json=REAL_SPLITS,
        manifest_csv=REAL_MANIFEST,
        data_root=resolve_path("."),
    )
    assert report["ok"] is True, f"Real split verification failed: {report['errors']}"
    assert report["split_counts"] == {"train": 819, "val": 294, "test": 159}
    assert report["per_scene_counts"] == {
        "train": {"102": 407, "104": 208, "107": 82, "116": 122},
        "val": {"108": 294},
        "test": {"112": 159},
    }
    assert report["missing_on_disk_count"] == 0
    assert report["missing_from_manifest_count"] == 0
    assert report["modality_mismatch_count"] == 0


def test_verify_splits_catches_scene_leakage_and_missing_files(tmp_path: Path):
    """verify_splits MUST fail on cross-split scene leakage and on missing modality files."""
    df = pd.read_csv(FIXTURE_MANIFEST, dtype=str)
    assert len(df) >= 2

    # 1. Inject scene leakage: put two different patches from Scene 102 into train and val
    leaked_splits = tmp_path / "leaked_splits.json"
    leaked_splits.write_text(
        json.dumps(
            {
                "train": [df.iloc[0]["pair_id"]],
                "val": [df.iloc[1]["pair_id"]],
                "test": [],
                "scenes": {"train": ["102"], "val": ["102"], "test": []},
            }
        ),
        encoding="utf-8",
    )
    rep_leak = verify_splits(leaked_splits, FIXTURE_MANIFEST, data_root=resolve_path("."))
    assert rep_leak["ok"] is False
    assert any("SCENE LEAKAGE" in e for e in rep_leak["errors"])

    # 2. Inject missing file on disk in a temporary copy of manifest
    bad_manifest = tmp_path / "bad_manifest.csv"
    df_bad = df.iloc[:1].copy()
    df_bad.loc[df_bad.index[0], "sar_vv_path"] = str(tmp_path / "nonexistent_s1_102_p100.tif")
    df_bad.to_csv(bad_manifest, index=False)

    valid_shape_splits = tmp_path / "missing_file_splits.json"
    valid_shape_splits.write_text(
        json.dumps(
            {
                "train": [df_bad.iloc[0]["pair_id"]],
                "val": [],
                "test": [],
                "scenes": {"train": ["102"], "val": [], "test": []},
            }
        ),
        encoding="utf-8",
    )
    rep_missing = verify_splits(valid_shape_splits, bad_manifest, data_root=resolve_path("."))
    assert rep_missing["ok"] is False
    assert rep_missing["missing_on_disk_count"] >= 1
