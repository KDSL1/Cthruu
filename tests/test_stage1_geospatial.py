"""Unit tests for Stage 1 & 1.1: Geospatial raster I/O, alignment, tiling, and untiling.

Uses ONLY real crops in tests/fixtures/sen12mscr/ (real S1, cloudy S2, and clear S2 patches).
Never falls back to generated or synthetic data. All tests execute real geospatial operations.
"""

from pathlib import Path
import pytest
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import reproject, Resampling

from cthru.data.geospatial import (
    align_and_resample,
    export_geotiff,
    read_geotiff,
    tile,
    untile,
)

FIXTURES_DIR = Path("tests/fixtures/sen12mscr")


def find_real_fixture(pattern: str) -> Path:
    """Find a real GeoTIFF fixture using recursive search or skip if absent."""
    if not FIXTURES_DIR.exists():
        pytest.skip(f"Fixture directory {FIXTURES_DIR} not found. Run scripts/copy_fixtures.py.")
    matches = sorted(list(FIXTURES_DIR.rglob(pattern)))
    if not matches:
        pytest.skip(f"No real fixture matching pattern '{pattern}' in {FIXTURES_DIR}.")
    return matches[0]


def test_roundtrip_export_read(tmp_path):
    """Test round-trip export_geotiff -> read_geotiff preserving CRS, transform, dtype, nodata, and exact pixels.

    Tests both:
      1. Real 13-band uint16 Sentinel-2 optical patch.
      2. Real 2-band float32 Sentinel-1 SAR patch.
    """
    s2_file = find_real_fixture("*s2_cloudy*.tif")
    s1_file = find_real_fixture("*s1*.tif")

    for real_file in [s2_file, s1_file]:
        orig_array, orig_meta = read_geotiff(real_file)
        out_file = tmp_path / f"roundtrip_{real_file.name}"

        # Export to new GeoTIFF
        export_geotiff(out_file, orig_array, orig_meta)

        # Read back
        read_array, read_meta = read_geotiff(out_file)

        # Strict geospatial and array assertions
        assert read_array.shape == orig_array.shape
        assert str(read_array.dtype) == str(orig_array.dtype)
        assert read_meta["crs"] == orig_meta["crs"]
        assert read_meta["transform"] == orig_meta["transform"]
        assert read_meta["nodata"] == orig_meta["nodata"]
        assert read_meta["count"] == orig_meta["count"]

        # Exact pixel values
        np.testing.assert_array_equal(read_array, orig_array)


def test_align_and_resample_real_fixtures(tmp_path):
    """Test align_and_resample on real data.

    1. S1 and S2 patches already on the same 256x256 grid: checks identical grid and unchanged values.
    2. Differently-gridded real input derived by reprojecting a real S1 patch with rasterio to test actual resampling.
    """
    opt_file = find_real_fixture("*s2_cloudy*p100.tif")
    sar_file = find_real_fixture("*s1*p100.tif")

    opt_arr, opt_meta = read_geotiff(opt_file)
    sar_arr, sar_meta = read_geotiff(sar_file)

    # 1. Same-grid alignment check
    aligned_sar, aligned_meta = align_and_resample(opt_file, sar_file)
    assert aligned_sar.shape == (sar_meta["count"], opt_meta["height"], opt_meta["width"])
    assert aligned_meta["crs"] == opt_meta["crs"]
    assert aligned_meta["transform"] == opt_meta["transform"]
    # Values are unchanged when grids are already identical
    np.testing.assert_array_equal(aligned_sar, sar_arr)

    # 2. Derive a differently-gridded real input by reprojecting the real S1 patch (e.g. 20m res shifted)
    orig_t = sar_meta["transform"]
    shifted_transform = rasterio.Affine(
        orig_t.a * 2.0, orig_t.b, orig_t.c + 50.0,
        orig_t.d, orig_t.e * 2.0, orig_t.f - 50.0
    )
    diff_grid_file = tmp_path / "sar_diff_grid.tif"
    diff_h, diff_w = 128, 128
    diff_arr = np.zeros((sar_meta["count"], diff_h, diff_w), dtype=sar_arr.dtype)

    for b in range(sar_meta["count"]):
        reproject(
            source=sar_arr[b],
            destination=diff_arr[b],
            src_transform=sar_meta["transform"],
            src_crs=sar_meta["crs"],
            dst_transform=shifted_transform,
            dst_crs=sar_meta["crs"],
            resampling=Resampling.bilinear,
        )

    diff_meta = dict(sar_meta)
    diff_meta["transform"] = shifted_transform
    diff_meta["height"] = diff_h
    diff_meta["width"] = diff_w
    export_geotiff(diff_grid_file, diff_arr, diff_meta)

    # Resample the differently-gridded real SAR back onto the optical grid
    resampled_sar, resampled_meta = align_and_resample(opt_file, diff_grid_file)

    assert resampled_sar.shape == (sar_meta["count"], opt_meta["height"], opt_meta["width"])
    assert resampled_meta["crs"] == opt_meta["crs"]
    assert resampled_meta["transform"] == opt_meta["transform"]

    # Values must stay within valid real SAR range
    valid_mask = np.isfinite(resampled_sar)
    assert np.min(resampled_sar[valid_mask]) >= np.min(sar_arr) - 1.0
    assert np.max(resampled_sar[valid_mask]) <= np.max(sar_arr) + 1.0


def test_tile_untile_reconstruction(tmp_path):
    """Test tile -> untile reproduces:

    1. A real single 256x256 patch.
    2. A real mosaic of adjacent real patches (p100, p102, p162, p164) if available.
    """
    real_crop = find_real_fixture("*s2_cloudy*p100.tif")
    orig_array, _ = read_geotiff(real_crop)

    # 1. Test single real 256x256 patch tiled with size=128, overlap=32
    tiles, positions = tile(orig_array, size=128, overlap=32)
    assert len(tiles) > 0
    assert len(tiles) == len(positions)

    reconstructed = untile(tiles, positions, out_shape=orig_array.shape)
    assert reconstructed.shape == orig_array.shape
    assert reconstructed.dtype == orig_array.dtype

    # Check reconstruction accuracy within integer rounding tolerance (uint16)
    diff = np.abs(reconstructed.astype(np.int64) - orig_array.astype(np.int64))
    assert np.max(diff) <= 1, f"Max tile/untile reconstruction difference: {np.max(diff)}"

    # 2. Test real mosaic of 4 adjacent patches (p100: top-left, p102: top-right, p162: bottom-left, p164: bottom-right)
    p100_f = FIXTURES_DIR / "ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p100.tif"
    p102_f = FIXTURES_DIR / "ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p102.tif"
    p162_f = FIXTURES_DIR / "ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p162.tif"
    p164_f = FIXTURES_DIR / "ROIs2017_winter_s2_cloudy/s2_cloudy_102/ROIs2017_winter_s2_cloudy_102_p164.tif"

    if p100_f.exists() and p102_f.exists() and p162_f.exists() and p164_f.exists():
        arr_tl, _ = read_geotiff(p100_f)
        arr_tr, _ = read_geotiff(p102_f)
        arr_bl, _ = read_geotiff(p162_f)
        arr_br, _ = read_geotiff(p164_f)

        # Assemble 2x2 contiguous mosaic: (C, 512, 512)
        top_row = np.concatenate([arr_tl, arr_tr], axis=2)
        bot_row = np.concatenate([arr_bl, arr_br], axis=2)
        mosaic = np.concatenate([top_row, bot_row], axis=1)

        assert mosaic.shape == (arr_tl.shape[0], 512, 512)

        # Tile 512x512 mosaic into 256x256 tiles with 32px overlap
        m_tiles, m_positions = tile(mosaic, size=256, overlap=32)
        m_reconstructed = untile(m_tiles, m_positions, out_shape=mosaic.shape)

        m_diff = np.abs(m_reconstructed.astype(np.int64) - mosaic.astype(np.int64))
        assert np.max(m_diff) <= 1, f"Max mosaic tile/untile difference: {np.max(m_diff)}"
    else:
        pytest.skip("Adjacent 2x2 patch fixtures not found for mosaic test.")


def test_alignment_error_cases(tmp_path):
    """Test that missing CRS or non-overlapping extents raise clear ValueErrors.

    Derived strictly from real fixture files via metadata edits without generated arrays.
    """
    real_crop = find_real_fixture("*s2_cloudy*p100.tif")
    array, meta = read_geotiff(real_crop)

    # 1. Real file with missing CRS
    no_crs_file = tmp_path / "no_crs.tif"
    profile = {
        "driver": "GTiff",
        "height": meta["height"],
        "width": meta["width"],
        "count": meta["count"],
        "dtype": str(array.dtype),
        "crs": None,
        "transform": meta["transform"],
    }
    with rasterio.open(no_crs_file, "w", **profile) as dst:
        dst.write(array)

    with pytest.raises(ValueError, match="missing CRS"):
        align_and_resample(no_crs_file, real_crop)

    # 2. Real file shifted far away (non-overlapping)
    far_meta = dict(meta)
    orig_t = meta["transform"]
    shifted_transform = rasterio.Affine(
        orig_t.a, orig_t.b, orig_t.c + 1000000.0,
        orig_t.d, orig_t.e, orig_t.f + 1000000.0
    )
    far_meta["transform"] = shifted_transform
    far_file = tmp_path / "far_shifted.tif"
    export_geotiff(far_file, array, far_meta)

    with pytest.raises(ValueError, match="Non-overlapping"):
        align_and_resample(real_crop, far_file)
